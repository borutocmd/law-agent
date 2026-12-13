# -*- coding: utf-8 -*-
"""serve.py —— 法律问答服务（节点⑨）

启动：
    wsl bash -lc 'cd "/mnt/d/workspace/law-agent/core" && set -a && . ../.env && set +a && \
      /home/muli/project/NLP_lab/.venv/bin/python -m uvicorn serve:app --host 127.0.0.1 --port 8000'

接口：
    GET  /        浏览器页面
    POST /ask     提问
    GET  /docs    自动文档

设计要点：
    1. 索引和模型在启动时加载一次，请求进来不再重复加载
    2. 检索、生成、校验分三层，任何一层出错都返回结构化信息
    3. 返回里带 sources，前端可以展示依据
"""

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from answer import (REFUSAL, REFUSAL_INSUFFICIENT, REFUSAL_NO_CANDIDATE, SCOPE_NOTE,
                    build_messages, check_citation, out_of_scope_note,
                    refusal_hint, relevance_gate)
from llm import chat
from pipeline import load_resources, retrieve

# 全局资源，启动时填充一次
RES = {}


@asynccontextmanager
async def lifespan(app):
    """启动时加载索引与模型，关闭时释放。只执行一次。"""
    print("正在加载索引与模型……", flush=True)
    RES.update(load_resources())
    print("就绪，共 %d 条法条" % len(RES["recs"]), flush=True)
    yield
    RES.clear()


app = FastAPI(title="法律条文问答", lifespan=lifespan)


class AskRequest(BaseModel):
    """请求体结构，前端按这个发 JSON。"""
    question: str = Field(..., min_length=2, description="用户问题")
    top_k: int = Field(8, ge=1, le=10, description="送入模型的条文数")


class Source(BaseModel):
    id: str
    chapter: str
    text: str


class AskResponse(BaseModel):
    question: str
    answer: str
    refused: bool
    citations: list
    invalid_citations: list
    sources: list
    note: str = ""      # 范围提示：库外主题或覆盖范围说明


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest):
    """检索 → 生成 → 校验，返回答案与依据。"""
    hint = out_of_scope_note(req.question)

    # 命中库外主题词时直接拒答，不调用模型：民法典里没有对应规则，
    # 交给模型容易靠自有常识硬推，反而编造条号。
    if hint:
        return AskResponse(question=req.question, answer=REFUSAL_NO_CANDIDATE, refused=True,
                           citations=[], invalid_citations=[], sources=[], note=hint)

    hits = retrieve(RES, req.question, top_k=req.top_k)

    if not hits:
        # 情况一：检索层空手而归
        return AskResponse(question=req.question, answer=REFUSAL_NO_CANDIDATE, refused=True,
                           citations=[], invalid_citations=[], sources=[],
                           note=hint or SCOPE_NOTE)

    # 自检：候选能否直接回答。不能则不作答，避免牵强引用。
    usable, judge = relevance_gate(req.question, hits, chat)
    if not usable:
        return AskResponse(question=req.question, answer=REFUSAL_INSUFFICIENT, refused=True,
                           citations=[], invalid_citations=[],
                           sources=[Source(id=h["id"], chapter=h["章"], text=h["正文"]) for h in hits],
                           note=refusal_hint(req.question) or "自检判定：条文与问题的核心诉求不同，已拒绝作答")

    answer, _ = chat(build_messages(req.question, hits))
    info = check_citation(answer, hits)
    refused = REFUSAL[:8] in answer

    # 情况二：有候选但模型判断答不了
    note = (refusal_hint(req.question) or SCOPE_NOTE) if refused else ""

    return AskResponse(
        question=req.question,
        answer=answer.strip(),
        refused=refused,
        citations=info["cited"],
        invalid_citations=info["invalid"],
        sources=[Source(id=h["id"], chapter=h["章"], text=h["正文"]) for h in hits],
        note=note,
    )


PAGE = """<!doctype html>
<html lang="zh"><head><meta charset="utf-8"><title>法律条文问答</title>
<style>
 body{font-family:system-ui,-apple-system,"Segoe UI",sans-serif;max-width:760px;margin:40px auto;padding:0 16px;color:#222}
 h1{font-size:20px;font-weight:600}
 textarea{width:100%;height:80px;padding:10px;font-size:15px;border:1px solid #ccc;border-radius:6px}
 button{margin-top:10px;padding:8px 18px;font-size:15px;border:0;border-radius:6px;background:#2563eb;color:#fff;cursor:pointer}
 button:disabled{background:#999}
 #out{margin-top:24px;white-space:pre-wrap;line-height:1.7}
 .src{margin-top:14px;padding:10px;background:#f6f7f9;border-radius:6px;font-size:13px;line-height:1.6}
 .tag{display:inline-block;background:#e8eefc;color:#1d4ed8;border-radius:4px;padding:1px 6px;margin-right:6px;font-size:12px}
 .note{margin-top:10px;padding:10px;background:#fff8e6;border-left:3px solid #f0b400;border-radius:4px;font-size:13px;color:#7a5c00}
 .chip{display:inline-block;margin:0 6px 6px 0;padding:4px 10px;border:1px solid #d6dae2;border-radius:14px;font-size:12px;color:#444;cursor:pointer;background:#fafbfc}
 .chip:hover{border-color:#2563eb;color:#2563eb}
</style></head><body>
<h1>法律条文问答</h1>
<p style="font-size:13px;color:#666;margin:0 0 6px">收录《中华人民共和国民法典》1260 条与《中华人民共和国劳动合同法》98 条。可回答合同、租赁、借贷、买卖、婚姻家庭、继承、物权、侵权责任，以及试用期、工资、加班、解雇等劳动法问题。</p>
<p style="font-size:13px;color:#666;margin:0 0 8px">刑事、诉讼程序、司法解释不在范围内，遇到这类问题会给出说明。</p>
<div id="examples" style="margin-bottom:10px"></div>
<textarea id="q" placeholder="例如：中介瞒着我说房子有问题，还要收中介费吗"></textarea>
<button id="go">提问</button>
<div id="out"></div>
<script>
const btn=document.getElementById('go'),q=document.getElementById('q'),out=document.getElementById('out');
const EXAMPLES=['违约金怎么算','房东不修房子，我能自己修了让他出钱吗','离婚后孩子的抚养费谁出，给多少',
  '邻居家盖楼挡住了我家采光','捡到别人丢的东西要交给谁','合同解除以后，已经付的钱怎么办',
  '中介隐瞒房屋问题，还要收中介费吗','用手机录的遗嘱有效吗'];
const box=document.getElementById('examples');
EXAMPLES.forEach(t=>{const s=document.createElement('span');s.className='chip';s.textContent=t;
  s.onclick=()=>{q.value=t;btn.click()};box.appendChild(s)});
btn.onclick=async()=>{
  const question=q.value.trim();
  if(!question)return;
  btn.disabled=true;out.textContent='检索中……';
  try{
    const r=await fetch('/ask',{method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify({question:question})});
    const d=await r.json();
    out.innerHTML='<div>'+d.answer.replace(/</g,'&lt;')+'</div>'
      +(d.note?'<div class="note">'+d.note+'</div>':'')
      +(d.invalid_citations.length?'<div style="color:#b91c1c;margin-top:8px">警告：编造条号 '+d.invalid_citations.join(', ')+'</div>':'')
      +d.sources.map(s=>'<div class="src"><span class="tag">'+s.id+'</span>'+s.chapter+'<br>'+s.text+'</div>').join('');
  }catch(e){out.textContent='出错：'+e.message}
  btn.disabled=false;
};
</script></body></html>"""


@app.get("/", response_class=HTMLResponse)
def index():
    """单页前端。"""
    return PAGE
