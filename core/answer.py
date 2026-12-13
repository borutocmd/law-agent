# -*- coding: utf-8 -*-
"""answer.py —— 检索结果 → 提示词 → 答案

三件事，其中前两件不依赖模型：
  1. 判断是否该拒答（检索层）
  2. 把 top-k 条文组装进提示词
  3. 生成后校验引用是否真在检索结果里

用法：python answer.py 试用期最长多久
"""

import json
import os
import re
import sys

from retrieval import load_law, tok, build_index, search

LAW = r"D:\workspace\law-agent\data\民法典.jsonl"
TOP_K = 3
MIN_SCORE = 0.1

# ------------------------------------------------------------------ 提示词
# 原则：角色、资料、任务、输出格式四段分离；资料用标签包住，避免与指令混淆；
#       明确拒答条件；引用格式固定，便于机器校验。
SYSTEM_PROMPT = """你是中国民法典条文检索助手。你的唯一依据是用户消息中<资料>标签内的条文。"""

USER_TEMPLATE = """<资料>
{context}
</资料>

<问题>
{question}
</问题>

<任务>
1. 只依据<资料>中的条文回答，不得使用你自有的法律知识，不得引用<资料>之外的条文。
2. 先给结论，再列依据。
3. 每个结论后用方括号标注依据条号，格式必须是【法名-条号】，例如【民法典-577】或【劳动合同法-19】。
4. 若<资料>中的条文均不能直接支持对问题的回答，只输出这一句：
   现有条文不足以回答该问题。
   此时不要解释这些条文为什么不适用，不要推测，不要给出部分答案。
5. 条号必须逐字来自<资料>中方括号后的标注，不得凭记忆填写。
   不要以举例、补充说明、对比等任何方式提及<资料>之外的法条或条号。
</任务>"""

REFUSAL = "现有条文不足以回答该问题。"

# 两类拒答：检索层没捞到、模型判断不相关。文案不同，用户才知道下一步怎么办。
REFUSAL_NO_CANDIDATE = "在当前收录的法律条文中未检索到与这个问题相关的内容。"
REFUSAL_INSUFFICIENT = "检索到的条文与问题不直接相关，无法据此回答。"
SCOPE_NOTE = "当前收录《中华人民共和国民法典》与《中华人民共和国劳动合同法》。刑事、诉讼程序、司法解释不在收录范围内。"

# 常见库外主题：命中即提示用户该去哪部法找，不必反复试错。
OUT_OF_SCOPE = {
    "彩礼": "彩礼返还规则在最高人民法院相关司法解释中，民法典未作规定",
    "社保": "社会保险问题在《社会保险法》中",
    "五险一金": "社会保险问题在《社会保险法》中",
    "醉驾": "醉驾属《刑法》危险驾驶罪，不在当前收录范围",
    "诈骗": "刑事诈骗属《刑法》，民事欺诈见民法典第148条",
    "工伤": "工伤认定在《工伤保险条例》中",
    "劳动仲裁": "劳动争议程序在《劳动争议调解仲裁法》中",
    "起诉状": "诉讼文书与程序不在当前收录范围",
    "律师费": "诉讼费用与律师收费不在当前收录范围",
}


# 拒答时补充的说明：条文只覆盖问题的一部分时，告诉用户缺的那部分在哪。
REFUSAL_HINTS = {
    "加班": "加班费的计算倍数规定在《劳动法》第四十四条；当前收录的《劳动合同法》第三十一条只规定「应当支付加班费」。",
    "工伤": "工伤认定与待遇在《工伤保险条例》中，不在当前收录范围。",
    "社保": "社会保险的缴纳与待遇在《社会保险法》中，不在当前收录范围。",
    "彩礼": "彩礼返还规则在最高人民法院相关司法解释中，民法典未作规定。",
}


def refusal_hint(question):
    """拒答时的补充说明，与拒答原因无关，只解释「缺的是哪一块」。"""
    for key, text in REFUSAL_HINTS.items():
        if key in question:
            return text
    return ""


def out_of_scope_note(question):
    """命中库外主题词时返回提示语，否则返回空字符串。"""
    hits = [v for k, v in OUT_OF_SCOPE.items() if k in question]
    return hits[0] if hits else ""


# 自检式检索：先判断候选能否直接回答，再决定是否生成。
# 与作答分开调用，避免模型一边判断一边组织答案而滑向「牵强引用」。
CHECK_SYSTEM = "你是法律检索结果审核员。只判断给定条文能否支持对用户问题作出回答，不做其他事。"

CHECK_TEMPLATE = """<资料>
{context}
</资料>

<问题>
{question}
</问题>

<判定要求>
1. 只输出一个词：能 或 不能。
2. 能：资料中的条文足以支持对该问题给出明确回答。问题为是非问句时，
   只要条文规定了相应义务或禁止，能据此回答「合法/不合法」，即判「能」。
3. 不能：条文只涉及相近主题，必须另行推理、类比才能用上。
</判定要求>"""


def relevance_gate(question, hits, chat_fn):
    """判断候选条文能否直接回答该问题。返回 (是否可用, 原始输出)。

    让模型只输出一个词：允许解释它会一边判断一边找理由，最终总能给自己找到台阶。
    实测（30 条）：误拒 1/25，漏拒 0/5。曾试「从候选中挑一条」的写法，
    误拒降为 0 但漏拒升至 3/5，会拿沾边条文硬答，已回退。
    """
    if not hits:
        return False, "无候选"
    msgs = [
        {"role": "system", "content": CHECK_SYSTEM},
        {"role": "user", "content": CHECK_TEMPLATE.format(context=build_context(hits), question=question)},
    ]
    out, _ = chat_fn(msgs)
    text = out.strip()
    return text.startswith("能"), text[:20]


def build_context(hits):
    """编号与条文对应，编号顺序即后续引用顺序。"""
    lines = []
    for i, r in enumerate(hits, 1):
        lines.append("[%d] 【%s】%s\n%s" % (i, r["id"], r["章"], r["正文"]))
    return "\n\n".join(lines)


def build_messages(question, hits):
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": USER_TEMPLATE.format(context=build_context(hits), question=question)},
    ]


# ------------------------------------------------------------------ 判断与校验
def should_refuse(hits):
    """检索层的硬判定：没有候选就拒答。"""
    if not hits:
        return True, "检索无候选"
    return False, ""


def check_citation(answer, hits):
    """校验答案里引用的条号是否都来自本次检索结果。"""
    allowed = {r["id"] for r in hits}
    cited = set(re.findall(r"【([\u4e00-\u9fa5]+-\d+)】", answer))
    return {
        "cited": sorted(cited),
        "invalid": sorted(cited - allowed),
        "is_refusal": answer.strip().startswith(REFUSAL[:8]),
    }


# ------------------------------------------------------------------ 生成（待接 API）
def generate(messages, model="", temperature=0.0):
    """调用大模型。未配置密钥时抛出明确错误，避免静默失败。"""
    key = os.environ.get("DASHSCOPE_API_KEY") or os.environ.get("LLM_API_KEY")
    if not key:
        raise RuntimeError("未设置 DASHSCOPE_API_KEY 或 LLM_API_KEY，无法生成。")
    raise NotImplementedError("接口待接入")


def main():
    recs = load_law(LAW)
    bm = build_index(recs)
    qs = sys.argv[1:] or ["继承权男女平等吗"]
    for q in qs:
        hits = search(bm, recs, q, k=TOP_K, min_score=MIN_SCORE)
        refuse, why = should_refuse(hits)
        print("=" * 72)
        print("问题:", q)
        if refuse:
            print("判定: 拒答（%s）" % why)
            continue
        print("候选:", [h["id"] for h in hits])
        print("-" * 72)
        for m in build_messages(q, hits):
            print("[%s]" % m["role"])
            print(m["content"])
            print()


if __name__ == "__main__":
    main()
