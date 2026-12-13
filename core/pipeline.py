# -*- coding: utf-8 -*-
"""pipeline.py —— 检索链路的唯一入口

把「召回 → 融合 → 重排」拆成独立函数，每一步都能单独调用、单独打印。

必须用 WSL 的 venv 跑（需要 torch、faiss）：

    wsl /home/muli/project/NLP_lab/.venv/bin/python pipeline.py "问题"

直接运行本文件会打印一条查询在每一层的中间结果，用于调试。
"""

import json
import sys

import numpy as np
import faiss
import torch
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer, CrossEncoder

# ------------------------------------------------------------------ 配置
ROOT = "/home/muli/project/NLP_lab"
DATA_DIR = "/mnt/d/workspace/law-agent/data"   # 目录下所有 *.jsonl 都会被加载
EMB_MODEL = ROOT + "/models/embeddings_model"
RERANK_MODEL = ROOT + "/models/bge-reranker-base"

POOL = 20              # 每一路召回取多少条
USE_EXPAND = False     # 同义词扩展开关。实测：把正确条文的排名由 20 名外提到第 11，但 Hit@1 与端到端答案均无变化，默认关闭。
CHAPTER_MODE = "back"  # 重排输入是否附加章节路径：none / front / back
MAX_LEN = 256          # 重排输入的最大 token 数

# 分词统一由 retrieval.tok 提供，避免两处实现漂移。
# 「X人」复合词的强制切分也在 retrieval 模块里完成。
from retrieval import tok as tokenize
from query_expand import expand_text, extras_for


# ------------------------------------------------------------------ 1. 装载资源
def load_resources(device="cpu"):
    """一次性加载检索所需的全部资源，避免每一步重复初始化。

    返回 dict：
        recs     法条列表（原始记录）
        by_id    id → 记录
        bm25     BM25 索引对象
        model    双塔编码器
        index    FAISS 向量索引
        reranker 交叉编码器
    """
    import glob
    files = sorted(glob.glob(DATA_DIR + "/*.jsonl"))
    recs = []
    for path in files:
        recs.extend(json.loads(l) for l in open(path, encoding="utf-8") if l.strip())

    bm25 = BM25Okapi([tokenize(r["正文"]) for r in recs])

    model = SentenceTransformer(EMB_MODEL, device=device)
    emb = np.asarray(
        model.encode([r["正文"] for r in recs], batch_size=32,
                     normalize_embeddings=True, show_progress_bar=False),
        dtype="float32",
    )
    index = faiss.IndexFlatIP(emb.shape[1])
    index.add(emb)

    reranker = CrossEncoder(RERANK_MODEL, device=device, max_length=MAX_LEN)
    reranker.model.eval()

    return {
        "recs": recs,
        "by_id": {r["id"]: r for r in recs},
        "bm25": bm25,
        "model": model,
        "index": index,
        "reranker": reranker,
    }


# ------------------------------------------------------------------ 2. 两路召回
def bm25_search(res, query, k=POOL):
    """关键词召回。输入查询，返回 [(条号, 分数)]，分数高者在前。

    启用扩展时，BM25 用「原词 + 同义词」打分；向量侧仍用原句，不受影响。
    """
    toks = tokenize(query)
    if USE_EXPAND:
        toks = toks + extras_for(query)
    scores = res["bm25"].get_scores(toks)
    order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
    return [(res["recs"][i]["id"], float(scores[i])) for i in order]


def vector_search(res, query, k=POOL):
    """语义召回。输入查询，返回 [(条号, 余弦相似度)]，相似度高者在前。

    启用扩展时，先用「原句 + 同义词」编码，再检索；返回的仍是原查询的候选。
    """
    text = expand_text(query) if USE_EXPAND else query
    qv = res["model"].encode([text], normalize_embeddings=True).astype("float32")
    sims, idxs = res["index"].search(qv, k)
    return [(res["recs"][int(i)]["id"], float(s)) for s, i in zip(sims[0], idxs[0])]


# ------------------------------------------------------------------ 3. 融合
def fuse_rrf(bm25_hits, vec_hits, k=POOL, c=60):
    """RRF 融合：只按名次合并，不看两路分数。

    每个文档得分 = 1/(c+名次) 在两路之和。被两路都排前面的文档占优。
    输入两路 [(条号, 分数)]，返回按融合分排序的条号列表。
    """
    score = {}
    for rank, (doc_id, _) in enumerate(bm25_hits):
        score[doc_id] = score.get(doc_id, 0.0) + 1.0 / (c + rank + 1)
    for rank, (doc_id, _) in enumerate(vec_hits):
        score[doc_id] = score.get(doc_id, 0.0) + 1.0 / (c + rank + 1)
    return [d for d, _ in sorted(score.items(), key=lambda kv: -kv[1])][:k]


# ------------------------------------------------------------------ 4. 重排
def _rerank_text(rec):
    """重排输入的文本。章名位置影响效果，实测放正文后面最好。"""
    if CHAPTER_MODE == "front":
        return rec["章"] + "\n" + rec["正文"]
    if CHAPTER_MODE == "back":
        return rec["正文"] + "\n" + rec["章"]
    return rec["正文"]


def rerank(res, query, doc_ids, top_k=3):
    """交叉编码器重排：查询与每个候选拼在一起打分，取前 top_k。

    输入候选条号列表，返回重排后的条号列表；候选数不变，只改顺序。
    """
    if not doc_ids:
        return []
    ce = res["reranker"]
    docs = [_rerank_text(res["by_id"][d]) for d in doc_ids]
    feats = ce.tokenizer([query] * len(docs), docs, padding=True,
                         truncation=True, max_length=MAX_LEN, return_tensors="pt")
    with torch.no_grad():
        scores = ce.model(**feats).logits.squeeze(-1).tolist()
    order = sorted(range(len(doc_ids)), key=lambda i: scores[i], reverse=True)
    return [doc_ids[i] for i in order][:top_k]


# ------------------------------------------------------------------ 5. 对外入口
def retrieve(res, query, top_k=3, consensus=True):
    """完整检索：两路召回 → RRF 融合 → 重排 → 取 top_k 条记录。

    consensus=True 时启用「一致召回保护」：若某条文在 BM25 与向量两路里都是第一，
    视为强信号，即使重排把它压下去也保留在结果里。

    依据：实测中「欠债不还」「自动续费」两题的正确条文均双路第一、RRF 第一，
    却被重排打到第 11 名之外。两路独立给出同一答案，比单一重排模型的判断更可靠。
    """
    b_hits = bm25_search(res, query)
    v_hits = vector_search(res, query)
    fused = fuse_rrf(b_hits, v_hits)
    final = rerank(res, query, fused, top_k=top_k)

    if consensus and b_hits and v_hits:
        top_b, top_v = b_hits[0][0], v_hits[0][0]
        if top_b == top_v and top_b not in final and top_b in res["by_id"]:
            final = final[:top_k - 1] + [top_b] if top_k > 1 else [top_b]

    return [res["by_id"][d] for d in final]


# ------------------------------------------------------------------ 调试入口
def main():
    q = sys.argv[1] if len(sys.argv) > 1 else "中介瞒着我说房子有问题，还要收中介费吗"
    print("问题:", q)
    res = load_resources()

    b_hits = bm25_search(res, q)
    print("\n[1] BM25 前 5:", [d for d, _ in b_hits[:5]])
    v_hits = vector_search(res, q)
    print("[2] 向量 前 5:", [d for d, _ in v_hits[:5]])

    fused = fuse_rrf(b_hits, v_hits)
    print("[3] RRF  前 5:", fused[:5])

    final = rerank(res, q, fused, top_k=3)
    print("[4] 重排 前 3:", final)

    print("\n最终条文:")
    for d in final:
        print("  %s  %s" % (d, res["by_id"][d]["正文"][:60]))


if __name__ == "__main__":
    main()
