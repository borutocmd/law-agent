# -*- coding: utf-8 -*-
"""loop.py —— agent 循环：检索 → 自检 → 改写重查 → 回答

与固定流程的区别只有一处：查几次、用什么查询再查，由模型在每轮决定。

流程：
    第 1 轮：用原问题检索
    自检：候选里有没有能直接回答的？
        能   → 生成答案
        不能 → 让模型把问题改写成法条口吻，用新查询再检索
    最多 MAX_ROUNDS 轮，用满仍不能则拒答

关键设计：
    - 候选是累积的。改写重查不会丢掉前面已经查到的条文。
    - 每轮都记录查了什么、自检结论，最后一起返回，便于评估与展示。
"""

import json
import os
import sys

import torch

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE, "core"))

from answer import (REFUSAL, REFUSAL_INSUFFICIENT, build_messages, check_citation,
                    out_of_scope_note, relevance_gate)
from llm import chat
from pipeline import _rerank_text, load_resources, retrieve

MAX_ROUNDS = 3
TOP_K = 8

REWRITE_SYSTEM = "你是法律检索助手。把用户的口语问题改写成更接近法条用语的一两个关键词组合。"

REWRITE_TEMPLATE = """用户问题：
{question}

已尝试的查询（都未能找到可回答的条文）：
{tried}

请另写一个新查询，要求：
1. 用条文里可能出现的书面说法，不要用口语。例如「欠债不还」写成「未支付金钱债务」，
   「房东」写成「出租人」，「中奖」写成「悬赏」。
2. 不要重复上面已试过的查询。
3. 只输出查询本身，不超过 20 个字。"""


def score_hits(res, query, hits):
    """用当轮查询给候选打相关性分。返回 {条号: 分数}。

    为什么不用原问题统一打分：改写后的查询找出来的条文，用原问题去评估会吃亏，
    等于否定了改写本身的作用。
    """
    if not hits:
        return {}
    ce = res["reranker"]
    docs = [_rerank_text(h) for h in hits]
    feats = ce.tokenizer([query] * len(docs), docs, padding=True,
                         truncation=True, max_length=256, return_tensors="pt")
    with torch.no_grad():
        scores = ce.model(**feats).logits.squeeze(-1).tolist()
    return {h["id"]: float(s) for h, s in zip(hits, scores)}


def rewrite_query(question, tried):
    """让模型换一种说法重写查询。"""
    msgs = [
        {"role": "system", "content": REWRITE_SYSTEM},
        {"role": "user", "content": REWRITE_TEMPLATE.format(
            question=question, tried="\n".join("- " + t for t in tried))},
    ]
    out, _ = chat(msgs, max_tokens=60)
    return out.strip().splitlines()[0].strip()[:60]


def answer_with_loop(res, question, max_rounds=MAX_ROUNDS, verbose=False):
    """跑完整循环，返回 dict：answer / refused / rounds / queries / sources。"""
    tried = []
    pool = {}            # 条号 → 记录
    best_score = {}      # 条号 → 历史最高分
    query = question

    for round_no in range(1, max_rounds + 1):
        hits = retrieve(res, query, top_k=TOP_K)
        for h in hits:
            pool.setdefault(h["id"], h)
        for doc_id, sc in score_hits(res, query, hits).items():
            best_score[doc_id] = max(best_score.get(doc_id, -1e9), sc)
        tried.append(query)

        # 按历史最高分排序，取前 TOP_K 参与判断
        ranked = sorted(pool, key=lambda d: -best_score.get(d, -1e9))[:TOP_K]
        cumulative = [pool[d] for d in ranked]
        usable, judge = relevance_gate(question, cumulative, chat)

        if verbose:
            print("  第 %d 轮 查询=%s 新增=%d 累积=%d 自检=%s"
                  % (round_no, query, len(hits), len(pool), judge.strip()[:4]))

        if usable:
            final = cumulative
            ans, _ = chat(build_messages(question, final))
            info = check_citation(ans, final)
            # 模型可能在自检放行后仍自行拒答，这里如实记录，避免统计口径失真
            return {
                "answer": ans.strip(), "refused": REFUSAL[:8] in ans, "rounds": round_no,
                "queries": tried, "citations": info["cited"],
                "invalid": info["invalid"], "sources": final,
            }

        if round_no < max_rounds:
            query = rewrite_query(question, tried)

    return {
        "answer": REFUSAL_INSUFFICIENT, "refused": True, "rounds": max_rounds,
        "queries": tried, "citations": [], "invalid": [], "sources": list(pool.values())[:TOP_K],
    }


def main():
    q = sys.argv[1] if len(sys.argv) > 1 else "有人欠债不还我怎么处理"
    print("问题:", q)
    res = load_resources()

    hint = out_of_scope_note(q)
    if hint:
        print("判定: 库外问题 →", hint)
        return

    out = answer_with_loop(res, q, verbose=True)
    print("---")
    print("轮次:", out["rounds"], "| 查询:", out["queries"])
    print("答案:", out["answer"][:100])
    print("引用:", out["citations"], "| 编造:", out["invalid"])


if __name__ == "__main__":
    main()
