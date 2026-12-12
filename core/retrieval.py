# -*- coding: utf-8 -*-
"""retrieval.py —— 法条检索（法条版）

跑法：
    python retrieval.py

依赖：jieba、rank_bm25
"""

import json
import string

import jieba
from rank_bm25 import BM25Okapi

# 法条里大量「X人」复合词（中介人、承租人、出卖人…），而提问很少带「人」。
# jieba 把「中介人」切成一个词，查询里的「中介」就永远匹配不上。
# 这里强制切分为「X / 人」，使两者共享词项。
# 实测：BM25 Hit@1 口语 19/94 → 21/94，术语 15/30 → 17/30。
PERSON_WORDS = (
    "中介人 承租人 出租人 出卖人 买受人 保管人 寄存人 委托人 受托人 代理人 "
    "被代理人 担保人 保证人 质权人 抵押人 债权人 债务人 受益人 管理人 继承人 监护人"
).split()
for _w in PERSON_WORDS:
    jieba.suggest_freq((_w[:-1], _w[-1]), tune=True)

PUNC = set(string.punctuation + "，。！？；：、（）【】《》")
STOP = set("的 了 是 在 有 和 与 就 都 也 这 那 什么 怎么 多少 哪里 哪个 时候 请问 吗 呢 吧".split())


def load_law(path):
    """读 jsonl，返回记录列表。"""
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():                 # 跳过空行，否则 json.loads("") 会报错
                out.append(json.loads(line))
    return out


def tok(text):
    """jieba 分词，去空白、标点、停用词，并转小写。"""
    return [
        w.strip().lower()
        for w in jieba.cut(text)
        if w.strip() and w not in PUNC and w not in STOP
    ]


def build_index(recs):
    """对每条正文分词，建 BM25 索引。"""
    corpus = [tok(r["正文"]) for r in recs]
    return BM25Okapi(corpus)


def search(bm, recs, q, k=5, min_score=0.1):
    """检索，返回前 k 条记录。

    两级阈值：整题最高分低于 min_score 时返回空（拒答）；
    逐条低于 min_score 的直接丢弃（防凑数）。
    """
    scores = bm.get_scores(tok(q))
    if scores.max() < min_score:
        return []
    order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
    order = [i for i in order if scores[i] >= min_score]
    return [recs[i] for i in order]


if __name__ == "__main__":
    recs = load_law(r"D:\workspace\law-agent\data\民法典.jsonl")
    print("条数", len(recs), "首条", recs[0]["id"])

    bm = build_index(recs)
    print("索引长度", len(bm.get_scores(["继承"])))

    for q in ["继承权男女平等吗？", "违约金怎么算？", "一个648可以得多少点券？"]:
        print("\n" + q)
        hits = search(bm, recs, q, 3)
        if not hits:
            print("   （无相关条文，拒答）")
        for r in hits:
            print("  ", r["id"], r["正文"][:30])