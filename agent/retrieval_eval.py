# -*- coding: utf-8 -*-
"""retrieval_eval.py —— 四组检索配置对照（不调用大模型）

第 1 名命中率（Hit@1）与进入前 8 的比例（Hit@8），按法域分组统计。

跑法：python agent/retrieval_eval.py
"""
import glob
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "core"))

from pipeline import bm25_search, fuse_rrf, load_resources, rerank, vector_search

DATA = os.path.join(ROOT, "data")
TOPK = 8


def main():
    items = []
    for path in sorted(glob.glob(os.path.join(DATA, "gold_*.json"))):
        for it in json.load(open(path, encoding="utf-8"))["items"]:
            if it["gold"]:
                it["_group"] = os.path.basename(path)[5:-5]
                items.append(it)

    res = load_resources()
    names = ["BM25", "向量", "RRF", "RRF+重排"]
    stat = {n: [0, 0] for n in names}
    groups = {}

    for i, it in enumerate(items, 1):
        q, gold = it["q"], set(it["gold"])
        b = [d for d, _ in bm25_search(res, q)]
        v = [d for d, _ in vector_search(res, q)]
        f = fuse_rrf(bm25_search(res, q), vector_search(res, q))
        r = rerank(res, q, f, top_k=TOPK)
        lists = [b, v, f, r]
        g = groups.setdefault(it["_group"], {n: [0, 0] for n in names})
        for n, lst in zip(names, lists):
            hit1 = lst[0] in gold
            stat[n][0] += hit1
            stat[n][1] += 1
            g[n][0] += hit1
            g[n][1] += 1
        print("%3d/%d %s" % (i, len(items), q[:26]), flush=True)

    n = len(items)
    print("\n样本 %d" % n)
    for name in names:
        print("%-8s Hit@1 %.3f (%d/%d)" % (name, stat[name][0] / n, stat[name][0], n))
    print("\n分组：")
    for gname, gs in groups.items():
        line = "%-24s" % gname
        for name in names:
            line += " %s %.3f(%d/%d) " % (name, gs[name][0] / gs[name][1], gs[name][0], gs[name][1])
        print(line)


if __name__ == "__main__":
    main()
