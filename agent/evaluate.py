# -*- coding: utf-8 -*-
"""evaluate.py —— 对照：单轮固定流程 vs agent 多轮改写

同一个模型、同一套检索，唯一变量是有没有循环。

指标：
    答对   引用里包含 gold
    拒答   输出「现有条文不足以回答」
    轮次   agent 平均用了几轮

跑法（在 law-agent 目录）：
    wsl bash -lc 'cd /mnt/d/workspace/law-agent && set -a && . ./.env && set +a && \
      /home/muli/project/NLP_lab/.venv/bin/python agent/evaluate.py 30'
"""

import json
import os
import random
import sys

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)
sys.path.insert(0, os.path.join(BASE, "core"))

from agent.loop import answer_with_loop
from answer import REFUSAL, build_messages, check_citation, relevance_gate
from llm import chat
from pipeline import load_resources, retrieve

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
TOP_K = 8
N = int(sys.argv[1]) if len(sys.argv) > 1 else 20
LAW = sys.argv[2] if len(sys.argv) > 2 else ""     # 按法名过滤，如 劳动合同法


def baseline(res, question):
    """固定流程：查一次，自检，生成或拒答。"""
    hits = retrieve(res, question, top_k=TOP_K)
    usable, _ = relevance_gate(question, hits, chat)
    if not usable:
        return {"answer": REFUSAL, "refused": True, "rounds": 1, "citations": []}
    ans, _ = chat(build_messages(question, hits))
    info = check_citation(ans, hits)
    return {"answer": ans.strip(), "refused": REFUSAL[:8] in ans, "rounds": 1,
            "citations": info["cited"]}


def main():
    import glob
    items = []
    for path in sorted(glob.glob(os.path.join(DATA_DIR, "gold_*.json"))):
        name = os.path.basename(path)
        part = json.load(open(path, encoding="utf-8"))["items"]
        # 第二个参数可以选整套文件（gold_跨法.json → 传 跨法），也可以按法名过滤题目
        if LAW and name != "gold_%s.json" % LAW:
            part = [it for it in part
                    if any(g.startswith(LAW) for g in it["gold"]) or LAW in it.get("type", "")]
        items.extend(part)
    items = [it for it in items if it["gold"]]
    rng = random.Random(41)
    picks = rng.sample(items, min(N, len(items)))
    res = load_resources()

    stat = {"base": [0, 0], "agent": [0, 0]}   # [答对, 总数]
    rounds = 0
    rescued = 0

    for i, it in enumerate(picks, 1):
        q, gold = it["q"], set(it["gold"])
        b = baseline(res, q)
        a = answer_with_loop(res, q)
        b_ok = bool(set(b["citations"]) & gold)
        a_ok = bool(set(a["citations"]) & gold)
        stat["base"][0] += b_ok
        stat["base"][1] += 1
        stat["agent"][0] += a_ok
        stat["agent"][1] += 1
        rounds += a["rounds"]
        if a_ok and not b_ok:
            rescued += 1
        mark = "救回" if (a_ok and not b_ok) else ("掉" if (b_ok and not a_ok) else "")
        print("%2d. %-30s 基线=%-4s agent=%s(%d轮) %s"
              % (i, q[:28], "对" if b_ok else ("拒" if b["refused"] else "错"),
                 "对" if a_ok else ("拒" if a["refused"] else "错"), a["rounds"], mark), flush=True)

    nb, na = stat["base"][1], stat["agent"][1]
    print()
    print("样本 %d | 基线答对 %d/%d | agent 答对 %d/%d | 救回 %d | 平均轮次 %.2f"
          % (nb, stat["base"][0], nb, stat["agent"][0], na, rescued, rounds / na))


if __name__ == "__main__":
    main()
