# -*- coding: utf-8 -*-
"""query_expand.py —— 查询同义词扩展

口语与法条术语之间存在稳定的替换关系（欠债→金钱债务、房东→出租人）。
按「原句子串」匹配词表，因为 jieba 会把「不还」切成「不 / 还」，按词匹配会漏。

扩展词的使用方式：
    BM25    追加到词表（提高字面召回）
    向量    拼接到查询文本末尾（提高语义召回，实测更有效）

同义词表：data/同义词表.json
"""

import json
import os

_TABLE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "..", "data", "同义词表.json")
_TABLE = {}


def load_table(path=_TABLE_PATH):
    global _TABLE
    if not _TABLE:
        with open(os.path.abspath(path), encoding="utf-8") as f:
            _TABLE = json.load(f)
    return _TABLE


def extras_for(text, table=None):
    """扫描原句，返回命中的同义词条目的所有扩展词（去重、保序）。"""
    table = table or load_table()
    out = []
    for key, terms in table.items():
        if key in text:
            for t in terms:
                if t not in out:
                    out.append(t)
    return out


def expand_text(text, table=None):
    """返回「原句 + 扩展词」的文本，供向量编码使用。"""
    extra = extras_for(text, table)
    return text + " " + " ".join(extra) if extra else text
