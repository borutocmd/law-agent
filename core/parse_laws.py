# -*- coding: utf-8 -*-
"""parse_laws.py —— 法条原文 → 八字段 JSONL

用法
----
    python parse_laws.py 民法典.txt --law 民法典 --version "2020年修正" \
        --source "https://flk.npc.gov.cn/..." \
        --out ../04_数据集/民法典.jsonl

支持输入: .txt / .html / .pdf

四条设计约束（踩过的坑，别改）
------------------------------
1. 稳定 ID = 法名-条号，永不自增。重跑切分不能变。
2. 「第X条之一」是独立条文，不是同一条的补充。
3. 正文里引用的「第X条」不切 —— 靠「是否在行首」判断，不是靠关键词。
4. 中文数字单独写函数转，不塞进正则。
"""

from __future__ import annotations

import argparse
import bisect
import json
import re
import sys
from pathlib import Path

# ---------------------------------------------------------------- 中文数字

_CN_DIGIT = {
    "零": 0, "〇": 0, "一": 1, "二": 2, "两": 2, "三": 3, "四": 4,
    "五": 5, "六": 6, "七": 7, "八": 8, "九": 9,
}
_CN_UNIT = {"十": 10, "百": 100, "千": 1000}


def cn_to_int(s: str) -> int:
    """第五百七十七条 → 577；一百零五 → 105；十 → 10。"""
    section, number = 0, 0
    for ch in s:
        if ch in _CN_DIGIT:
            number = _CN_DIGIT[ch]
        elif ch in _CN_UNIT:
            unit = _CN_UNIT[ch]
            if number == 0:
                number = 1
            section += number * unit
            number = 0
        else:
            raise ValueError("非法中文数字: %r" % ch)
    return section + number


# ---------------------------------------------------------------- 正则

# 条号：第五百七十七条 / 第九十九条之一
ART_RE = re.compile(r"第([一二三四五六七八九十百千零〇两]+)条(?:之([一二三四五六七八九十百千零〇两]+))?")

# 编/分编/章/节 标题行
CHAPTER_RE = re.compile(
    r"(?m)^[ \t\u3000]*(第[一二三四五六七八九十百]+(?:分编|编|章|节)|附[ \t\u3000]*则)[ \t\u3000]*(.*?)[ \t\u3000]*$"
)

# 行首判定：从上一个换行到匹配位置之间只有空白
_LINE_HEAD = re.compile(r"[^\n]*$")

_TERMINAL = "。！？；：…）」』”"


def is_line_start(text: str, pos: int) -> bool:
    line_start = text.rfind("\n", 0, pos) + 1
    return text[line_start:pos].strip() == ""


# ---------------------------------------------------------------- 读文件


def load_text(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix in (".txt", ".text", ".md"):
        return path.read_text(encoding="utf-8", errors="replace")
    if suffix in (".html", ".htm"):
        from bs4 import BeautifulSoup  # 懒加载

        soup = BeautifulSoup(path.read_text(encoding="utf-8", errors="replace"), "lxml")
        for tag in soup(["script", "style"]):
            tag.decompose()
        return soup.get_text("\n")
    if suffix == ".pdf":
        import fitz  # PyMuPDF，懒加载

        with fitz.open(path) as doc:
            return "\n".join(page.get_text() for page in doc)
    raise SystemExit("不支持的输入格式: %s（只认 txt / html / pdf）" % suffix)


# ---------------------------------------------------------------- 章节


def strip_chapters(text: str):
    """把章节标题行挖掉（用等长空白占位，保证后面的偏移不变）。

    返回 (干净文本, [(位置, 标题), ...])
    """
    marks = []

    def _blank(m):
        marks.append((m.start(), (m.group(1) + " " + m.group(2)).strip()))
        return " " * (m.end() - m.start())

    return CHAPTER_RE.sub(_blank, text), marks


class ChapterCursor:
    """按行位置推进的章节游标，给出当前条文所属的章节路径。"""

    def __init__(self, marks):
        self.marks = marks
        self.pos = [p for p, _ in marks]
        self.path = {}      # level -> 标题
        self.idx = 0

    def advance_to(self, pos: int) -> str:
        while self.idx < len(self.marks) and self.pos[self.idx] < pos:
            title = self.marks[self.idx][1]
            if title.startswith("附则"):
                self.path.clear()
                self.path["附则"] = "附则"
                self.idx += 1
                continue
            level = "分编" if title.startswith("第") and "分编" in title[: title.find(" ")] else title[title.find(" ") - 1 : title.find(" ")]
            if level == "编":
                self.path.clear()
            elif level == "分编":
                for k in list(self.path):
                    if k in ("章", "节"):
                        del self.path[k]
            elif level == "章":
                self.path.pop("节", None)
            self.path[level] = title
            self.idx += 1
        return " / ".join(self.path.values())


# ---------------------------------------------------------------- 切分


def split_articles(text: str, mode: str = "auto"):
    """返回 [(条号, 正文, 位置), ...]；条号形如 577 或 99之一。"""
    matches = list(ART_RE.finditer(text))
    heads = [m for m in matches if is_line_start(text, m.start())]

    if mode == "auto":
        # 行首命中占多数 → 源文件是「一条一行」的规整格式
        mode = "line" if len(heads) >= max(3, len(matches) // 2) else "inline"
    headers = heads if mode == "line" else matches

    chunks = []
    for i, m in enumerate(headers):
        start = m.end()
        end = headers[i + 1].start() if i + 1 < len(headers) else len(text)
        body = text[start:end]
        num_cn = m.group(1)
        sub_cn = m.group(2) 
        num = cn_to_int(num_cn)
        label = "%d" % num
        if sub_cn:
            label += "之%d" % cn_to_int(sub_cn)
        chunks.append((label, body, m.start()))

    return chunks, mode, len(matches) - len(heads)


def normalise(body: str) -> str:
    body = body.replace("\x00", " ")
    return re.sub(r"\s+", "", body).strip()


def heal(chunks, min_body: int = 0):
    """正文异常短的多半是被引用切碎的，并回上一条。"""
    out = []
    healed = 0
    for label, body, pos in chunks:
        clean = normalise(body)
        if out and len(clean) < min_body:
            prev = out[-1]
            out[-1] = (prev[0], prev[1] + clean, prev[2])
            healed += 1
            continue
        out.append((label, clean, pos))
    return out, healed


# ---------------------------------------------------------------- 组装


def build_records(chunks, marks, law, version, active, source):
    cursor = ChapterCursor(marks)
    records = []
    for label, body, pos in chunks:
        chapter = cursor.advance_to(pos)
        records.append(
            {
                "id": "%s-%s" % (law, label),
                "法名": law,
                "章": chapter,
                "条号": label,
                "正文": body,
                "时效": active,
                "来源": source,
                "版本": version,
            }
        )
    return records


def check(records, expect=None):
    problems = []
    seen = {}
    for r in records:
        seen[r["id"]] = seen.get(r["id"], 0) + 1
    dup = [k for k, v in seen.items() if v > 1]
    if dup:
        problems.append("重复 ID %d 个，例如 %s" % (len(dup), ", ".join(dup[:5])))

    empty = [r["id"] for r in records if not r["正文"]]
    if empty:
        problems.append("正文为空 %d 条，例如 %s" % (len(empty), ", ".join(empty[:5])))

    if expect is not None and len(records) != expect:
        problems.append("条数对不上：切出 %d，官方 %d" % (len(records), expect))

    return problems


def main(argv=None):
    ap = argparse.ArgumentParser(description="法条原文 → 八字段 JSONL")
    ap.add_argument("input", type=Path, help="源文件 .txt/.html/.pdf")
    ap.add_argument("--law", required=True, help="法名，如 民法典")
    ap.add_argument("--version", default="", help="版本，如 2020年修正")
    ap.add_argument("--active", default="现行有效", help="时效")
    ap.add_argument("--source", default="", help="来源 URL 或出处")
    ap.add_argument("--out", type=Path, help="输出 JSONL，缺省只统计不落盘")
    ap.add_argument("--expect", type=int, default=None, help="官方条数，用于对账")
    ap.add_argument("--mode", choices=["auto", "line", "inline"], default="auto")
    ap.add_argument("--min-body", type=int, default=8, help="短于此长度视为切碎并回上一条")
    args = ap.parse_args(argv)

    raw = load_text(args.input)
    text, marks = strip_chapters(raw)
    chunks, mode, inline_refs = split_articles(text, args.mode)
    if mode != "line":
        print("⚠ 切分模式判定为 %s（法律文本预期 line），继续执行仅供观察" % mode, file=sys.stderr)
    chunks, healed = heal(chunks, args.min_body)
    records = build_records(chunks, marks, args.law, args.version, args.active, args.source)

    problems = check(records, args.expect)

    print("源文件      : %s" % args.input, file=sys.stderr)
    print("切分模式    : %s（正文内引用 %d 处，未切）" % (mode, inline_refs), file=sys.stderr)
    print("切出条文    : %d 条" % len(records), file=sys.stderr)
    print("并回碎片    : %d 段" % healed, file=sys.stderr)
    if records:
        lens = sorted(len(r["正文"]) for r in records)
        print("正文长度    : 最短 %d / 中位 %d / 最长 %d" % (lens[0], lens[len(lens) // 2], lens[-1]), file=sys.stderr)
        print("前三条      : %s" % " | ".join(r["id"] for r in records[:3]), file=sys.stderr)
    for p in problems:
        print("⚠ %s" % p, file=sys.stderr)

    if args.expect is not None and len(records) != args.expect:
        print("✗ 条数对账失败：切出 %d，期望 %d，未写出文件" % (len(records), args.expect), file=sys.stderr)
        return 1

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("w", encoding="utf-8", newline="\n") as f:
            for r in records:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print("已写出      : %s" % args.out, file=sys.stderr)

    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
