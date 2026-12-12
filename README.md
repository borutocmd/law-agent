# 法律条文问答 Agent

基于《中华人民共和国民法典》的条文检索与问答系统，带自检与查询改写循环。

## 目录

```
core/    检索与生成的底层模块
agent/   agent 循环（待实现）
data/    法条数据与同义词表
```

## 现状

- 已完成：两路召回（BM25 + 向量）、RRF 融合、交叉编码器重排、引用校验、自检判断、FastAPI 服务
- 进行中：让模型自己决定「要不要换个问法再查一次」

## 快速开始

```bash
# 依赖：torch、faiss、sentence-transformers、rank_bm25、jieba、fastapi
# 模型目录：~/project/NLP_lab/models

# 端到端问答
wsl bash -lc 'cd core && set -a && . ../.env && set +a && python -c "import serve"'
```

## 说明

本目录自 `thesis/05_代码` 复制而来，之后独立演进，不再与毕设目录同步。
