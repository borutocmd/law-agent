#!/usr/bin/env bash
# ask.sh —— 命令行问一句（走完整 agent 循环）
# 用法：bash ask.sh "试用期最长多久"
set -e
cd "$(dirname "$0")"
set -a
. ./.env
set +a
/home/muli/project/NLP_lab/.venv/bin/python agent/loop.py "$1"
