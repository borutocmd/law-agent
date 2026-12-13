#!/usr/bin/env bash
# run_server.sh —— 启动问答服务（后台常驻，Ctrl+C 停止）
# 用法：bash core/run_server.sh       然后浏览器打开 http://127.0.0.1:8000
set -e
cd "$(dirname "$0")"
set -a
. ../.env
set +a
exec /home/muli/project/NLP_lab/.venv/bin/python -m uvicorn serve:app --host 127.0.0.1 --port 8000
wsl bash /mnt/d/workspace/law-agent/core/run_server.sh