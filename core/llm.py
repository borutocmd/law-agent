# -*- coding: utf-8 -*-
"""llm.py —— 通用大模型调用（OpenAI 兼容接口）

支持通义千问、DeepSeek、智谱、ollama 等任何兼容 /v1/chat/completions 的服务。

环境变量：
    LLM_API_KEY    必填，密钥
    LLM_BASE_URL   选填，默认通义千问
    LLM_MODEL      选填，默认 qwen-plus

用法：
    from llm import chat
    print(chat([{"role": "user", "content": "你好"}]))
"""

import json
import os
import time
import urllib.error
import urllib.request

DEFAULT_BASE = "https://maas.qianwenaiapi.com/compatible-mode/v1"
DEFAULT_MODEL = "qwen-plus"


def chat(messages, model=None, temperature=0.0, max_tokens=600, timeout=60, retries=2):
    """发送对话请求，返回 (回答文本, 用量字典)。

    失败时抛 RuntimeError，附带 HTTP 状态码与响应体，方便定位。
    """
    key = os.environ.get("LLM_API_KEY") or os.environ.get("DASHSCOPE_API_KEY")
    if not key:
        raise RuntimeError("未设置 LLM_API_KEY 或 DASHSCOPE_API_KEY")

    base = os.environ.get("LLM_BASE_URL", DEFAULT_BASE).rstrip("/")
    model = model or os.environ.get("LLM_MODEL", DEFAULT_MODEL)
    payload = json.dumps({
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }).encode("utf-8")

    last_err = None
    for attempt in range(retries + 1):
        req = urllib.request.Request(
            base + "/chat/completions",
            data=payload,
            headers={"Content-Type": "application/json", "Authorization": "Bearer " + key},
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            content = body["choices"][0]["message"]["content"]
            return content, body.get("usage", {})
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", "ignore")[:300]
            last_err = "HTTP %s: %s" % (e.code, detail)
        except Exception as e:                     # 网络超时等
            last_err = str(e)
        time.sleep(1.5 * (attempt + 1))
    raise RuntimeError("调用失败：" + str(last_err))


if __name__ == "__main__":
    print(chat([{"role": "user", "content": "用一句话说明什么是合同"}]))
