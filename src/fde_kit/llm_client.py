"""
OpenAI 兼容的 LLM 客户端（仅用标准库 urllib，不引入额外 SDK）。

为什么手写一个最小客户端？
- 交付现场经常只有内网代理 / vLLM / Ollama / 国产模型兼容接口，越少依赖越容易落地；
- 统一走 /chat/completions 协议，改 FDE_LLM_BASE_URL + FDE_LLM_MODEL 即可切换模型；
- 明确超时与异常类型，方便上层做“LLM 失败自动降级到抽取式回答”。

安全说明：API Key 只从环境变量读取，不写入代码和日志。
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Dict, List, Optional


class LLMCallError(RuntimeError):
    """LLM 调用失败（网络错误、超时、非 200、响应格式异常等）。"""


@dataclass
class LLMResult:
    text: str
    model: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: float = 0.0


class LLMClient:
    def __init__(self, base_url: str, api_key: str, model: str, timeout_s: int = 30) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.timeout_s = int(timeout_s)

    def chat(self, messages: List[Dict[str, str]], temperature: float = 0.0, max_tokens: int = 600) -> LLMResult:
        """
        调用 /chat/completions。

        temperature=0：知识库问答要的是稳定、可复现，不需要发挥创造力。
        失败直接抛 LLMCallError，由 pipeline 决定降级策略。
        """
        url = f"{self.base_url}/chat/completions"
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": False,
        }
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        started = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
        except urllib.error.HTTPError as exc:
            # 只截取前 200 字符错误信息，避免把冗长响应或敏感头写进日志
            detail = ""
            try:
                detail = exc.read().decode("utf-8", errors="replace")[:200]
            except Exception:  # noqa: BLE001
                pass
            raise LLMCallError(f"LLM HTTP {exc.code}: {detail}") from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise LLMCallError(f"LLM 网络请求失败: {exc}") from exc

        latency_ms = (time.perf_counter() - started) * 1000.0
        try:
            data = json.loads(raw)
            text = data["choices"][0]["message"]["content"] or ""
            usage = data.get("usage") or {}
            return LLMResult(
                text=text.strip(),
                model=data.get("model", self.model),
                prompt_tokens=int(usage.get("prompt_tokens", 0)),
                completion_tokens=int(usage.get("completion_tokens", 0)),
                latency_ms=round(latency_ms, 2),
            )
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise LLMCallError(f"LLM 响应解析失败: {exc}") from exc
