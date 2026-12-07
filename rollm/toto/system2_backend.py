"""Pluggable System 2 LLM Backend for Toto (Qwen4-35B-A3B / Qwen3.5 / Cosmos-Reason2 / ROLLM Local)."""

from __future__ import annotations

import json
import os
from typing import Any, Dict, Optional
import urllib.request

from rollm.toto.config import recommend_system2_profile


class System2BackendClient:
    """Routes slow conversational & mission-planning turns to an edge LLM on Jetson Orin.

    Supports any OpenAI-compatible local server (`llama.cpp` >= b12969 for Qwen4-35B-A3B,
    `vLLM`, `Ollama`, or `TensorRT Edge-LLM`) via env vars:
      - `TOTO_LLM_URL` (e.g. `http://127.0.0.1:8000/v1/chat/completions`)
      - `TOTO_LLM_MODEL` (defaults to recommended profile for `orin_ram_gb`)
      - `TOTO_LLM_API_KEY` (optional for local Orin servers)
      - `TOTO_LLM_REASONING_EFFORT` (`off` | `low` | `high` — Qwen4 native control!)

    Falls back gracefully to ROLLM's built-in System 2 engine if no external server is running.
    """

    def __init__(
        self,
        orin_ram_gb: int = 16,
        endpoint_url: Optional[str] = None,
        model_id: Optional[str] = None,
        reasoning_effort: Optional[str] = None,
    ) -> None:
        self.profile = recommend_system2_profile(ram_gb=orin_ram_gb, is_mobile=False)
        self.endpoint_url = (
            endpoint_url or os.environ.get("TOTO_LLM_URL", "")
        ).strip()
        self.model_id = (
            model_id or os.environ.get("TOTO_LLM_MODEL", "") or self.profile["model_id"]
        ).strip()
        self.reasoning_effort = (
            reasoning_effort
            or os.environ.get("TOTO_LLM_REASONING_EFFORT", "")
            or self.profile["reasoning_effort"]
        ).strip()
        self.api_key = os.environ.get("TOTO_LLM_API_KEY", "local-orin")

    def status(self) -> Dict[str, Any]:
        return {
            "external_configured": bool(self.endpoint_url),
            "endpoint_url": self.endpoint_url or "builtin_rollm_system2",
            "active_model": self.model_id,
            "reasoning_effort": self.reasoning_effort,
            "recommended_profile": self.profile,
        }

    def chat_completion(
        self,
        user_text: str,
        robot_context: str,
        timeout_sec: float = 8.0,
    ) -> Optional[str]:
        """Query local Orin Qwen4 / Qwen3.5 / Cosmos server if configured; return None to fall back."""
        if not self.endpoint_url:
            return None

        payload: Dict[str, Any] = {
            "model": self.model_id,
            "temperature": 0.4,
            "max_tokens": 180,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "You are Toto's conversational System 2 brain running on NVIDIA Jetson Orin. "
                        "Keep replies warm, concise, and grounded in Toto's live sensors. "
                        "Never override hardware safety limits or wheel tether locks.\n"
                        f"Live Toto state: {robot_context}"
                    ),
                },
                {"role": "user", "content": user_text},
            ],
        }
        # Qwen 4 natively supports controllable reasoning_effort ("off"/"low"/"high"/"xhigh")
        if "qwen4" in self.model_id.lower() and self.reasoning_effort:
            payload["reasoning_effort"] = self.reasoning_effort

        try:
            req = urllib.request.Request(
                self.endpoint_url,
                data=json.dumps(payload).encode("utf-8"),
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {self.api_key}",
                },
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
                body = json.loads(resp.read().decode("utf-8"))
                return str(body["choices"][0]["message"]["content"]).strip()
        except Exception:
            return None
