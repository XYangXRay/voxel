"""Minimal OpenAI-compatible chat client (stdlib only) for a vLLM/Qwen server.

Configuration (environment variables):
    VOXEL_LLM_BASE_URL   default ``http://localhost:8000/v1``
    VOXEL_LLM_MODEL      default: first model reported by ``/models``
    VOXEL_LLM_API_KEY    default ``EMPTY``
    VOXEL_LLM_THINKING   ``1`` enables Qwen thinking mode (slower), default off
    VOXEL_LLM_TIMEOUT    request timeout in seconds, default 600
"""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
import uuid
from typing import Any, Optional

_THINK_RE = re.compile(r"<think>.*?</think>", re.S)
_TOOL_CALL_RE = re.compile(r"<tool_call>(.*?)(?:</tool_call>|$)", re.S)
_XML_FUNC_RE = re.compile(r"<function=([\w.\-]+)>(.*?)</function>", re.S)
_XML_PARAM_RE = re.compile(r"<parameter=([\w.\-]+)>(.*?)</parameter>", re.S)


class LLMError(RuntimeError):
    pass


class LLMClient:
    def __init__(
        self,
        base_url: Optional[str] = None,
        model: Optional[str] = None,
        api_key: Optional[str] = None,
    ):
        self.base_url = (
            base_url or os.environ.get("VOXEL_LLM_BASE_URL") or "http://localhost:8000/v1"
        ).rstrip("/")
        self.model = model or os.environ.get("VOXEL_LLM_MODEL") or None
        self.api_key = api_key or os.environ.get("VOXEL_LLM_API_KEY") or "EMPTY"
        self.thinking = os.environ.get("VOXEL_LLM_THINKING", "0").lower() in ("1", "true", "yes")
        self.timeout = float(os.environ.get("VOXEL_LLM_TIMEOUT", "600"))
        # Flipped on when the server rejects native tool calling (vLLM started
        # without --enable-auto-tool-choice); tool calls are then parsed from text.
        self.inline_tools = False

    def _request(self, path: str, payload: Optional[dict] = None) -> dict:
        data = json.dumps(payload).encode() if payload is not None else None
        req = urllib.request.Request(
            self.base_url + path,
            data=data,
            method="POST" if data is not None else "GET",
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                return json.loads(resp.read().decode())
        except urllib.error.HTTPError as exc:
            body = exc.read().decode(errors="replace")
            raise LLMError(f"HTTP {exc.code}: {body[:500]}") from exc
        except urllib.error.URLError as exc:
            raise LLMError(f"Cannot reach LLM server at {self.base_url}: {exc.reason}") from exc

    def resolve_model(self) -> str:
        if not self.model:
            models = self._request("/models").get("data") or []
            if not models:
                raise LLMError("LLM server reports no models.")
            self.model = models[0]["id"]
        return self.model

    def chat(self, messages: list, tools: Optional[list] = None) -> dict:
        """Send one chat turn; return ``{"content": str, "tool_calls": [...]}``."""
        payload: dict[str, Any] = {
            "model": self.resolve_model(),
            "messages": messages,
            "temperature": 0.2,
            "chat_template_kwargs": {"enable_thinking": self.thinking},
        }
        if tools:
            payload["tools"] = tools
            if self.inline_tools:
                payload["tool_choice"] = "none"
        try:
            result = self._request("/chat/completions", payload)
        except LLMError as exc:
            msg = str(exc)
            if tools and not self.inline_tools and "tool" in msg.lower() and "HTTP 400" in msg:
                self.inline_tools = True
                return self.chat(messages, tools)
            raise
        msg = (result.get("choices") or [{}])[0].get("message") or {}
        content = msg.get("content") or ""
        # Thinking may arrive inline; drop it (including an unopened "...</think>").
        content = _THINK_RE.sub("", content)
        if "</think>" in content:
            content = content.split("</think>", 1)[1]
        tool_calls = msg.get("tool_calls") or []
        if not tool_calls:
            tool_calls, content = parse_inline_tool_calls(content)
        return {"content": content.strip(), "tool_calls": tool_calls}


def parse_inline_tool_calls(content: str):
    """Extract Qwen-style ``<tool_call>`` blocks (JSON or XML) from plain text."""
    calls = []
    for block in _TOOL_CALL_RE.findall(content):
        block = block.strip()
        name, args = None, {}
        if block.startswith("{"):
            try:
                obj = json.loads(block)
                name = obj.get("name")
                args = obj.get("arguments") or {}
            except json.JSONDecodeError:
                continue
        else:
            m = _XML_FUNC_RE.search(block + ("</function>" if "</function>" not in block else ""))
            if m:
                name = m.group(1)
                for key, val in _XML_PARAM_RE.findall(m.group(2)):
                    val = val.strip()
                    try:
                        args[key] = json.loads(val)
                    except json.JSONDecodeError:
                        args[key] = val
        if name:
            calls.append(
                {
                    "id": f"call_{uuid.uuid4().hex[:12]}",
                    "type": "function",
                    "function": {
                        "name": name,
                        "arguments": args if isinstance(args, str) else json.dumps(args),
                    },
                }
            )
    if calls:
        content = _TOOL_CALL_RE.sub("", content)
    return calls, content
