"""Minimal LLM chat client (stdlib only) for the assistant.

Providers are configured in ``voxel/metadata.toml`` ``[assistant.llm.providers.*]``:
the irmo server (OpenAI Chat Completions over an SSH tunnel) and the NSLS-II AI
Foundry gateway (OpenAI Responses for GPT/Llama, Anthropic Messages for Claude).
The assistant always talks Chat Completions format; other APIs are adapted here.

Env overrides: VOXEL_LLM_PROVIDER, VOXEL_LLM_BASE_URL, VOXEL_LLM_MODEL,
VOXEL_LLM_API_KEY, VOXEL_LLM_API_KEY_FILE, VOXEL_LLM_THINKING, VOXEL_LLM_TIMEOUT.
"""

from __future__ import annotations

import http.client
import json
import os
import re
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from typing import Any, Optional

from voxel.metadata import META, env_or

_THINK_RE = re.compile(r"<think>.*?</think>", re.S)
_TOOL_CALL_RE = re.compile(r"<tool_call>(.*?)(?:</tool_call>|$)", re.S)
_XML_FUNC_RE = re.compile(r"<function=([\w.\-]+)>(.*?)</function>", re.S)
_XML_PARAM_RE = re.compile(r"<parameter=([\w.\-]+)>(.*?)</parameter>", re.S)
_DATA_URL_RE = re.compile(r"^data:([^;,]+);base64,(.*)$", re.S)
_APIS = ("chat", "responses", "anthropic")
ANTHROPIC_VERSION = "2023-06-01"


class LLMError(RuntimeError):
    pass


def _read_api_key(prov: dict) -> tuple[str, str]:
    """Return ``(key, problem)``; ``problem`` explains why a configured key file was not used."""
    key = os.environ.get("VOXEL_LLM_API_KEY", "").strip()
    if not key and prov.get("api_key_env"):
        key = os.environ.get(prov["api_key_env"], "").strip()
    if key:
        return key, ""
    path = env_or("VOXEL_LLM_API_KEY_FILE", prov.get("api_key_file", ""))
    if not path:
        return "", ""
    path = Path(path).expanduser()
    try:
        if path.stat().st_mode & 0o077:
            return "", f"{path} is accessible by other users; run `chmod 600 {path}`."
        return path.read_text().strip(), ""
    except OSError:
        return "", ""


def _text_of(content) -> str:
    if isinstance(content, list):
        return " ".join(p.get("text", "") for p in content if p.get("type") == "text")
    return content or ""


class LLMClient:
    def __init__(
        self,
        base_url: Optional[str] = None,
        model: Optional[str] = None,
        api_key: Optional[str] = None,
        provider: Optional[str] = None,
    ):
        cfg = META["assistant"]["llm"]
        self.provider = provider or env_or("VOXEL_LLM_PROVIDER", cfg["provider"])
        prov = cfg["providers"].get(self.provider)
        if prov is None:
            raise LLMError(
                f"Unknown LLM provider '{self.provider}'; use one of {sorted(cfg['providers'])}."
            )
        self.api = prov["api"]
        if self.api not in _APIS:
            raise LLMError(f"Provider '{self.provider}': api must be one of {_APIS}, not '{self.api}'.")
        self.auth = prov.get("auth", "bearer")
        self.key_hint = " or ".join(
            x for x in (prov.get("api_key_env"), prov.get("api_key_file")) if x
        ) or "VOXEL_LLM_API_KEY"
        self.max_tokens = int(prov.get("max_tokens", 8192))
        self.base_url = (base_url or env_or("VOXEL_LLM_BASE_URL", prov["base_url"])).rstrip("/")
        self.model = model or env_or("VOXEL_LLM_MODEL", prov.get("model", "")) or None
        self.api_key, self.key_problem = (api_key, "") if api_key else _read_api_key(prov)
        self.thinking = env_or("VOXEL_LLM_THINKING", bool(cfg["thinking"]))
        self.timeout = env_or("VOXEL_LLM_TIMEOUT", float(cfg["timeout"]))
        # Flipped on when the server rejects native tool calling; tool calls are then parsed from text.
        self.inline_tools = False
        # Reasoning models (e.g. gpt-5.x) reject a temperature; dropped after the first refusal.
        self.send_temperature = True

    def _request(self, path: str, payload: Optional[dict] = None) -> dict:
        if self.key_problem:
            raise LLMError(f"API key not used: {self.key_problem}")
        data = json.dumps(payload).encode() if payload is not None else None
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            if self.auth == "x-api-key":
                headers["x-api-key"] = self.api_key
            else:
                headers["Authorization"] = f"Bearer {self.api_key}"
        if self.api == "anthropic":
            headers["anthropic-version"] = ANTHROPIC_VERSION
        req = urllib.request.Request(
            self.base_url + path,
            data=data,
            method="POST" if data is not None else "GET",
            headers=headers,
        )
        for attempt in range(2):
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    return json.loads(resp.read().decode())
            except urllib.error.HTTPError as exc:
                body = exc.read().decode(errors="replace")
                if exc.code == 401:
                    raise LLMError(
                        f"HTTP 401: missing or wrong API key for provider '{self.provider}' (set {self.key_hint})."
                    ) from exc
                if exc.code == 406:
                    raise LLMError(
                        "HTTP 406: the gateway's web application firewall blocked the request; "
                        "start a new chat and rephrase."
                    ) from exc
                raise LLMError(f"HTTP {exc.code}: {body[:500]}") from exc
            except urllib.error.URLError as exc:
                hint = (
                    " Is the irmo server running (`irmo status`) and the tunnel open (`ssh -N irmo`)?"
                    if self.provider == "irmo" else ""
                )
                raise LLMError(f"Cannot reach LLM server at {self.base_url}: {exc.reason}.{hint}") from exc
            # Raised raw by http.client (not wrapped in URLError) when the peer drops the connection.
            except (ConnectionError, http.client.HTTPException) as exc:
                if attempt == 0:
                    continue
                if self.provider == "irmo":
                    hint = (
                        " The SSH tunnel accepted the connection but nothing answered on the node: "
                        "check `irmo status` there (server stopped or still loading) and restart `ssh -N irmo`."
                    )
                else:
                    hint = " The gateway dropped the connection; retry, or start a new chat if it repeats."
                raise LLMError(
                    f"Connection to {self.base_url} was closed ({type(exc).__name__}: {exc}).{hint}"
                ) from exc
        raise AssertionError("unreachable")

    def resolve_model(self) -> str:
        if not self.model:
            if self.api != "chat":
                raise LLMError(f"Provider '{self.provider}' needs a model name (set VOXEL_LLM_MODEL).")
            models = self._request("/models").get("data") or []
            if not models:
                raise LLMError("LLM server reports no models.")
            self.model = models[0]["id"]
        return self.model

    def chat(self, messages: list, tools: Optional[list] = None) -> dict:
        """Send one turn (Chat Completions messages/tools); return ``{"content", "tool_calls"}``."""
        send = {"chat": self._chat, "responses": self._responses, "anthropic": self._anthropic}[self.api]
        try:
            return send(messages, tools)
        except LLMError as exc:
            msg = str(exc)
            if self.send_temperature and "HTTP 400" in msg and "temperature" in msg.lower():
                self.send_temperature = False
                return send(messages, tools)
            raise

    def _chat(self, messages: list, tools: Optional[list]) -> dict:
        payload: dict[str, Any] = {
            "model": self.resolve_model(),
            "messages": messages,
            "chat_template_kwargs": {"enable_thinking": self.thinking},
        }
        if self.send_temperature:
            payload["temperature"] = 0.2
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
                return self._chat(messages, tools)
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

    # ---- OpenAI Responses API ---------------------------------------------
    def _responses(self, messages: list, tools: Optional[list]) -> dict:
        items: list[dict] = []
        for m in messages:
            role, content = m.get("role"), m.get("content")
            if role == "tool":
                items.append({"type": "function_call_output", "call_id": m.get("tool_call_id", ""),
                              "output": _text_of(content)})
                continue
            if role == "assistant":
                if _text_of(content):
                    items.append({"role": "assistant", "content": _text_of(content)})
                for c in m.get("tool_calls") or []:
                    fn = c.get("function", {})
                    args = fn.get("arguments") or "{}"
                    items.append({"type": "function_call", "call_id": c.get("id", ""), "name": fn.get("name", ""),
                                  "arguments": args if isinstance(args, str) else json.dumps(args)})
                continue
            if isinstance(content, list):
                parts = []
                for p in content:
                    if p.get("type") == "text":
                        parts.append({"type": "input_text", "text": p.get("text", "")})
                    elif p.get("type") == "image_url":
                        parts.append({"type": "input_image", "image_url": p["image_url"]["url"]})
                items.append({"role": role, "content": parts})
            else:
                items.append({"role": role, "content": content or ""})
        payload: dict[str, Any] = {"model": self.resolve_model(), "input": items, "store": False}
        if self.send_temperature:
            payload["temperature"] = 0.2
        if self.thinking:
            payload["reasoning"] = {"effort": "high"}
        if tools:
            # strict defaults to true in the Responses API, which rejects free-form object params.
            payload["tools"] = [{"type": "function", **t["function"], "strict": False} for t in tools]
        result = self._request("/responses", payload)
        text, calls = [], []
        for item in result.get("output") or []:
            if item.get("type") == "message":
                text += [c.get("text", "") for c in item.get("content") or [] if c.get("type") == "output_text"]
            elif item.get("type") == "function_call":
                calls.append({"id": item.get("call_id", ""), "type": "function",
                              "function": {"name": item.get("name", ""), "arguments": item.get("arguments") or "{}"}})
        return {"content": "".join(text).strip(), "tool_calls": calls}

    # ---- Anthropic Messages API -------------------------------------------
    def _anthropic(self, messages: list, tools: Optional[list]) -> dict:
        system, turns = [], []

        def add(role: str, blocks: list):
            if not blocks:
                return
            if turns and turns[-1]["role"] == role:  # roles must alternate
                turns[-1]["content"] += blocks
            else:
                turns.append({"role": role, "content": blocks})

        for m in messages:
            role, content = m.get("role"), m.get("content")
            if role == "system":
                system.append(_text_of(content))
            elif role == "tool":
                add("user", [{"type": "tool_result", "tool_use_id": m.get("tool_call_id", ""),
                              "content": _text_of(content)}])
            elif role == "assistant":
                blocks = [{"type": "text", "text": _text_of(content)}] if _text_of(content) else []
                for c in m.get("tool_calls") or []:
                    fn = c.get("function", {})
                    args = fn.get("arguments") or {}
                    try:
                        args = json.loads(args) if isinstance(args, str) else args
                    except json.JSONDecodeError:
                        args = {}
                    blocks.append({"type": "tool_use", "id": c.get("id", ""), "name": fn.get("name", ""),
                                   "input": args})
                add("assistant", blocks)
            elif isinstance(content, list):
                blocks = []
                for p in content:
                    if p.get("type") == "text":
                        blocks.append({"type": "text", "text": p.get("text", "")})
                    elif p.get("type") == "image_url" and (d := _DATA_URL_RE.match(p["image_url"]["url"])):
                        blocks.append({"type": "image", "source": {"type": "base64", "media_type": d.group(1),
                                                                   "data": d.group(2)}})
                add("user", blocks)
            elif content:
                add("user", [{"type": "text", "text": content}])
        payload: dict[str, Any] = {"model": self.resolve_model(), "max_tokens": self.max_tokens, "messages": turns}
        if system:
            payload["system"] = "\n\n".join(system)
        if self.send_temperature:
            payload["temperature"] = 0.2
        if tools:
            payload["tools"] = [
                {"name": t["function"]["name"], "description": t["function"].get("description", ""),
                 "input_schema": t["function"].get("parameters") or {"type": "object", "properties": {}}}
                for t in tools
            ]
        result = self._request("/v1/messages", payload)
        text, calls = [], []
        for block in result.get("content") or []:
            if block.get("type") == "text":
                text.append(block.get("text", ""))
            elif block.get("type") == "tool_use":
                calls.append({"id": block.get("id", ""), "type": "function",
                              "function": {"name": block.get("name", ""),
                                           "arguments": json.dumps(block.get("input") or {})}})
        return {"content": "".join(text).strip(), "tool_calls": calls}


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
