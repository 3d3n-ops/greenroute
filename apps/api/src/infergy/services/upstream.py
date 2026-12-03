"""Async upstream dispatch to OpenAI, Anthropic, and Gemini.

Adapts the patterns from greenroute.api_bench (build_request, StreamParser,
sse_events, retry logic) for async httpx streaming. Every upstream response
is normalized to OpenAI-format SSE chunks so the gateway is a drop-in replacement.
"""

from __future__ import annotations

import asyncio
import json
import time
from dataclasses import dataclass, field
from typing import AsyncIterator

import httpx

from infergy.config import get_settings

ANTHROPIC_VERSION = "2026-10-21"
RETRY_STATUSES = frozenset({408, 409, 429, 500, 502, 503, 504, 529})


# ---------------------------------------------------------------- provider registry


@dataclass(frozen=True)
class ProviderConfig:
    name: str
    kind: str  # openai | anthropic | gemini
    base_url: str
    key_header: str
    key_value: str


def _get_providers() -> dict[str, ProviderConfig]:
    s = get_settings()
    providers = {}
    if s.openai_api_key:
        providers["openai"] = ProviderConfig(
            "openai", "openai", "https://api.openai.com/v1",
            "Authorization", f"Bearer {s.openai_api_key}",
        )
    if s.anthropic_api_key:
        providers["anthropic"] = ProviderConfig(
            "anthropic", "anthropic", "https://api.anthropic.com/v1",
            "x-api-key", s.anthropic_api_key,
        )
    if s.gemini_api_key:
        providers["gemini"] = ProviderConfig(
            "gemini", "gemini", "https://generativelanguage.googleapis.com/v1beta",
            "x-goog-api-key", s.gemini_api_key,
        )
    return providers


# Well-known model → provider mapping
MODEL_PROVIDERS: dict[str, str] = {
    "gpt-4o": "openai",
    "gpt-4o-mini": "openai",
    "gpt-4.1": "openai",
    "gpt-4.1-mini": "openai",
    "gpt-4.1-nano": "openai",
    "o3": "openai",
    "o3-mini": "openai",
    "o4-mini": "openai",
    "claude-opus-4": "anthropic",
    "claude-sonnet-4": "anthropic",
    "claude-sonnet-4-5": "anthropic",
    "claude-haiku-4": "anthropic",
    "claude-opus-5-5": "anthropic",
    "claude-sonnet-5-5": "anthropic",
    "claude-haiku-5-5": "anthropic",
    "gemini-2.5-pro": "gemini",
    "gemini-2.5-flash": "gemini",
}


def resolve_provider(model: str) -> str | None:
    if model in MODEL_PROVIDERS:
        return MODEL_PROVIDERS[model]
    for prefix, provider in [("gpt-", "openai"), ("o3", "openai"), ("o4", "openai"),
                              ("claude-", "anthropic"), ("gemini-", "gemini")]:
        if model.startswith(prefix):
            return provider
    return None


# ---------------------------------------------------------------- request building


def _build_openai_request(
    provider: ProviderConfig, model: str, messages: list[dict],
    max_tokens: int | None, temperature: float | None,
) -> tuple[str, dict, dict]:
    body: dict = {
        "model": model,
        "messages": messages,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if max_tokens:
        body["max_completion_tokens"] = max_tokens
    if temperature is not None:
        body["temperature"] = temperature
    headers = {
        provider.key_header: provider.key_value,
        "Content-Type": "application/json",
    }
    return f"{provider.base_url}/chat/completions", headers, body


def _build_anthropic_request(
    provider: ProviderConfig, model: str, messages: list[dict],
    max_tokens: int | None, temperature: float | None,
) -> tuple[str, dict, dict]:
    system_parts = [m["content"] for m in messages if m["role"] == "system"]
    body: dict = {
        "model": model,
        "max_tokens": max_tokens or 4096,
        "messages": [m for m in messages if m["role"] != "system"],
        "stream": True,
    }
    if system_parts:
        body["system"] = "\n\n".join(system_parts)
    headers = {
        provider.key_header: provider.key_value,
        "anthropic-version": ANTHROPIC_VERSION,
        "content-type": "application/json",
    }
    return f"{provider.base_url}/messages", headers, body


def _build_gemini_request(
    provider: ProviderConfig, model: str, messages: list[dict],
    max_tokens: int | None, temperature: float | None,
) -> tuple[str, dict, dict]:
    gen: dict = {}
    if max_tokens:
        gen["maxOutputTokens"] = max_tokens
    if temperature is not None:
        gen["temperature"] = temperature
    contents = [
        {
            "role": "model" if m["role"] == "assistant" else "user",
            "parts": [{"text": m["content"]}],
        }
        for m in messages if m["role"] != "system"
    ]
    body: dict = {"contents": contents, "generationConfig": gen}
    system_parts = [m["content"] for m in messages if m["role"] == "system"]
    if system_parts:
        body["systemInstruction"] = {"parts": [{"text": "\n\n".join(system_parts)}]}
    headers = {
        provider.key_header: provider.key_value,
        "Content-Type": "application/json",
    }
    url = f"{provider.base_url}/models/{model}:streamGenerateContent?alt=sse"
    return url, headers, body


BUILD_FNS = {
    "openai": _build_openai_request,
    "anthropic": _build_anthropic_request,
    "gemini": _build_gemini_request,
}


# ---------------------------------------------------------------- stream normalization


@dataclass
class UsageInfo:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    reasoning_tokens: int = 0
    cached_tokens: int = 0


@dataclass
class StreamState:
    text: str = ""
    reasoning_text: str = ""
    usage: UsageInfo = field(default_factory=UsageInfo)
    finish_reason: str | None = None
    ttft_s: float | None = None
    error: str | None = None
    _t0: float = field(default_factory=time.perf_counter)
    _anthropic_usage: dict = field(default_factory=dict)

    def _mark_ttft(self):
        if self.ttft_s is None:
            self.ttft_s = time.perf_counter() - self._t0


def _openai_chunk_to_delta(ev: dict, state: StreamState) -> str | None:
    """Process an OpenAI SSE event, return an OpenAI-format chunk string or None."""
    if ev.get("error"):
        state.error = str(ev["error"])[:300]
        return None

    for ch in ev.get("choices") or []:
        d = ch.get("delta") or {}
        rc = d.get("reasoning_content") or d.get("reasoning")
        if rc:
            state._mark_ttft()
            state.reasoning_text += rc
        content = d.get("content")
        if content:
            state._mark_ttft()
            state.text += content
        if ch.get("finish_reason"):
            state.finish_reason = ch["finish_reason"]

    if ev.get("usage"):
        u = ev["usage"]
        state.usage.prompt_tokens = u.get("prompt_tokens", 0)
        state.usage.completion_tokens = u.get("completion_tokens", 0)
        state.usage.reasoning_tokens = (u.get("completion_tokens_details") or {}).get("reasoning_tokens", 0)
        state.usage.cached_tokens = (u.get("prompt_tokens_details") or {}).get("cached_tokens", 0)

    # For OpenAI, the event is already in the right format — pass through
    return json.dumps(ev)


def _anthropic_to_openai_chunk(ev: dict, state: StreamState, request_id: str, model: str) -> str | None:
    t = ev.get("type")
    delta_content = None

    if t == "message_start":
        state._anthropic_usage = dict((ev.get("message") or {}).get("usage") or {})
        return None
    elif t == "content_block_delta":
        d = ev.get("delta") or {}
        if d.get("type") == "text_delta":
            state._mark_ttft()
            txt = d.get("text", "")
            state.text += txt
            delta_content = txt
        elif d.get("type") == "thinking_delta":
            state._mark_ttft()
            state.reasoning_text += d.get("thinking", "")
            return None
    elif t == "content_block_start":
        cb = ev.get("content_block") or {}
        if cb.get("type") in ("thinking", "redacted_thinking"):
            state._mark_ttft()
        return None
    elif t == "message_delta":
        d = ev.get("delta") or {}
        if d.get("stop_reason"):
            state.finish_reason = {"end_turn": "stop", "max_tokens": "length"}.get(d["stop_reason"], d["stop_reason"])
        state._anthropic_usage.update(ev.get("usage") or {})
        u = state._anthropic_usage
        state.usage.prompt_tokens = u.get("input_tokens", 0) + u.get("cache_read_input_tokens", 0) + u.get("cache_creation_input_tokens", 0)
        state.usage.completion_tokens = u.get("output_tokens", 0)
        state.usage.reasoning_tokens = (u.get("output_tokens_details") or {}).get("thinking_tokens", 0)
        state.usage.cached_tokens = u.get("cache_read_input_tokens", 0)
    elif t == "error":
        state.error = str(ev.get("error"))[:300]
        return None
    else:
        return None

    if delta_content is None and state.finish_reason is None:
        return None

    chunk = {
        "id": f"chatcmpl-{request_id}",
        "object": "chat.completion.chunk",
        "created": int(time.time()),
        "model": model,
        "choices": [{
            "index": 0,
            "delta": {"content": delta_content} if delta_content else {},
            "finish_reason": state.finish_reason if state.finish_reason and delta_content is None else None,
        }],
    }
    return json.dumps(chunk)


def _gemini_to_openai_chunk(ev: dict, state: StreamState, request_id: str, model: str) -> str | None:
    if ev.get("error"):
        state.error = str(ev["error"])[:300]
        return None

    delta_content = None
    for c in ev.get("candidates") or []:
        for part in (c.get("content") or {}).get("parts") or []:
            if part.get("thought"):
                state._mark_ttft()
                state.reasoning_text += part.get("text", "")
            elif part.get("text"):
                state._mark_ttft()
                txt = part["text"]
                state.text += txt
                delta_content = (delta_content or "") + txt
        fr = c.get("finishReason")
        if fr:
            state.finish_reason = {"STOP": "stop", "MAX_TOKENS": "length"}.get(fr, fr)

    if ev.get("usageMetadata"):
        u = ev["usageMetadata"]
        state.usage.prompt_tokens = u.get("promptTokenCount", 0)
        cand = u.get("candidatesTokenCount", 0)
        thoughts = u.get("thoughtsTokenCount", 0)
        state.usage.completion_tokens = cand + thoughts
        state.usage.reasoning_tokens = thoughts
        state.usage.cached_tokens = u.get("cachedContentTokenCount", 0)

    if delta_content is None and state.finish_reason is None:
        return None

    chunk = {
        "id": f"chatcmpl-{request_id}",
        "object": "chat.completion.chunk",
        "created": int(time.time()),
        "model": model,
        "choices": [{
            "index": 0,
            "delta": {"content": delta_content} if delta_content else {},
            "finish_reason": state.finish_reason if state.finish_reason and delta_content is None else None,
        }],
    }
    return json.dumps(chunk)


NORMALIZERS = {
    "openai": _openai_chunk_to_delta,
    "anthropic": _anthropic_to_openai_chunk,
    "gemini": _gemini_to_openai_chunk,
}


# ---------------------------------------------------------------- main dispatch


class UpstreamError(Exception):
    def __init__(self, status: int, detail: str):
        self.status = status
        self.detail = detail
        super().__init__(f"upstream {status}: {detail}")


async def stream_completion(
    model: str,
    messages: list[dict],
    request_id: str,
    *,
    max_tokens: int | None = None,
    temperature: float | None = None,
    max_retries: int = 3,
) -> AsyncIterator[str]:
    """Stream an OpenAI-format SSE response from the best available upstream.

    Yields lines like 'data: {...}\\n\\n' and a final 'data: [DONE]\\n\\n'.
    """
    providers = _get_providers()
    provider_name = resolve_provider(model)
    if not provider_name or provider_name not in providers:
        available = ", ".join(providers.keys()) or "none (no API keys configured)"
        raise UpstreamError(400, f"No provider for model {model!r}. Available providers: {available}")

    provider = providers[provider_name]
    build_fn = BUILD_FNS[provider.kind]
    url, headers, body = build_fn(provider, model, messages, max_tokens, temperature)

    state = StreamState()
    normalizer = NORMALIZERS[provider.kind]

    async with httpx.AsyncClient(timeout=httpx.Timeout(900.0, connect=15.0)) as client:
        attempt = 0
        while True:
            attempt += 1
            try:
                async with client.stream("POST", url, headers=headers, json=body) as resp:
                    if resp.status_code != 200:
                        body_text = (await resp.aread()).decode(errors="replace")
                        if resp.status_code in RETRY_STATUSES and attempt <= max_retries:
                            delay = min(2 ** attempt, 30)
                            await asyncio.sleep(delay)
                            continue
                        raise UpstreamError(resp.status_code, body_text[:500])

                    async for line in resp.aiter_lines():
                        if not line.startswith("data:"):
                            continue
                        payload = line[5:].strip()
                        if not payload or payload == "[DONE]":
                            continue
                        ev = json.loads(payload)

                        if provider.kind == "openai":
                            chunk_str = normalizer(ev, state)
                        else:
                            chunk_str = normalizer(ev, state, request_id, model)

                        if chunk_str:
                            yield f"data: {chunk_str}\n\n"

                    break  # success

            except httpx.ConnectError:
                if attempt <= max_retries:
                    await asyncio.sleep(2 ** attempt)
                    continue
                raise UpstreamError(502, "Failed to connect to upstream provider")

    # Final usage chunk with Infergy metadata
    final_chunk = {
        "id": f"chatcmpl-{request_id}",
        "object": "chat.completion.chunk",
        "created": int(time.time()),
        "model": model,
        "choices": [{"index": 0, "delta": {}, "finish_reason": state.finish_reason or "stop"}],
        "usage": {
            "prompt_tokens": state.usage.prompt_tokens,
            "completion_tokens": state.usage.completion_tokens,
            "total_tokens": state.usage.prompt_tokens + state.usage.completion_tokens,
        },
        "x_infergy": {
            "request_id": request_id,
            "provider": provider_name,
            "ttft_ms": int(state.ttft_s * 1000) if state.ttft_s else None,
            "reasoning_tokens": state.usage.reasoning_tokens,
            "carbon_grams": None,  # Phase 2
            "routing_mode": "balanced",
        },
    }
    yield f"data: {json.dumps(final_chunk)}\n\n"
    yield "data: [DONE]\n\n"


async def non_streaming_completion(
    model: str,
    messages: list[dict],
    request_id: str,
    *,
    max_tokens: int | None = None,
    temperature: float | None = None,
) -> dict:
    """Collect the full streamed response into a single ChatCompletion object."""
    state_text = ""
    final_data = None

    async for line in stream_completion(model, messages, request_id,
                                         max_tokens=max_tokens, temperature=temperature):
        if not line.startswith("data: ") or line.strip() == "data: [DONE]":
            continue
        chunk = json.loads(line[6:])
        for ch in chunk.get("choices") or []:
            content = (ch.get("delta") or {}).get("content")
            if content:
                state_text += content
        if chunk.get("usage"):
            final_data = chunk

    usage = (final_data or {}).get("usage", {})
    x_infergy = (final_data or {}).get("x_infergy")
    finish = "stop"
    for ch in (final_data or {}).get("choices", []):
        if ch.get("finish_reason"):
            finish = ch["finish_reason"]

    return {
        "id": f"chatcmpl-{request_id}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": state_text},
            "finish_reason": finish,
        }],
        "usage": {
            "prompt_tokens": usage.get("prompt_tokens", 0),
            "completion_tokens": usage.get("completion_tokens", 0),
            "total_tokens": usage.get("total_tokens", 0),
        },
        "x_infergy": x_infergy,
    }
