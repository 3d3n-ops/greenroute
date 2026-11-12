"""Phase 2: the per-problem table for models reached only through an API.

The same prompts and scoring as Phase 1 (greenroute.tasks), sent to OpenAI,
Anthropic, Google Gemini or any OpenAI-compatible endpoint (including Modal's
shared endpoints). What can be measured from outside is measured per request:
correctness, input / cached / output / reasoning tokens as the API reports them,
first-token and end-to-end latency, finish reason, and cost from a price table.
Energy is NOT measured here; see METHODS.md, "Closed and API-only models".

Requests are streamed over plain HTTP so first-token time and the raw usage
object are seen exactly as the provider sent them. Everything that touches the
network goes through a Transport, so tests use fake ones and make no calls.

Keys come only from environment variables and are never printed or logged.
"""

from __future__ import annotations

import json
import math
import os
import random
import statistics
import threading
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from typing import Callable, Iterable, Iterator, Protocol

from greenroute.tasks import TASKS, split_thinking

# Phase 1's thinking-mode output budget (greenroute.table.THINK_MAX_TOKENS), kept equal so
# truncation means the same thing in both phases. Not imported, to keep this module free
# of the vLLM-side code.
THINK_MAX_TOKENS = 15000
ANTHROPIC_VERSION = "2026-10-21"
RETRY_STATUSES = {408, 409, 429, 500, 502, 503, 504, 529}


# ---------------------------------------------------------------- prices


@dataclass(frozen=True)
class Price:
    """US dollars per million tokens."""

    input: float
    output: float
    cached_input: float | None = None  # cache reads; defaults to input
    cache_write: float | None = None  # Anthropic cache writes; defaults to input
    source: str = ""

    def cost(self, u: "Usage") -> float | None:
        if u.input_tokens is None or u.output_tokens is None:
            return None
        cached = u.cached_input_tokens or 0
        written = u.cache_write_tokens or 0
        fresh = max(0, u.input_tokens - cached - written)
        usd = (fresh * self.input + cached * _or(self.cached_input, self.input)
               + written * _or(self.cache_write, self.input) + u.output_tokens * self.output)
        return usd / 1e6

    def upper_bound(self, input_tokens: int, max_output_tokens: int) -> float:
        return (input_tokens * self.input + max_output_tokens * self.output) / 1e6


def _or(x, default):
    return default if x is None else x


# Only prices we can cite. Everything else must be given with --price, so the spend cap
# never runs on a guessed price. Check these against the provider's page before a run.
PRICES: dict[str, Price] = {
    "anthropic:claude-opus-5-5": Price(4.00, 20.00, 0.20, 5.00, "Anthropic list price, cached 2026-11-03"),
    "anthropic:claude-sonnet-5-5": Price(2.00, 10.00, 0.10, 2.50, "Anthropic list price, cached 2026-11-03"),
    "anthropic:claude-haiku-5-5": Price(0.10, 0.50, None, None, "Anthropic list price (prompts <=100K), cached 2026-11-03"),
}


def parse_price(text: str) -> Price:
    """'in,out[,cached]' in $/M tokens."""
    parts = [float(x) for x in text.split(",")]
    if len(parts) not in (2, 3):
        raise ValueError(f"price must be 'input,output[,cached_input]' in $/M tokens, got {text!r}")
    return Price(parts[0], parts[1], parts[2] if len(parts) == 3 else None, None, "--price")


# ---------------------------------------------------------------- providers and settings


@dataclass(frozen=True)
class Provider:
    name: str
    kind: str  # openai | anthropic | gemini (the wire format)
    key_env: str
    base_url: str | None = None  # fixed URL, or None when it comes from base_url_env
    base_url_env: str | None = None
    send_temperature: bool = False  # Phase 1 is greedy; only open-model servers reliably accept 0


PROVIDERS: dict[str, Provider] = {
    "openai": Provider("openai", "openai", "OPENAI_API_KEY", base_url="https://api.openai.com/v1"),
    "anthropic": Provider("anthropic", "anthropic", "ANTHROPIC_API_KEY", base_url="https://api.anthropic.com/v1"),
    "gemini": Provider("gemini", "gemini", "GEMINI_API_KEY",
                       base_url="https://generativelanguage.googleapis.com/v1beta"),
    # Modal's shared endpoints for open-weight frontier models: OpenAI-compatible, proxy token as bearer.
    "modal": Provider("modal", "openai", "MODAL_PROXY_TOKEN", base_url_env="MODAL_ENDPOINT_BASE_URL",
                      send_temperature=True),
    # Any other OpenAI-compatible server.
    "compat": Provider("compat", "openai", "OPENAI_COMPAT_API_KEY", base_url_env="OPENAI_COMPAT_BASE_URL",
                       send_temperature=True),
}


class MissingEnv(RuntimeError):
    pass


def require_env(name: str) -> str:
    v = os.environ.get(name)
    if not v:
        raise MissingEnv(f"environment variable {name} is not set (it is read only from the environment)")
    return v


@dataclass(frozen=True)
class Setting:
    """A reasoning setting: its name, the request fields it adds, and whether it thinks."""

    name: str
    params: dict = field(default_factory=dict, hash=False, compare=False)
    thinking: bool = True


def _merge(a: dict, b: dict) -> dict:
    out = dict(a)
    for k, v in b.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def parse_setting(kind: str, text: str) -> Setting:
    """Reasoning settings, as each API allows them. Parts join with '+', e.g. 'off+low'.

    openai-style:  default | none | minimal | low | medium | high | xhigh   (reasoning_effort)
                   think=on|off  (chat_template_kwargs for open-model servers)
    anthropic:     default | low | medium | high | xhigh | max   (output_config.effort, adaptive thinking)
                   off  (thinking disabled)   between_tools  (Sonnet 5.5's thinking-off mode)
    gemini:        default | budget=N  (thinkingBudget; 0 is off) | level=low|high  (thinkingLevel)
    Whether a model accepts a setting is the API's call; a 400 stops that configuration.
    """
    params: dict = {}
    thinking = True
    for part in text.split("+"):
        part = part.strip()
        if part in ("", "default"):
            continue
        if kind == "openai":
            if part.startswith("think="):
                on = part.split("=", 1)[1] == "on"
                params = _merge(params, {"chat_template_kwargs": {"enable_thinking": on, "thinking": on}})
                thinking = thinking and on
            elif part in ("none", "minimal", "low", "medium", "high", "xhigh"):
                params["reasoning_effort"] = part
                thinking = thinking and part not in ("none", "minimal")
            else:
                raise ValueError(f"unknown openai-style setting {part!r}")
        elif kind == "anthropic":
            if part in ("low", "medium", "high", "xhigh", "max"):
                params = _merge(params, {"output_config": {"effort": part}})
            elif part == "off":
                params["thinking"] = {"type": "disabled"}
                thinking = False
            elif part == "between_tools":
                params["thinking"] = {"type": "between_tools"}
                thinking = False
            else:
                raise ValueError(f"unknown anthropic setting {part!r}")
        elif kind == "gemini":
            if part.startswith("budget="):
                n = int(part.split("=", 1)[1])
                params = _merge(params, {"thinkingConfig": {"thinkingBudget": n}})
                thinking = thinking and n != 0
            elif part.startswith("level="):
                params = _merge(params, {"thinkingConfig": {"thinkingLevel": part.split("=", 1)[1]}})
            else:
                raise ValueError(f"unknown gemini setting {part!r}")
        else:
            raise ValueError(f"unknown provider kind {kind!r}")
    return Setting(text or "default", params, thinking)


@dataclass(frozen=True)
class Target:
    """One model at one reasoning setting."""

    provider: Provider
    model: str
    setting: Setting
    price: Price | None

    @property
    def key(self) -> str:
        return f"{self.provider.name}:{self.model}"

    def label(self, task: str, split: str) -> str:
        short = self.model.split("/")[-1]
        setting = self.setting.name.replace("=", "").replace("+", "-")
        return f"{self.provider.name}-{short}_{setting}_{task}-{split}"


def make_target(spec: str, setting: str, prices: dict[str, Price] | None = None) -> Target:
    """spec is 'provider:model', e.g. 'anthropic:claude-sonnet-5-5' or 'modal:<model id>'."""
    if ":" not in spec:
        raise ValueError(f"model must be 'provider:model', got {spec!r} (providers: {', '.join(PROVIDERS)})")
    pname, model = spec.split(":", 1)
    if pname not in PROVIDERS:
        raise ValueError(f"unknown provider {pname!r} (known: {', '.join(PROVIDERS)})")
    provider = PROVIDERS[pname]
    price = (prices or {}).get(spec) or PRICES.get(spec)
    return Target(provider, model, parse_setting(provider.kind, setting), price)


# ---------------------------------------------------------------- requests


@dataclass
class Request:
    url: str
    headers: dict  # header -> value; secret values only ever come from require_env
    body: dict
    secret_headers: tuple[str, ...] = ()
    secrets: tuple[str, ...] = field(default=(), repr=False)  # key values, for redacting error text

    def redacted(self) -> dict:
        h = {k: ("<from environment>" if k in self.secret_headers else v) for k, v in self.headers.items()}
        return {"url": self.url, "headers": h, "body": self.body}


def max_tokens_for(task_name: str, setting: Setting, override: int | None = None) -> int:
    if override:
        return override
    return THINK_MAX_TOKENS if setting.thinking else TASKS[task_name].max_tokens


def build_request(target: Target, messages: list[dict], max_tokens: int, dry_run: bool = False,
                  temperature: float | None = None) -> Request:
    """The HTTP request for one problem. With dry_run, no environment variable is read."""
    p = target.provider
    key = "<key>" if dry_run else require_env(p.key_env)
    if p.base_url:
        base = p.base_url
    elif dry_run:
        base = os.environ.get(p.base_url_env or "", "") or f"${p.base_url_env}"
    else:
        base = require_env(p.base_url_env)
    base = base.rstrip("/")
    if temperature is None and p.send_temperature:
        temperature = 0.0

    if p.kind == "openai":
        body = {
            "model": target.model,
            "messages": messages,
            "stream": True,
            "stream_options": {"include_usage": True},
            # OpenAI's own API wants max_completion_tokens (it bounds reasoning too); open-model servers take max_tokens.
            ("max_completion_tokens" if p.name == "openai" else "max_tokens"): max_tokens,
        }
        if temperature is not None:
            body["temperature"] = temperature
        body = _merge(body, target.setting.params)
        return Request(f"{base}/chat/completions",
                       {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}, body,
                       ("Authorization",), (key,))
    if p.kind == "anthropic":
        system = [m["content"] for m in messages if m["role"] == "system"]
        body = {
            "model": target.model,
            "max_tokens": max_tokens,
            "messages": [m for m in messages if m["role"] != "system"],
            "stream": True,
        }
        if system:
            body["system"] = "\n\n".join(system)
        # No temperature: API version 2026-10-21 rejects sampling parameters.
        body = _merge(body, target.setting.params)
        return Request(f"{base}/messages",
                       {"x-api-key": key, "anthropic-version": ANTHROPIC_VERSION,
                        "content-type": "application/json"}, body, ("x-api-key",), (key,))
    if p.kind == "gemini":
        gen = {"maxOutputTokens": max_tokens}
        if temperature is not None:
            gen["temperature"] = temperature
        gen = _merge(gen, target.setting.params)
        body = {
            "contents": [{"role": "model" if m["role"] == "assistant" else "user", "parts": [{"text": m["content"]}]}
                         for m in messages if m["role"] != "system"],
            "generationConfig": gen,
        }
        system = [m["content"] for m in messages if m["role"] == "system"]
        if system:
            body["systemInstruction"] = {"parts": [{"text": "\n\n".join(system)}]}
        # Key in a header, never in the URL, so it cannot end up in a log line.
        return Request(f"{base}/models/{target.model}:streamGenerateContent?alt=sse",
                       {"x-goog-api-key": key, "Content-Type": "application/json"}, body, ("x-goog-api-key",),
                       (key,))
    raise ValueError(p.kind)


def estimate_input_tokens(messages: list[dict]) -> int:
    """A deliberately high guess (about 3 characters a token, plus chat overhead) for the spend cap."""
    chars = sum(len(m["content"]) for m in messages)
    return math.ceil(chars / 3) + 64


# ---------------------------------------------------------------- responses


@dataclass
class Usage:
    """Token counts as reported; None means the API did not report it."""

    input_tokens: int | None = None  # whole prompt, cached part included
    cached_input_tokens: int | None = None
    cache_write_tokens: int | None = None
    output_tokens: int | None = None  # everything generated, reasoning included
    reasoning_tokens: int | None = None


def _int(x) -> int | None:
    return int(x) if isinstance(x, (int, float)) and not isinstance(x, bool) else None


def openai_usage(u: dict | None) -> Usage:
    if not u:
        return Usage()
    return Usage(
        input_tokens=_int(u.get("prompt_tokens")),
        cached_input_tokens=_int((u.get("prompt_tokens_details") or {}).get("cached_tokens")),
        output_tokens=_int(u.get("completion_tokens")),
        reasoning_tokens=_int((u.get("completion_tokens_details") or {}).get("reasoning_tokens")),
    )


def anthropic_usage(u: dict | None) -> Usage:
    if not u:
        return Usage()
    fresh = _int(u.get("input_tokens"))
    read = _int(u.get("cache_read_input_tokens"))
    written = _int(u.get("cache_creation_input_tokens"))
    return Usage(
        input_tokens=None if fresh is None else fresh + (read or 0) + (written or 0),
        cached_input_tokens=read,
        cache_write_tokens=written,
        output_tokens=_int(u.get("output_tokens")),  # thinking included
        reasoning_tokens=_int((u.get("output_tokens_details") or {}).get("thinking_tokens")),
    )


def gemini_usage(u: dict | None) -> Usage:
    if not u:
        return Usage()
    cand = _int(u.get("candidatesTokenCount"))
    thoughts = _int(u.get("thoughtsTokenCount"))
    out = None if cand is None and thoughts is None else (cand or 0) + (thoughts or 0)
    return Usage(
        input_tokens=_int(u.get("promptTokenCount")),
        cached_input_tokens=_int(u.get("cachedContentTokenCount")),
        output_tokens=out,  # thoughts are billed as output, and Phase 1 counts reasoning as output
        reasoning_tokens=thoughts,
    )


FINISH = {  # provider's stop reason -> Phase 1's vocabulary (vLLM: "stop" | "length")
    "stop": "stop", "length": "length", "end_turn": "stop", "stop_sequence": "stop", "max_tokens": "length",
    "STOP": "stop", "MAX_TOKENS": "length",
}


@dataclass
class Reply:
    text: str = ""  # visible answer stream
    reasoning_text: str = ""  # reasoning the API returned as text, if any (often none)
    usage: Usage = field(default_factory=Usage)
    usage_raw: dict | None = None
    finish_raw: str | None = None
    ttft_s: float | None = None  # first generated token of any kind, reasoning included
    first_answer_s: float | None = None
    stream_error: str | None = None

    @property
    def finish_reason(self) -> str | None:
        return FINISH.get(self.finish_raw, self.finish_raw)


class StreamParser:
    """Folds a provider's stream events into a Reply, timestamping the first tokens."""

    def __init__(self, kind: str, clock: Callable[[], float], t0: float):
        self.kind, self.clock, self.t0 = kind, clock, t0
        self.r = Reply()
        self._anthropic_usage: dict = {}

    def _mark(self, answer: bool):
        t = self.clock() - self.t0
        if self.r.ttft_s is None:
            self.r.ttft_s = t
        if answer and self.r.first_answer_s is None:
            self.r.first_answer_s = t

    def feed(self, ev: dict):
        getattr(self, f"_{self.kind}")(ev)

    def _openai(self, ev: dict):
        if ev.get("error"):
            self.r.stream_error = str(ev["error"])[:300]
        for ch in ev.get("choices") or []:
            d = ch.get("delta") or {}
            rc = d.get("reasoning_content") or d.get("reasoning")
            if rc:
                self._mark(False)
                self.r.reasoning_text += rc
            if d.get("content"):
                self._mark(True)
                self.r.text += d["content"]
            if ch.get("finish_reason"):
                self.r.finish_raw = ch["finish_reason"]
        if ev.get("usage"):
            self.r.usage_raw = ev["usage"]
            self.r.usage = openai_usage(ev["usage"])

    def _anthropic(self, ev: dict):
        t = ev.get("type")
        if t == "message_start":
            self._anthropic_usage = dict((ev.get("message") or {}).get("usage") or {})
        elif t == "content_block_delta":
            d = ev.get("delta") or {}
            if d.get("type") == "text_delta":
                self._mark(True)
                self.r.text += d.get("text", "")
            elif d.get("type") == "thinking_delta":
                self._mark(False)
                self.r.reasoning_text += d.get("thinking", "")
        elif t == "content_block_start" and (ev.get("content_block") or {}).get("type") in (
                "thinking", "redacted_thinking"):
            self._mark(False)  # thinking display may be omitted: the block still marks the first token
        elif t == "message_delta":
            if (ev.get("delta") or {}).get("stop_reason"):
                self.r.finish_raw = ev["delta"]["stop_reason"]
            self._anthropic_usage.update(ev.get("usage") or {})  # cumulative counts
        elif t == "error":
            self.r.stream_error = str(ev.get("error"))[:300]
        if self._anthropic_usage:
            self.r.usage_raw = self._anthropic_usage
            self.r.usage = anthropic_usage(self._anthropic_usage)

    def _gemini(self, ev: dict):
        if ev.get("error"):
            self.r.stream_error = str(ev["error"])[:300]
        for c in ev.get("candidates") or []:
            for part in (c.get("content") or {}).get("parts") or []:
                if part.get("thought"):
                    self._mark(False)
                    self.r.reasoning_text += part.get("text", "")
                elif part.get("text"):
                    self._mark(True)
                    self.r.text += part["text"]
            if c.get("finishReason"):
                self.r.finish_raw = c["finishReason"]
        if ev.get("usageMetadata"):  # cumulative; the last chunk's is final
            self.r.usage_raw = ev["usageMetadata"]
            self.r.usage = gemini_usage(ev["usageMetadata"])


def sse_events(lines: Iterable[str]) -> Iterator[dict]:
    """JSON payloads of a server-sent-event stream's data lines."""
    for line in lines:
        if not line.startswith("data:"):
            continue
        payload = line[5:].strip()
        if not payload or payload == "[DONE]":
            continue
        yield json.loads(payload)


# ---------------------------------------------------------------- transport


@dataclass
class Response:
    status: int
    headers: dict
    body_text: str | None  # error responses
    lines: Iterable[str] | None  # 200 responses


class Transport(Protocol):
    def stream(self, req: Request): ...  # context manager yielding a Response


class ConnectFailed(Exception):
    """Nothing reached the server, so a retry cannot be billed twice."""


class HttpxTransport:
    def __init__(self, timeout_s: float = 900.0):
        import httpx

        self._httpx = httpx
        self.client = httpx.Client(timeout=httpx.Timeout(timeout_s, connect=15.0))

    @contextmanager
    def stream(self, req: Request):
        httpx = self._httpx
        try:
            with self.client.stream("POST", req.url, headers=req.headers, json=req.body) as r:
                if r.status_code != 200:
                    r.read()
                    yield Response(r.status_code, dict(r.headers), r.text, None)
                else:
                    yield Response(200, dict(r.headers), None, r.iter_lines())
        except (httpx.ConnectError, httpx.ConnectTimeout) as e:
            raise ConnectFailed(type(e).__name__) from None


# ---------------------------------------------------------------- spend cap


class SpendCapReached(Exception):
    pass


class Budget:
    """A hard cap. Each request reserves its worst-case cost before it is sent; the
    reservation is replaced by the actual cost when it finishes. A request whose
    worst case would cross the cap is not sent."""

    def __init__(self, max_usd: float):
        self.max_usd = max_usd
        self.spent = 0.0
        self.reserved = 0.0
        self._lock = threading.Lock()

    def try_reserve(self, usd: float) -> bool:
        with self._lock:
            if self.spent + self.reserved + usd > self.max_usd:
                return False
            self.reserved += usd
            return True

    def settle(self, reserved: float, actual: float):
        with self._lock:
            self.reserved -= reserved
            self.spent += actual


# ---------------------------------------------------------------- one request


class FatalAPIError(Exception):
    """A response that would repeat for every problem (bad key, unknown model, rejected parameter)."""


def redact(text: str, secrets: Iterable[str]) -> str:
    for s in secrets:
        if s and len(s) >= 6:
            text = text.replace(s, "<redacted>")
    return text


def _retry_after(headers: dict) -> float | None:
    for k, v in headers.items():
        if k.lower() == "retry-after":
            try:
                return float(v)
            except ValueError:
                return None
    return None


def call(transport: Transport, req: Request, kind: str, *, max_retries: int = 6, base_delay: float = 1.0,
         max_delay: float = 60.0, sleep: Callable[[float], None] = time.sleep,
         clock: Callable[[], float] = time.perf_counter) -> tuple[Reply, int, float]:
    """Send one request, retrying 429s, 5xx and failed connections with backoff.

    Returns (reply, attempts, seconds of the successful attempt). A stream that breaks
    after it started is not retried: the provider may already have billed it.
    """
    secrets = [*req.secrets, *(req.headers[h] for h in req.secret_headers)]
    attempt = 0
    while True:
        attempt += 1
        t0 = clock()
        try:
            with transport.stream(req) as resp:
                if resp.status == 200:
                    parser = StreamParser(kind, clock, t0)
                    try:
                        for ev in sse_events(resp.lines):
                            parser.feed(ev)
                    except Exception as e:  # broken stream: keep what arrived
                        parser.r.stream_error = redact(f"{type(e).__name__}: {e}", secrets)[:300]
                    return parser.r, attempt, clock() - t0
                status, headers, text = resp.status, resp.headers, resp.body_text or ""
        except ConnectFailed as e:
            status, headers, text = None, {}, str(e)
        if status is not None and status not in RETRY_STATUSES:
            raise FatalAPIError(f"HTTP {status}: {redact(text, secrets)[:500]}")
        if attempt > max_retries:
            raise FatalAPIError(f"gave up after {attempt} attempts; last: "
                                f"{status or 'connection failed'} {redact(text, secrets)[:300]}")
        delay = _retry_after(headers)
        if delay is None:
            delay = min(max_delay, base_delay * 2 ** (attempt - 1)) * (0.5 + random.random())
        sleep(min(delay, max_delay))


# ---------------------------------------------------------------- a configuration


def _p50(xs):
    xs = [x for x in xs if x is not None]
    return statistics.median(xs) if xs else None


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return statistics.fmean(xs) if xs else None


def run_config(target: Target, task_name: str, problems: list[dict], *, split: str = "test", offset: int = 0,
               transport: Transport, budget: Budget, concurrency: int = 8, max_tokens: int | None = None,
               temperature: float | None = None, max_retries: int = 6,
               sleep: Callable[[float], None] = time.sleep, clock: Callable[[], float] = time.perf_counter,
               log: Callable[[str], None] = lambda s: None) -> dict:
    """Run one (model, setting, task) over problems. Stops early, cleanly, at the spend cap."""
    if target.price is None:
        raise ValueError(f"no price for {target.key}; pass --price {target.key}=input,output[,cached] ($/M tokens)")
    task = TASKS[task_name]
    mt = max_tokens_for(task_name, target.setting, max_tokens)
    msgs = [task.build_messages(p) for p in problems]
    reqs = [build_request(target, m, mt, temperature=temperature) for m in msgs]
    worst = [target.price.upper_bound(estimate_input_tokens(m), mt) for m in msgs]

    replies: dict[int, dict] = {}
    fatal: list[str] = []
    stopped_by_cap = False

    def one(i: int) -> dict:
        try:
            reply, attempts, seconds = call(transport, reqs[i], target.provider.kind, max_retries=max_retries,
                                            sleep=sleep, clock=clock)
        except FatalAPIError:
            budget.settle(worst[i], 0.0)  # an error response is not billed
            raise
        except BaseException:
            budget.settle(worst[i], worst[i])  # unknown: charge the worst case
            raise
        cost = target.price.cost(reply.usage)
        basis = "usage"
        if cost is None:  # usage missing: charge the worst case so the cap stays hard
            cost, basis = worst[i], "upper_bound"
        budget.settle(worst[i], cost)
        return {"reply": reply, "attempts": attempts, "latency_s": seconds, "cost_usd": cost, "cost_basis": basis}

    with ThreadPoolExecutor(concurrency) as ex:
        pending: dict = {}

        def drain(block: bool):
            if not pending:
                return
            done, _ = wait(list(pending), return_when=FIRST_COMPLETED, timeout=None if block else 0)
            for f in done:
                i = pending.pop(f)
                try:
                    replies[i] = f.result()
                except FatalAPIError as e:
                    fatal.append(str(e))
                except Exception as e:  # noqa: BLE001 - recorded, run continues
                    replies[i] = {"error": f"{type(e).__name__}: {e}"[:300]}

        for i in range(len(problems)):
            if fatal:
                break
            while len(pending) >= concurrency:
                drain(True)
            while not budget.try_reserve(worst[i]):
                if not pending:
                    stopped_by_cap = True
                    break
                drain(True)
            if stopped_by_cap or fatal:
                break
            pending[ex.submit(one, i)] = i
        while pending:
            drain(True)

    if fatal and not replies:
        raise FatalAPIError(fatal[0])

    done_idx = sorted(replies)
    answers = []
    for i in done_idx:
        rep = replies[i].get("reply")
        # Open models may put <think> inline in the answer stream; unclosed reasoning is no answer.
        answers.append((split_thinking(rep.text)[1] or None) if rep else None)
    scores = task.score_batch(answers, [problems[i] for i in done_idx])

    records = []
    for i, ans, sc in zip(done_idx, answers, scores):
        r = replies[i]
        rep: Reply | None = r.get("reply")
        u = rep.usage if rep else Usage()
        records.append({
            "index": offset + i,
            "id": problems[i].get("task_id", offset + i),
            **sc,
            "prompt_tokens": u.input_tokens,
            "cached_prompt_tokens": u.cached_input_tokens,
            "cache_write_tokens": u.cache_write_tokens,
            "output_tokens": u.output_tokens,
            "reasoning_tokens": u.reasoning_tokens,  # None: not reported by the API
            "reasoning_chars": len(rep.reasoning_text) if rep else None,
            "finish_reason": rep.finish_reason if rep else None,
            "finish_reason_raw": rep.finish_raw if rep else None,
            "no_answer": ans is None,
            "ttft_s": rep.ttft_s if rep else None,
            "first_answer_s": rep.first_answer_s if rep else None,
            "latency_s": r.get("latency_s"),
            "attempts": r.get("attempts"),
            "cost_usd": r.get("cost_usd"),
            "cost_basis": r.get("cost_basis"),
            "error": r.get("error") or (rep.stream_error if rep else None),
            "usage_raw": rep.usage_raw if rep else None,
        })

    n_correct = sum(bool(r["correct"]) for r in records)
    out_tokens = [r["output_tokens"] for r in records]
    known_out = [x for x in out_tokens if x is not None]
    total_out = sum(known_out) if known_out else None
    cost = sum(r["cost_usd"] or 0.0 for r in records)
    summary = {
        "n": len(records),
        "n_planned": len(problems),
        "n_correct": n_correct,
        "accuracy": n_correct / len(records) if records else None,
        "n_truncated": sum(r["finish_reason"] == "length" for r in records),
        "n_no_answer": sum(r["no_answer"] for r in records),
        "n_errors": sum(bool(r["error"]) for r in records),
        "n_output_tokens_unknown": sum(x is None for x in out_tokens),
        "n_reasoning_tokens_reported": sum(r["reasoning_tokens"] is not None for r in records),
        "output_tokens": total_out,
        "mean_output_tokens": _mean(out_tokens),
        "mean_reasoning_tokens": _mean(r["reasoning_tokens"] for r in records),  # over reported ones only
        "tokens_per_solved_task": total_out / n_correct if n_correct and total_out is not None else None,
        "prompt_tokens": sum(r["prompt_tokens"] or 0 for r in records),
        "cached_prompt_tokens": sum(r["cached_prompt_tokens"] or 0 for r in records),
        "cost_usd": cost,
        "cost_per_solved_task_usd": cost / n_correct if n_correct else None,
        "n_cost_upper_bound": sum(r["cost_basis"] == "upper_bound" for r in records),
        "p50_ttft_s": _p50(r["ttft_s"] for r in records),
        "p50_latency_s": _p50(r["latency_s"] for r in records),
        "mean_latency_s": _mean(r["latency_s"] for r in records),
        "stopped_by_spend_cap": stopped_by_cap,
        "fatal_error": fatal[0] if fatal else None,
        "energy": None,  # not measured for API models; estimates live elsewhere (METHODS.md)
    }
    return {
        "config": {
            "provider": target.provider.name,
            "model": target.model,
            "setting": target.setting.name,
            "setting_params": target.setting.params,
            "thinking": target.setting.thinking,
            "task": f"{task_name}/{split}",
            "offset": offset,
            "n": len(records),
            "max_tokens": mt,
            "temperature": temperature if temperature is not None else (0.0 if target.provider.send_temperature
                                                                        else "provider default"),
            "concurrency": concurrency,
            "price_usd_per_mtok": asdict(target.price),
            "energy_source": "none (API model; energy is not measured)",
        },
        "summary": summary,
        "records": records,
    }


def dry_run(target: Target, task_name: str, problems: list[dict], *, max_tokens: int | None = None,
            assume_output_tokens: int | None = None, temperature: float | None = None) -> dict:
    """Render the requests and estimate cost without reading keys or calling anything."""
    task = TASKS[task_name]
    mt = max_tokens_for(task_name, target.setting, max_tokens)
    msgs = [task.build_messages(p) for p in problems]
    est_in = [estimate_input_tokens(m) for m in msgs]
    assume = assume_output_tokens or (3000 if target.setting.thinking else 400)
    out = {
        "label_model": target.key,
        "setting": target.setting.name,
        "n": len(problems),
        "max_tokens": mt,
        "est_input_tokens": sum(est_in),
        "first_request": build_request(target, msgs[0], mt, dry_run=True, temperature=temperature).redacted()
        if msgs else None,
        "price": asdict(target.price) if target.price else None,
        "assumed_mean_output_tokens": assume,
    }
    if target.price:
        out["upper_bound_usd"] = sum(target.price.upper_bound(i, mt) for i in est_in)
        out["estimate_usd"] = sum(target.price.upper_bound(i, min(assume, mt)) for i in est_in)
    return out
