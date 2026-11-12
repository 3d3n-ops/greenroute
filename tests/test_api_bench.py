"""Phase 2 harness, with fake transports: no network, no keys."""

import json
from contextlib import contextmanager

import pytest

from greenroute import api_bench as ab

GSM = [{"question": f"What is {i} + 1?", "answer": f"work\n#### {i + 1}"} for i in range(6)]
HE = {
    "task_id": "HumanEval/0",
    "prompt": 'from typing import List\n\n\ndef add(xs: List[int]) -> int:\n    """Sum of xs."""\n',
    "entry_point": "add",
    "test": "def check(candidate):\n    assert candidate([1, 2]) == 3\n",
}
KEYS = {"OPENAI_API_KEY": "sk-test-openai-123456", "ANTHROPIC_API_KEY": "sk-ant-test-123456",
        "GEMINI_API_KEY": "gm-test-123456", "MODAL_PROXY_TOKEN": "mp-test-123456",
        "MODAL_ENDPOINT_BASE_URL": "https://example.invalid/v1"}


@pytest.fixture
def env(monkeypatch):
    for k, v in KEYS.items():
        monkeypatch.setenv(k, v)


def sse(events):
    return [f"data: {json.dumps(e)}" for e in events] + ["data: [DONE]"]


class FakeTransport:
    """Answers each request with a script: a list of (status, headers, body_or_events) per call,
    or a function of the request body. Records the requests it saw."""

    def __init__(self, responder):
        self.responder = responder
        self.requests = []

    @contextmanager
    def stream(self, req):
        self.requests.append(req)
        status, headers, payload = self.responder(req)
        if status == "connect":
            raise ab.ConnectFailed("ConnectError")
        if status == 200:
            yield ab.Response(200, headers, None, iter(payload))
        else:
            yield ab.Response(status, headers, payload, None)


def question_number(req) -> int:
    body = req.body
    if "contents" in body:
        text = body["contents"][0]["parts"][0]["text"]
    else:
        text = body["messages"][0]["content"]
    return int(text.split("What is ")[1].split(" ")[0])


# ---- canned streams, one per provider


def openai_stream(answer, *, reasoning=None, usage=None, finish="stop", reasoning_field="reasoning_content"):
    ev = []
    if reasoning:
        ev.append({"choices": [{"delta": {reasoning_field: reasoning}, "finish_reason": None}]})
    ev.append({"choices": [{"delta": {"content": answer}, "finish_reason": None}]})
    ev.append({"choices": [{"delta": {}, "finish_reason": finish}]})
    ev.append({"choices": [], "usage": usage})
    return sse(ev)


def anthropic_stream(answer, *, out=50, thinking_tokens=None, stop="end_turn", cache_read=0):
    usage = {"output_tokens": out}
    if thinking_tokens is not None:
        usage["output_tokens_details"] = {"thinking_tokens": thinking_tokens}
    return sse([
        {"type": "message_start", "message": {"usage": {"input_tokens": 40, "cache_read_input_tokens": cache_read,
                                                        "cache_creation_input_tokens": 0, "output_tokens": 1}}},
        {"type": "content_block_start", "index": 0, "content_block": {"type": "thinking", "thinking": ""}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "thinking_delta", "thinking": ""}},
        {"type": "content_block_start", "index": 1, "content_block": {"type": "text", "text": ""}},
        {"type": "content_block_delta", "index": 1, "delta": {"type": "text_delta", "text": answer}},
        {"type": "message_delta", "delta": {"stop_reason": stop}, "usage": usage},
        {"type": "message_stop"},
    ])


def gemini_stream(answer, *, thoughts=None, finish="STOP"):
    meta = {"promptTokenCount": 30, "candidatesTokenCount": 12, "totalTokenCount": 42}
    if thoughts is not None:
        meta["thoughtsTokenCount"] = thoughts
    return sse([
        {"candidates": [{"content": {"parts": [{"text": "thinking...", "thought": True}]}}]},
        {"candidates": [{"content": {"parts": [{"text": answer}]}, "finishReason": finish}], "usageMetadata": meta},
    ])


# ---- usage parsing


def test_openai_usage_with_reasoning_and_cache():
    u = ab.openai_usage({"prompt_tokens": 100, "completion_tokens": 900,
                         "prompt_tokens_details": {"cached_tokens": 64},
                         "completion_tokens_details": {"reasoning_tokens": 700}})
    assert (u.input_tokens, u.cached_input_tokens, u.output_tokens, u.reasoning_tokens) == (100, 64, 900, 700)


def test_openai_compat_usage_without_details_is_unknown():
    u = ab.openai_usage({"prompt_tokens": 10, "completion_tokens": 20})
    assert u.reasoning_tokens is None and u.cached_input_tokens is None
    assert ab.openai_usage(None).output_tokens is None


def test_anthropic_usage_counts_cache_in_input_and_reads_thinking():
    u = ab.anthropic_usage({"input_tokens": 10, "cache_read_input_tokens": 100, "cache_creation_input_tokens": 5,
                            "output_tokens": 300, "output_tokens_details": {"thinking_tokens": 250}})
    assert (u.input_tokens, u.cached_input_tokens, u.cache_write_tokens) == (115, 100, 5)
    assert (u.output_tokens, u.reasoning_tokens) == (300, 250)
    assert ab.anthropic_usage({"input_tokens": 1, "output_tokens": 2}).reasoning_tokens is None


def test_gemini_usage_adds_thoughts_to_output():
    u = ab.gemini_usage({"promptTokenCount": 30, "candidatesTokenCount": 12, "thoughtsTokenCount": 88,
                         "cachedContentTokenCount": 8})
    assert (u.input_tokens, u.cached_input_tokens, u.output_tokens, u.reasoning_tokens) == (30, 8, 100, 88)
    assert ab.gemini_usage({"promptTokenCount": 3, "candidatesTokenCount": 4}).reasoning_tokens is None


def test_price_cost_uses_cached_rate():
    p = ab.Price(input=2.0, output=10.0, cached_input=0.2)
    u = ab.Usage(input_tokens=1_000_000, cached_input_tokens=500_000, output_tokens=100_000)
    assert p.cost(u) == pytest.approx(0.5 * 2.0 + 0.5 * 0.2 + 0.1 * 10.0)
    assert p.cost(ab.Usage()) is None


# ---- settings and request rendering


def test_settings_per_provider():
    s = ab.parse_setting("openai", "high")
    assert s.params == {"reasoning_effort": "high"} and s.thinking
    assert not ab.parse_setting("openai", "think=off").thinking
    assert ab.parse_setting("openai", "think=off").params["chat_template_kwargs"]["enable_thinking"] is False
    a = ab.parse_setting("anthropic", "off+low")
    assert a.params == {"thinking": {"type": "disabled"}, "output_config": {"effort": "low"}} and not a.thinking
    g = ab.parse_setting("gemini", "budget=0")
    assert g.params == {"thinkingConfig": {"thinkingBudget": 0}} and not g.thinking
    with pytest.raises(ValueError):
        ab.parse_setting("anthropic", "budget=100")


def test_requests_render_per_provider(env):
    msgs = [{"role": "user", "content": "hi"}]
    o = ab.build_request(ab.make_target("openai:gpt-x", "low"), msgs, 15000)
    assert o.url == "https://api.openai.com/v1/chat/completions"
    assert o.body["max_completion_tokens"] == 15000 and o.body["reasoning_effort"] == "low"
    assert "temperature" not in o.body and o.body["stream_options"] == {"include_usage": True}
    m = ab.build_request(ab.make_target("modal:zai/glm-x", "think=off"), msgs, 1024)
    assert m.url == "https://example.invalid/v1/chat/completions"
    assert m.headers["Authorization"] == "Bearer " + KEYS["MODAL_PROXY_TOKEN"]
    assert m.body["max_tokens"] == 1024 and m.body["temperature"] == 0.0
    a = ab.build_request(ab.make_target("anthropic:claude-sonnet-5-5", "high"), msgs, 15000)
    assert a.headers["anthropic-version"] == ab.ANTHROPIC_VERSION
    assert a.body["output_config"] == {"effort": "high"} and "temperature" not in a.body
    g = ab.build_request(ab.make_target("gemini:gemini-x", "budget=1024"), msgs, 15000)
    assert KEYS["GEMINI_API_KEY"] not in g.url and g.headers["x-goog-api-key"] == KEYS["GEMINI_API_KEY"]
    assert g.body["generationConfig"]["thinkingConfig"]["thinkingBudget"] == 1024


def test_redacted_request_hides_keys(env):
    r = ab.build_request(ab.make_target("anthropic:claude-sonnet-5-5", "low"), [{"role": "user", "content": "x"}], 10)
    assert KEYS["ANTHROPIC_API_KEY"] not in json.dumps(r.redacted())


def test_missing_key_names_the_variable(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(ab.MissingEnv, match="ANTHROPIC_API_KEY"):
        ab.build_request(ab.make_target("anthropic:claude-sonnet-5-5", "low"), [{"role": "user", "content": "x"}], 10)


def test_dry_run_reads_no_keys_and_estimates(monkeypatch):
    for k in KEYS:
        monkeypatch.delenv(k, raising=False)
    d = ab.dry_run(ab.make_target("anthropic:claude-sonnet-5-5", "low"), "gsm8k", GSM, assume_output_tokens=100)
    assert d["n"] == 6 and d["max_tokens"] == ab.THINK_MAX_TOKENS
    assert 0 < d["estimate_usd"] < d["upper_bound_usd"]
    assert d["first_request"]["headers"]["x-api-key"] == "<from environment>"
    nd = ab.dry_run(ab.make_target("openai:gpt-x", "low"), "gsm8k", GSM)
    assert nd["price"] is None and "upper_bound_usd" not in nd


# ---- full configurations against fake providers


def run(target, transport, problems=GSM, task="gsm8k", max_usd=100.0, **kw):
    return ab.run_config(target, task, problems, transport=transport, budget=ab.Budget(max_usd),
                         sleep=lambda s: None, **kw)


def test_openai_run_scores_and_records(env):
    def respond(req):
        k = question_number(req)
        ans = k + 1 if k % 2 == 0 else k + 7  # odd questions answered wrong
        return 200, {}, openai_stream(f"Answer: {ans}", usage={
            "prompt_tokens": 50, "completion_tokens": 400, "completion_tokens_details": {"reasoning_tokens": 300}})

    t = FakeTransport(respond)
    target = ab.make_target("openai:gpt-x", "high", {"openai:gpt-x": ab.Price(1.0, 10.0)})
    out = run(target, t)
    s, recs = out["summary"], out["records"]
    assert [r["correct"] for r in recs] == [True, False] * 3
    assert s["accuracy"] == 0.5 and s["tokens_per_solved_task"] == 400 * 6 / 3
    assert all(r["reasoning_tokens"] == 300 and r["finish_reason"] == "stop" for r in recs)
    assert s["cost_usd"] == pytest.approx(6 * (50 * 1.0 + 400 * 10.0) / 1e6)
    assert s["energy"] is None and out["config"]["temperature"] == "provider default"


def test_compat_inline_think_and_unknown_reasoning(env):
    def respond(req):
        k = question_number(req)
        text = f"<think>maybe {k}</think>Answer: {k + 1}" if k < 3 else "<think>still going"
        return 200, {}, openai_stream(text, usage={"prompt_tokens": 20, "completion_tokens": 100},
                                      finish="stop" if k < 3 else "length")

    target = ab.make_target("modal:kimi-x", "think=on", {"modal:kimi-x": ab.Price(0.5, 2.0)})
    recs = run(target, FakeTransport(respond))["records"]
    assert [r["correct"] for r in recs] == [True] * 3 + [False] * 3
    assert [r["no_answer"] for r in recs] == [False] * 3 + [True] * 3
    assert all(r["reasoning_tokens"] is None for r in recs)  # vLLM-style usage: not reported
    assert recs[-1]["finish_reason"] == "length"


def test_compat_reasoning_content_field(env):
    t = FakeTransport(lambda req: (200, {}, openai_stream(
        f"Answer: {question_number(req) + 1}", reasoning="hmm", usage={"prompt_tokens": 1, "completion_tokens": 5})))
    target = ab.make_target("modal:ds-x", "default", {"modal:ds-x": ab.Price(0.1, 0.2)})
    recs = run(target, t, problems=GSM[:2])["records"]
    assert all(r["correct"] and r["reasoning_chars"] == 3 for r in recs)
    assert recs[0]["ttft_s"] is not None and recs[0]["first_answer_s"] >= recs[0]["ttft_s"]


def test_anthropic_run(env):
    def respond(req):
        k = question_number(req)
        stop = "max_tokens" if k == 5 else "end_turn"
        return 200, {}, anthropic_stream(f"Answer: {k + 1}" if k < 5 else "", out=300, thinking_tokens=200,
                                         stop=stop, cache_read=8)

    target = ab.make_target("anthropic:claude-sonnet-5-5", "medium")
    out = run(target, FakeTransport(respond))
    recs = out["records"]
    assert [r["correct"] for r in recs] == [True] * 5 + [False]
    assert recs[5]["finish_reason"] == "length" and recs[5]["no_answer"]
    assert recs[0]["prompt_tokens"] == 48 and recs[0]["cached_prompt_tokens"] == 8
    assert recs[0]["output_tokens"] == 300 and recs[0]["reasoning_tokens"] == 200
    p = ab.PRICES["anthropic:claude-sonnet-5-5"]
    assert recs[0]["cost_usd"] == pytest.approx((40 * p.input + 8 * p.cached_input + 300 * p.output) / 1e6)


def test_gemini_run(env):
    def respond(req):
        k = question_number(req)
        return 200, {}, gemini_stream(f"Answer: {k + 1}", thoughts=88 if k else None)

    target = ab.make_target("gemini:gemini-x", "budget=2048", {"gemini:gemini-x": ab.Price(1.0, 8.0)})
    recs = run(target, FakeTransport(respond))["records"]
    assert all(r["correct"] for r in recs)
    assert recs[0]["reasoning_tokens"] is None and recs[0]["output_tokens"] == 12
    assert recs[1]["reasoning_tokens"] == 88 and recs[1]["output_tokens"] == 100
    assert recs[1]["reasoning_chars"] == len("thinking...")


def test_humaneval_scoring_through_api(env):
    reply = "```python\ndef add(xs):\n    return sum(xs)\n```"
    t = FakeTransport(lambda req: (200, {}, openai_stream(reply, usage={"prompt_tokens": 9, "completion_tokens": 9})))
    target = ab.make_target("openai:gpt-x", "none", {"openai:gpt-x": ab.Price(1.0, 1.0)})
    out = run(target, t, problems=[HE], task="humaneval")
    assert out["records"][0]["correct"] and out["records"][0]["id"] == "HumanEval/0"
    assert out["config"]["max_tokens"] == 2048  # effort 'none' runs on the fast budget


# ---- retry, errors, spend cap


def test_retries_429_then_succeeds_honouring_retry_after(env):
    calls = {"n": 0}
    slept = []

    def respond(req):
        calls["n"] += 1
        if calls["n"] <= 2:
            return 429, {"retry-after": "3"}, "rate limited"
        if calls["n"] == 3:
            return "connect", {}, None
        return 200, {}, openai_stream("Answer: 1", usage={"prompt_tokens": 1, "completion_tokens": 1})

    req = ab.build_request(ab.make_target("openai:gpt-x", "low"), [{"role": "user", "content": "x"}], 10)
    reply, attempts, _ = ab.call(FakeTransport(respond), req, "openai", sleep=slept.append)
    assert attempts == 4 and reply.text == "Answer: 1"
    assert slept[:2] == [3.0, 3.0] and len(slept) == 3


def test_gives_up_after_max_retries(env):
    req = ab.build_request(ab.make_target("openai:gpt-x", "low"), [{"role": "user", "content": "x"}], 10)
    with pytest.raises(ab.FatalAPIError, match="gave up after 3"):
        ab.call(FakeTransport(lambda r: (503, {}, "busy")), req, "openai", max_retries=2, sleep=lambda s: None)


def test_fatal_4xx_stops_config_and_redacts_key(env):
    key = KEYS["OPENAI_API_KEY"]
    t = FakeTransport(lambda r: (401, {}, f"invalid key {key}"))
    target = ab.make_target("openai:gpt-x", "low", {"openai:gpt-x": ab.Price(1.0, 1.0)})
    with pytest.raises(ab.FatalAPIError) as e:
        run(target, t)
    assert key not in str(e.value) and "<redacted>" in str(e.value)
    assert len(t.requests) <= 8  # stopped, not sent for every problem forever


def test_spend_cap_stops_before_exceeding(env):
    # Each request's worst case: ~ (est input) * 1 + 1024 * 1000 $/M  ~= $1.03. Cap $3 -> at most 2 in flight
    # at once, and actual cost (100 output tokens) is small, so later ones fit as earlier ones settle.
    def respond(req):
        return 200, {}, openai_stream(f"Answer: {question_number(req) + 1}",
                                      usage={"prompt_tokens": 50, "completion_tokens": 100})

    target = ab.make_target("openai:gpt-x", "none", {"openai:gpt-x": ab.Price(1.0, 1000.0)})
    budget = ab.Budget(3.0)
    out = ab.run_config(target, "gsm8k", GSM, transport=FakeTransport(respond), budget=budget,
                        concurrency=4, sleep=lambda s: None)
    assert budget.spent <= 3.0 and budget.reserved == pytest.approx(0.0)
    assert out["summary"]["n"] == 6 and not out["summary"]["stopped_by_spend_cap"]

    # Now a cap where the actual cost exhausts it: every reply hits max_tokens.
    def respond_full(req):
        return 200, {}, openai_stream("x", usage={"prompt_tokens": 50, "completion_tokens": 1024}, finish="length")

    budget = ab.Budget(3.0)
    out = ab.run_config(target, "gsm8k", GSM, transport=FakeTransport(respond_full), budget=budget,
                        concurrency=4, sleep=lambda s: None)
    assert out["summary"]["stopped_by_spend_cap"] and out["summary"]["n"] < 6
    assert budget.spent <= 3.0


def test_missing_usage_charges_upper_bound(env):
    t = FakeTransport(lambda r: (200, {}, openai_stream("Answer: 1", usage=None)))
    target = ab.make_target("openai:gpt-x", "none", {"openai:gpt-x": ab.Price(1.0, 1.0)})
    out = run(target, t, problems=GSM[:1])
    r = out["records"][0]
    assert r["cost_basis"] == "upper_bound" and r["output_tokens"] is None and r["correct"]
    assert out["summary"]["n_cost_upper_bound"] == 1


def test_broken_stream_is_recorded_not_retried(env):
    def broken():
        yield "data: " + json.dumps({"choices": [{"delta": {"content": "Answer: "}}]})
        raise ConnectionResetError("peer reset")

    t = FakeTransport(lambda r: (200, {}, broken()))
    target = ab.make_target("openai:gpt-x", "none", {"openai:gpt-x": ab.Price(1.0, 1.0)})
    out = run(target, t, problems=GSM[:1])
    assert len(t.requests) == 1 and "ConnectionResetError" in out["records"][0]["error"]
    assert out["records"][0]["cost_basis"] == "upper_bound"


def test_run_requires_a_price(env):
    with pytest.raises(ValueError, match="--price openai:gpt-x"):
        run(ab.make_target("openai:gpt-x", "low"), FakeTransport(lambda r: None))


# ---- the command line


def _phase2(monkeypatch):
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "experiments" / "phase2.py"
    spec = importlib.util.spec_from_file_location("phase2_cli", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.setattr(mod, "load_problems", lambda task, split, n, offset: GSM[: n or None])
    return mod


def test_cli_dry_run_needs_no_keys(monkeypatch, capsys):
    for k in KEYS:
        monkeypatch.delenv(k, raising=False)
    cli = _phase2(monkeypatch)
    assert cli.main(["--model", "anthropic:claude-sonnet-5-5", "--model", "modal:glm-x", "--settings", "low",
                     "--tasks", "gsm8k", "--n", "3", "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "anthropic-claude-sonnet-5-5_low_gsm8k-test" in out and "no price" in out
    assert "<from environment>" in out


def test_cli_live_run_fails_clearly_without_key(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    cli = _phase2(monkeypatch)
    with pytest.raises(SystemExit, match="ANTHROPIC_API_KEY"):
        cli.main(["--model", "anthropic:claude-sonnet-5-5", "--tasks", "gsm8k", "--n", "3", "--max-usd", "1"])
    with pytest.raises(SystemExit, match="--max-usd"):
        cli.main(["--model", "anthropic:claude-sonnet-5-5", "--tasks", "gsm8k", "--n", "3"])
    with pytest.raises(SystemExit, match="no price"):
        cli.main(["--model", "openai:gpt-x", "--tasks", "gsm8k", "--max-usd", "1"])
