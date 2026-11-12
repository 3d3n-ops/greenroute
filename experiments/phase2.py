"""Phase 2: accuracy and tokens per solved task for closed and API-only models.

Runs locally (no GPU); requests go to the providers' APIs. Energy is not measured.

    # Render requests and estimate cost; reads no keys, calls nothing:
    python experiments/phase2.py --model anthropic:claude-sonnet-5-5 --settings low,high --n 50 --dry-run

    # A live run (spends money, capped at --max-usd):
    python experiments/phase2.py --model openai:<model> --price openai:<model>=1.25,10,0.125 \\
        --settings low,high --tasks gsm8k --n 50 --max-usd 5

Models are 'provider:model'. Providers and the environment variables they read:
    openai     OPENAI_API_KEY
    anthropic  ANTHROPIC_API_KEY
    gemini     GEMINI_API_KEY
    modal      MODAL_PROXY_TOKEN + MODAL_ENDPOINT_BASE_URL   (Modal shared endpoints, OpenAI-compatible)
    compat     OPENAI_COMPAT_API_KEY + OPENAI_COMPAT_BASE_URL (any other OpenAI-compatible server)

Settings (comma-separated, each one a configuration; parts join with '+'):
    openai/modal/compat: default | none | minimal | low | medium | high | xhigh | think=on | think=off
    anthropic:           default | low | medium | high | xhigh | max | off | between_tools
    gemini:              default | budget=N | level=low | level=high

HumanEval answers are scored by running the model's code on this machine in a
subprocess; pass --allow-local-code-exec to accept that, or run inside a container.

Results: results/phase2/<run id>/<label>.json plus summary.csv.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from greenroute import api_bench  # noqa: E402
from greenroute.provenance import git_sha  # noqa: E402
from greenroute.tasks import TASKS, load_problems  # noqa: E402

CSV_FIELDS = [
    "label", "provider", "model", "setting", "thinking", "task", "n", "n_planned", "accuracy",
    "n_truncated", "n_no_answer", "n_errors", "mean_output_tokens", "mean_reasoning_tokens",
    "n_reasoning_tokens_reported", "tokens_per_solved_task", "prompt_tokens", "cached_prompt_tokens",
    "cost_usd", "cost_per_solved_task_usd", "n_cost_upper_bound", "p50_ttft_s", "p50_latency_s",
    "stopped_by_spend_cap", "fatal_error",
]


def row(result: dict) -> dict:
    cfg, s = result["config"], result["summary"]
    return {
        "label": cfg["label"], "provider": cfg["provider"], "model": cfg["model"], "setting": cfg["setting"],
        "thinking": cfg["thinking"], "task": cfg["task"],
        **{k: s.get(k) for k in CSV_FIELDS if k in s},
    }


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", action="append", required=True, help="provider:model (repeatable)")
    ap.add_argument("--settings", default="default", help="comma-separated reasoning settings")
    ap.add_argument("--tasks", default="gsm8k,humaneval")
    ap.add_argument("--split", default="test")
    ap.add_argument("--n", type=int, default=0, help="problems per task (0: all)")
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--max-usd", type=float, default=None, help="hard spend cap for the whole run (required live)")
    ap.add_argument("--price", action="append", default=[],
                    help="provider:model=input,output[,cached] in $/M tokens (repeatable)")
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--max-tokens", type=int, default=None, help="override the output budget")
    ap.add_argument("--temperature", type=float, default=None,
                    help="default: 0 for open-model endpoints, provider default otherwise")
    ap.add_argument("--max-retries", type=int, default=6)
    ap.add_argument("--dry-run", action="store_true", help="render requests and estimate cost; no calls, no keys")
    ap.add_argument("--assume-output-tokens", type=int, default=None,
                    help="dry run: mean output tokens for the cost estimate (default 400 fast, 3000 thinking)")
    ap.add_argument("--allow-local-code-exec", action="store_true",
                    help="allow HumanEval scoring to run model-written code on this machine")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    prices = {}
    for p in args.price:
        spec, _, val = p.rpartition("=")
        prices[spec] = api_bench.parse_price(val)
    settings = [s.strip() for s in args.settings.split(",") if s.strip()]
    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    for t in tasks:
        if t not in TASKS:
            sys.exit(f"unknown task {t!r} (known: {', '.join(TASKS)})")
    targets = [api_bench.make_target(m, s, prices) for m in args.model for s in settings]
    n = args.n or None

    if not args.dry_run:
        if args.max_usd is None:
            sys.exit("--max-usd is required for a live run (or use --dry-run)")
        if "humaneval" in tasks and not args.allow_local_code_exec:
            sys.exit("HumanEval scoring runs model-written code on this machine; pass --allow-local-code-exec "
                     "to accept that, or drop humaneval from --tasks")
        missing = [t.key for t in targets if t.price is None]
        if missing:
            sys.exit("no price for " + ", ".join(sorted(set(missing))) +
                     "; pass --price provider:model=input,output[,cached] ($/M tokens) from the provider's page")
        try:  # fail before any request if a key or base URL is missing; values are never printed
            for t in targets:
                api_bench.require_env(t.provider.key_env)
                if t.provider.base_url_env:
                    api_bench.require_env(t.provider.base_url_env)
        except api_bench.MissingEnv as e:
            sys.exit(str(e))

    problems = {t: load_problems(TASKS[t], args.split, n, args.offset) for t in tasks}

    if args.dry_run:
        total_ub = total_est = 0.0
        for target in targets:
            for t in tasks:
                d = api_bench.dry_run(target, t, problems[t], max_tokens=args.max_tokens,
                                      assume_output_tokens=args.assume_output_tokens, temperature=args.temperature)
                label = target.label(t, args.split)
                if d.get("price"):
                    total_ub += d["upper_bound_usd"]
                    total_est += d["estimate_usd"]
                    cost = f"est ${d['estimate_usd']:.3f} (upper bound ${d['upper_bound_usd']:.3f})"
                else:
                    cost = "no price: pass --price"
                print(f"{label:<55} n={d['n']:<5} max_tokens={d['max_tokens']:<6} {cost}")
        print(f"\nTotal: est ${total_est:.2f}, upper bound ${total_ub:.2f} "
              f"(estimate assumes the mean output tokens above; upper bound assumes every reply hits max_tokens)")
        if targets and tasks:
            first = api_bench.dry_run(targets[0], tasks[0], problems[tasks[0]][:1], max_tokens=args.max_tokens,
                                      temperature=args.temperature)
            print("\nFirst request, keys redacted:")
            print(json.dumps(first["first_request"], indent=2)[:3000])
        return 0

    sha = git_sha()
    out_dir = Path("results/phase2") / time.strftime("%Y%m%d-%H%M%S")
    out_dir.mkdir(parents=True, exist_ok=True)
    command = "python experiments/phase2.py " + " ".join(sys.argv[1:] if argv is None else argv)
    budget = api_bench.Budget(args.max_usd)
    transport = api_bench.HttpxTransport()
    rows = []
    print(f"{len(targets) * len(tasks)} configurations, cap ${args.max_usd:.2f} -> {out_dir}", flush=True)
    for target in targets:
        for t in tasks:
            label = target.label(t, args.split)
            try:
                result = api_bench.run_config(
                    target, t, problems[t], split=args.split, offset=args.offset, transport=transport,
                    budget=budget, concurrency=args.concurrency, max_tokens=args.max_tokens,
                    temperature=args.temperature, max_retries=args.max_retries)
            except api_bench.FatalAPIError as e:
                print(f"  {label:<55} FAILED: {e}", flush=True)
                continue
            cfg, s = result["config"], result["summary"]
            cfg.update({"label": label, "git_sha": sha, "command": command, "max_usd": args.max_usd})
            (out_dir / f"{label}.json").write_text(json.dumps(result))
            rows.append(row(result))
            acc = f"{s['accuracy']:.1%}" if s["accuracy"] is not None else "n/a"
            print(f"  {label:<55} n {s['n']}/{s['n_planned']}  acc {acc}  "
                  f"tok/task {s['mean_output_tokens'] or float('nan'):6.0f}  ${s['cost_usd']:.3f}  "
                  f"spent ${budget.spent:.3f}" + ("  STOPPED AT CAP" if s["stopped_by_spend_cap"] else ""),
                  flush=True)
            if s["stopped_by_spend_cap"]:
                break
        else:
            continue
        break

    with open(out_dir / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        w.writeheader()
        w.writerows(rows)
    print(f"Wrote {len(rows)} results to {out_dir}; spent ${budget.spent:.4f} of ${args.max_usd:.2f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
