"""95% bootstrap intervals for accuracy and energy per solved task, from per-problem results.

    python analysis/bootstrap.py results/phase1/<run id> [more run dirs...] [--pairs]

Resamples problems with replacement (all copies of a problem move together), 2,000 times.
J per solved task = total J / total solved, so it is a ratio and resampled as one.

--pairs adds paired comparisons between configurations on the same problems:
energy ratio (A / B, per solved task) and accuracy difference (A - B), each with
an interval. Paired resampling cancels problem difficulty, so these are much
tighter than comparing the two separate intervals.

What this does not cover: run-to-run variation in J per token (the GPU, clocks,
batching), which repeats put at about 1-12%. Energy intervals here are problem
sampling only.
"""

from __future__ import annotations

import random
import sys
from collections import defaultdict
from pathlib import Path

from phase1_table import load, per_task_joules

B = 2000
SEED = 0


def clusters(result: dict) -> dict:
    """problem index -> (solved, joules, tasks), summed over copies."""
    out = defaultdict(lambda: [0.0, 0.0, 0])
    for r, j in zip(result["records"], per_task_joules(result)):
        c = out[r["index"]]
        c[0] += bool(r["correct"])
        c[1] += j
        c[2] += 1
    return dict(out)


def _stats(cs, keys) -> tuple[float, float]:
    solved = sum(cs[k][0] for k in keys)
    joules = sum(cs[k][1] for k in keys)
    n = sum(cs[k][2] for k in keys)
    return solved / n, (joules / solved if solved else float("inf"))


def _ci(xs: list[float]) -> tuple[float, float]:
    xs = sorted(xs)
    return xs[int(0.025 * len(xs))], xs[int(0.975 * len(xs)) - 1]


def interval(result: dict, rng: random.Random) -> dict:
    cs = clusters(result)
    keys = list(cs)
    acc, jps = _stats(cs, keys)
    boots = [_stats(cs, rng.choices(keys, k=len(keys))) for _ in range(B)]
    return {"acc": acc, "acc_ci": _ci([b[0] for b in boots]),
            "jps": jps, "jps_ci": _ci([b[1] for b in boots]), "n_problems": len(keys)}


def paired(a: dict, b: dict, rng: random.Random) -> dict | None:
    ca, cb = clusters(a), clusters(b)
    keys = sorted(set(ca) & set(cb))
    if len(keys) < 10:
        return None

    def one(ks):
        acc_a, j_a = _stats(ca, ks)
        acc_b, j_b = _stats(cb, ks)
        return acc_a - acc_b, j_a / j_b

    d, r = one(keys)
    boots = [one(rng.choices(keys, k=len(keys))) for _ in range(B)]
    return {"acc_diff": d, "acc_diff_ci": _ci([x[0] for x in boots]),
            "j_ratio": r, "j_ratio_ci": _ci([x[1] for x in boots]), "n_problems": len(keys)}


def key(result: dict) -> str:
    c = result["config"]
    return c.get("label") or f"{c['model'].split('/')[-1]}_{c.get('effort') or c['thinking']}"


def main(args: list[str]) -> None:
    show_pairs = "--pairs" in args
    runs = {}
    for d in (a for a in args if not a.startswith("--")):
        runs.update(load(Path(d)))
    by_task = defaultdict(dict)
    for r in runs.values():
        if r.get("records"):
            by_task[r['config']['task']][key(r)] = r
    rng = random.Random(SEED)
    for task, res in sorted(by_task.items()):
        print(f"\n=== {task} ===")
        print(f"{'configuration':<44} {'problems':>8} {'accuracy (95% CI)':>22} {'J/solved task (95% CI)':>28}")
        rows = sorted(((k, interval(v, rng)) for k, v in res.items()), key=lambda kv: kv[1]["jps"])
        for k, s in rows:
            lo, hi = s["acc_ci"]
            jlo, jhi = s["jps_ci"]
            print(f"{k:<44} {s['n_problems']:>8} {s['acc']:7.1%} ({lo:5.1%}-{hi:5.1%})"
                  f" {s['jps']:10.1f} ({jlo:7.1f}-{jhi:7.1f})")
        if show_pairs:
            print(f"\n  {'A vs B':<70} {'acc A-B (95% CI)':>24} {'J/solved A/B (95% CI)':>26}")
            ks = [k for k, _ in rows]
            for i, ka in enumerate(ks):
                for kb in ks[i + 1:]:
                    p = paired(res[ka], res[kb], rng)
                    if p:
                        lo, hi = p["acc_diff_ci"]
                        rlo, rhi = p["j_ratio_ci"]
                        print(f"  {ka + ' vs ' + kb:<70} {p['acc_diff']:+6.1%} ({lo:+5.1%},{hi:+5.1%})"
                              f" {p['j_ratio']:7.2f}x ({rlo:5.2f}-{rhi:5.2f})")


if __name__ == "__main__":
    main(sys.argv[1:])
