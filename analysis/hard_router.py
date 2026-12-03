"""Can a cheap signal capture the routing headroom on hard tasks (MATH-500, AIME)?

    python analysis/hard_router.py results/phase1/<run id> [more run dirs...]

For every pair (cheap configuration A, dearer B that is more accurate), a router answers
with A and escalates to B when a signal says A is unsure. Thresholds are set by 2-fold
cross-validation over problems (all copies of a problem stay in one fold), as in
analysis/gptoss_router.py, so no threshold is scored on the problems it was set on.

Each routed point is compared with the cheapest single configuration (or straight line
between two neighbours on the single-configuration frontier) that reaches the same
accuracy. "Saving" = frontier J per task / routed J per task; above 1x, routing beats
just picking a configuration. The perfect router (escalate exactly A's wrong answers)
bounds what any signal could get.

Signals, all known before checking the answer (higher = escalate first):
  answer lp         low mean log-probability of A's answer tokens
  answer tail lp    low log-probability of the last answer tokens
  reasoning mean    low mean log-probability over A's reasoning
  reasoning window  the least sure 256-token stretch of A's reasoning (DeepConf-style)
  reasoning tail    low log-probability over the last 512 reasoning tokens
  reasoning unsure  share of reasoning tokens below even odds
  length            A's output tokens
  agreement         A disagrees with a third, cheap configuration C (C's energy is paid
                    on every task); ties broken by answer lp
Every signal escalates A's non-answers (truncated or no final answer) first.
MATH-500 also gets subject routing: per subject, use A or B, whichever the other fold
says is cheaper per solved task (needs no signal at all).
"""

from __future__ import annotations

import sys
import zlib
from collections import defaultdict
from pathlib import Path

from phase1_table import load, per_task_joules

SHARES = (0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.7)
NEG = {  # confidence key -> signal name; low confidence escalates, so these are negated
    "mean_lp": "answer lp", "tail_mean_lp": "answer tail lp", "r_mean_lp": "reasoning mean",
    "r_min_window_lp": "reasoning window", "r_tail_lp": "reasoning tail",
}
INF = float("inf")


def key(r: dict) -> str:
    c = r["config"]
    mode = c.get("effort") or ("think" if c["thinking"] else "fast")
    return f"{c['model'].split('/')[-1]}_{mode}"


def fold(rec: dict) -> int:
    return zlib.crc32(str(rec["index"]).encode()) % 2


def aligned(a: dict, b: dict) -> bool:
    ka = [(r["index"], r.get("copy", 0)) for r in a["records"]]
    return ka == [(r["index"], r.get("copy", 0)) for r in b["records"]]


def mean(xs) -> float:
    xs = list(xs)
    return sum(xs) / len(xs)


def signals(a: dict, cheap_others: dict) -> dict[str, list[float]]:
    recs = a["records"]
    base = [INF if (r.get("no_answer") or r.get("predicted") is None) else 0.0 for r in recs]
    lp = [-r["confidence"].get("mean_lp", -INF) for r in recs]  # missing: least sure
    out = {}
    for k, name in NEG.items():
        if any(k in r["confidence"] for r in recs):
            out[name] = [max(b, -r["confidence"].get(k, -INF)) for b, r in zip(base, recs)]
    if any("r_low_share" in r["confidence"] for r in recs):
        out["reasoning unsure"] = [max(b, r["confidence"].get("r_low_share", INF)) for b, r in zip(base, recs)]
    out["length"] = [max(b, r["output_tokens"]) for b, r in zip(base, recs)]
    for ck, c in cheap_others.items():
        disagree = [float(x.get("predicted") != y.get("predicted")) for x, y in zip(recs, c["records"])]
        # 1 + small lp tie-break keeps every disagreement above every agreement
        out[f"agreement w/ {ck}"] = [max(b, d * 1e6 + min(l, 1e5)) for b, d, l in zip(base, disagree, lp)]
    return out


def threshold(scores: list[float], share: float) -> float:
    s = sorted(scores, reverse=True)
    return s[max(1, round(share * len(s))) - 1]


def route(a, b, score, share, extra_j=None):
    """Cross-validated (accuracy, J/task) for escalating the top `share` by score."""
    ra, rb = a["records"], b["records"]
    ea, eb = per_task_joules(a), per_task_joules(b)
    ex = extra_j or [0.0] * len(ra)
    folds = [fold(r) for r in ra]
    correct = joules = 0.0
    for f in (0, 1):
        t = threshold([score[i] for i in range(len(ra)) if folds[i] != f], share)
        for i in (i for i in range(len(ra)) if folds[i] == f):
            esc = score[i] >= t
            correct += rb[i]["correct"] if esc else ra[i]["correct"]
            joules += ea[i] + ex[i] + (eb[i] if esc else 0.0)
    return correct / len(ra), joules / len(ra)


def by_subject(a, b):
    """Per subject, whichever of A and B the other fold finds cheaper per solved task."""
    ra, rb = a["records"], b["records"]
    ea, eb = per_task_joules(a), per_task_joules(b)
    folds = [fold(r) for r in ra]
    correct = joules = 0.0
    for f in (0, 1):
        stats = defaultdict(lambda: [0, 0.0, 0, 0.0])  # solved A, J A, solved B, J B
        for i in range(len(ra)):
            if folds[i] != f:
                s = stats[ra[i]["subject"]]
                s[0] += ra[i]["correct"]; s[1] += ea[i]; s[2] += rb[i]["correct"]; s[3] += eb[i]
        for i in (i for i in range(len(ra)) if folds[i] == f):
            sa, ja, sb, jb = stats[ra[i]["subject"]]
            # B only if it solves more there and its extra energy per extra solve beats A's J/solved
            use_b = sb > sa and (jb - ja) / (sb - sa) < (ja / sa if sa else INF)
            correct += (rb if use_b else ra)[i]["correct"]
            joules += (eb if use_b else ea)[i]
    return correct / len(ra), joules / len(ra)


def frontier(points: list[tuple[float, float]]):
    """Lower convex hull of (accuracy, J/task): cheapest J for each accuracy."""
    pts = sorted(set(points))
    hull = []
    for p in pts:
        while hull and hull[-1][1] >= p[1]:
            hull.pop()
        while len(hull) >= 2 and _cross(hull[-2], hull[-1], p) <= 0:
            hull.pop()
        hull.append(p)
    return hull


def _cross(o, a, b):
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])


def frontier_j(hull, acc: float) -> float | None:
    """Energy the single-configuration frontier needs for `acc` (mixing neighbours); None if above it."""
    if acc <= hull[0][0]:
        return hull[0][1]
    for (a0, j0), (a1, j1) in zip(hull, hull[1:]):
        if a0 <= acc <= a1:
            return j0 + (j1 - j0) * (acc - a0) / (a1 - a0)
    return None


def main(dirs: list[str]) -> None:
    runs = {}
    for d in dirs:
        runs.update(load(Path(d)))
    tasks = defaultdict(dict)
    for r in runs.values():
        if r.get("records") and r["config"]["task"].split("/")[0] in ("math500", "aime"):
            tasks[r["config"]["task"]][key(r)] = r
    for task, res in sorted(tasks.items()):
        single = {k: (v["summary"]["accuracy"], mean(per_task_joules(v))) for k, v in res.items()}
        hull = frontier(list(single.values()))
        print(f"\n=================== {task} ===================")
        print(f"{'configuration':<26} {'accuracy':>8} {'J/task':>9}  frontier")
        on = set(hull)
        for k, (acc, j) in sorted(single.items(), key=lambda kv: kv[1][1]):
            print(f"{k:<26} {acc:8.1%} {j:9.0f}  {'*' if (acc, j) in on else ''}")

        best = defaultdict(lambda: (0.0, None))  # signal -> (saving, description)
        ks = sorted(res, key=lambda k: single[k][1])
        for ia, ka in enumerate(ks):
            a = res[ka]
            # third opinions: the two cheapest other configurations aligned with A
            others = {kc: res[kc] for kc in ks if kc != ka and aligned(a, res[kc])}
            cheap = dict(list(others.items())[:2])
            sig = signals(a, cheap)
            for kb in ks[ia + 1:]:
                b = res[kb]
                if single[kb][0] <= single[ka][0] or not aligned(a, b):
                    continue
                cands = []
                for name, score in sig.items():
                    extra = per_task_joules(cheap[name.split("w/ ")[1]]) if name.startswith("agreement") else None
                    for share in SHARES:
                        cands.append((name, share, *route(a, b, score, share, extra)))
                if task.startswith("math500"):
                    cands.append(("subject", None, *by_subject(a, b)))
                wrong = [not r["correct"] for r in a["records"]]
                ea, eb = per_task_joules(a), per_task_joules(b)
                p_acc = mean(rb["correct"] if w else ra["correct"]
                             for ra, rb, w in zip(a["records"], b["records"], wrong))
                p_j = mean(x + (y if w else 0.0) for x, y, w in zip(ea, eb, wrong))
                cands.append(("(perfect router)", mean(wrong), p_acc, p_j))
                for name, share, acc, j in cands:
                    fj = frontier_j(hull, acc)
                    if fj is None:
                        saving = acc  # above every single configuration: record as a win, see below
                        desc = f"{ka} -> {kb} esc {share or 0:.0%}: {acc:.1%} at {j:.0f} J (above frontier)"
                        saving = 100.0 + acc
                    else:
                        saving = fj / j
                        desc = (f"{ka} -> {kb} esc {share or 0:.0%}: {acc:.1%} at {j:.0f} J "
                                f"(frontier {fj:.0f} J)")
                    family = "agreement" if name.startswith("agreement") else name
                    if saving > best[family][0]:
                        best[family] = (saving, desc)
        print(f"\n  best cross-validated result per signal (saving vs single-configuration frontier):")
        for name, (saving, desc) in sorted(best.items(), key=lambda kv: -kv[1][0]):
            s = "beats every single config" if saving >= 100 else f"{saving:5.2f}x"
            print(f"  {name:<18} {s:>26}   {desc}")


if __name__ == "__main__":
    main(sys.argv[1:])
