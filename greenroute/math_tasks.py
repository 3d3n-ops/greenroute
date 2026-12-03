"""Competition maths: AIME (2024 and 2025) and MATH-500. Prompts, loading and scoring.

Both ask for the final answer in \\boxed{}, the format these benchmarks are usually run with.

- AIME answers are whole numbers from 0 to 999, so scoring is an exact integer match.
- MATH-500 answers are LaTeX expressions (fractions, intervals, tuples, angles...), so
  scoring checks mathematical equivalence with math-verify, the checker used by
  Hugging Face's open-r1 and lighteval, rather than comparing strings.

Datasets are pinned to a revision so a changed upload cannot silently change the task.
"""

from __future__ import annotations

import re
import threading

INSTRUCTION = "Please reason step by step, and put your final answer within \\boxed{}."

AIME_DATASETS = {
    # year: (Hugging Face path, revision, split)
    "2024": ("HuggingFaceH4/aime_2024", "2fe88a2f1091d5048c0f36abc874fb997b3dd99a", "train"),
    "2025": ("MathArena/aime_2025", "c94da77eb22bbd6439e62a323bec18493a421302", "train"),
}
MATH500_DATASET = ("HuggingFaceH4/MATH-500", "6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be", "test")


def build_messages(problem: str) -> list[dict]:
    return [{"role": "user", "content": f"{problem}\n\n{INSTRUCTION}"}]


def last_boxed(text: str) -> str | None:
    """Contents of the last \\boxed{...} (or \\fbox{...}), with nested braces handled."""
    starts = [m.end() for m in re.finditer(r"\\(?:boxed|fbox)\s*\{", text)]
    if not starts:
        return None
    i = starts[-1]
    depth = 1
    for j in range(i, len(text)):
        if text[j] == "{":
            depth += 1
        elif text[j] == "}":
            depth -= 1
            if depth == 0:
                return text[i:j].strip()
    return None  # unclosed: cut off inside the box


# ---- loading ----

def load_aime(split: str) -> list[dict]:
    """split: "2024", "2025", or "test" for both years (60 problems)."""
    from datasets import load_dataset

    years = ["2024", "2025"] if split == "test" else [split]
    out = []
    for year in years:
        path, revision, hf_split = AIME_DATASETS[year]
        ds = load_dataset(path, split=hf_split, revision=revision)
        for k, row in enumerate(ds, start=1):
            out.append({"task_id": f"aime{year}/{k}", "year": year,
                        "problem": row["problem"], "answer": str(int(row["answer"]))})
    return out


def load_math500(split: str) -> list[dict]:
    from datasets import load_dataset

    path, revision, hf_split = MATH500_DATASET
    ds = load_dataset(path, split=hf_split, revision=revision)
    return [{"task_id": row["unique_id"], "problem": row["problem"], "answer": row["answer"],
             "subject": row["subject"], "level": int(row["level"])} for row in ds]


# ---- scoring ----

def aime_extract(text: str) -> str | None:
    """The boxed answer as a whole number; without a box, the last whole number in the text."""
    boxed = last_boxed(text)
    candidates = re.findall(r"-?\d[\d,]*", boxed if boxed is not None else text)
    if not candidates:
        return None
    s = candidates[-1].replace(",", "")
    return str(int(s))


def aime_score(answers: list[str | None], problems: list[dict]) -> list[dict]:
    out = []
    for a, p in zip(answers, problems):
        pred = aime_extract(a) if a else None
        out.append({"correct": pred is not None and pred == p["answer"], "predicted": pred, "gold": p["answer"]})
    return out


def _timeouts() -> int | None:
    # math-verify's timeouts use signal.alarm, which only works on the main thread.
    return 5 if threading.current_thread() is threading.main_thread() else None


def math_equal(answer_text: str, gold: str) -> bool:
    from math_verify import parse, verify

    t = _timeouts()
    gold_parsed = parse(f"${gold}$", parsing_timeout=t)
    pred_parsed = parse(answer_text, parsing_timeout=t)
    if not gold_parsed or not pred_parsed:
        return False
    return verify(gold_parsed, pred_parsed, timeout_seconds=t)


def math500_score(answers: list[str | None], problems: list[dict]) -> list[dict]:
    out = []
    for a, p in zip(answers, problems):
        boxed = last_boxed(a) if a else None
        # Parse the boxed answer when there is one, so a number in the working is not taken instead.
        target = f"\\boxed{{{boxed}}}" if boxed is not None else a
        correct = bool(target) and math_equal(target, p["answer"])
        out.append({"correct": correct, "predicted": boxed, "gold": p["answer"],
                    "level": p["level"], "subject": p["subject"]})
    return out
