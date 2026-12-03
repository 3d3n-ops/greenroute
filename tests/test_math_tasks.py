from greenroute import math_tasks as mt
from greenroute.tasks import TASKS, THINK_MAX_TOKENS, think_budget


def test_last_boxed_handles_nesting_and_takes_the_last():
    assert mt.last_boxed("try \\boxed{1} then \\boxed{\\frac{1}{2}}") == "\\frac{1}{2}"
    assert mt.last_boxed("\\boxed{(3, \\frac{\\pi}{2})}") == "(3, \\frac{\\pi}{2})"
    assert mt.last_boxed("\\fbox{7}") == "7"
    assert mt.last_boxed("no box") is None
    assert mt.last_boxed("cut off \\boxed{\\frac{1") is None


def test_prompt_asks_for_a_boxed_answer():
    msg = mt.build_messages("What is 1+1?")
    assert msg[0]["role"] == "user" and "\\boxed{}" in msg[0]["content"] and "1+1" in msg[0]["content"]


def test_aime_extract():
    assert mt.aime_extract("so the answer is \\boxed{033}") == "33"
    assert mt.aime_extract("\\boxed{1,000}") == "1000"
    assert mt.aime_extract("we get 12, and finally 204.") == "204"  # no box: last whole number
    assert mt.aime_extract("\\boxed{12} wait, check 5") == "12"  # a box wins over later numbers
    assert mt.aime_extract("nothing") is None


def test_aime_scoring():
    p = {"answer": "33"}
    s = mt.aime_score(["\\boxed{033}", "\\boxed{34}", None], [p, p, p])
    assert [x["correct"] for x in s] == [True, False, False]
    assert s[2]["predicted"] is None


def _m(answer):
    return {"answer": answer, "level": 3, "subject": "Algebra"}


def test_math500_equivalent_forms_count():
    cases = [
        ("\\left( 3, \\frac{\\pi}{2} \\right)", "The answer is $\\boxed{(3, \\pi/2)}$."),
        ("\\frac{11}{36}", "\\boxed{\\dfrac{11}{36}}"),
        ("145^\\circ", "\\boxed{145}"),
        ("1,-2", "\\boxed{-2, 1}"),
        ("0.5", "\\boxed{\\frac12}"),
    ]
    s = mt.math500_score([a for _, a in cases], [_m(g) for g, _ in cases])
    assert all(x["correct"] for x in s), s


def test_math500_wrong_and_missing_answers():
    s = mt.math500_score(["\\boxed{\\frac{12}{36}}", None, "\\boxed{204} but 203 appears in the work"],
                         [_m("\\frac{11}{36}"), _m("3"), _m("203")])
    assert [x["correct"] for x in s] == [False, False, False]
    assert s[0]["predicted"] == "\\frac{12}{36}" and s[0]["level"] == 3


def test_math500_unboxed_answer_falls_back_to_the_text():
    assert mt.math500_score(["Therefore x = 7"], [_m("7")])[0]["correct"]


def test_math_tasks_registered_with_long_thinking_budgets():
    for name, splits in (("aime", ("test", "2024", "2025")), ("math500", ("test",))):
        t = TASKS[name]
        assert t.splits == splits and t.loader is not None
        assert think_budget(t) == 30000 and t.max_tokens == 4096
    # Existing tasks keep the shared budget, so earlier results stay comparable.
    assert think_budget(TASKS["gsm8k"]) == think_budget(TASKS["humaneval"]) == THINK_MAX_TOKENS == 15000


def test_loader_slices_with_offset(monkeypatch):
    from dataclasses import replace

    from greenroute.tasks import load_problems

    rows = [{"task_id": i} for i in range(10)]
    t = replace(TASKS["aime"], loader=lambda split: rows)
    assert [r["task_id"] for r in load_problems(t, "test", n=3, offset=4)] == [4, 5, 6]
    assert len(load_problems(t, "2025")) == 10
