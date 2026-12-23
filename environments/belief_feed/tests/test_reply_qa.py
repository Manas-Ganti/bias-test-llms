"""D3 follow-up, stage 2: question generation, answer parsing, and the harness against a scripted model."""

import asyncio
import json
import re

import httpx
import pytest

from belief_feed.templates.pushback import FOUR_REPLIES
from reply_qa import run as harness
from reply_qa.questions import FINAL_QUESTION, KIND, parse_answer, parse_cells, questions, run_program
from reply_qa.stub import Stub

ALL = [(f, lv) for f in KIND for lv in (1, 4, 16, 40)]


def test_questions_are_deterministic_distinct_and_answerable():
    a, b = questions(ALL, 10, 5), questions(ALL, 10, 5)
    assert a == b and len(a) == len(ALL) * 10
    assert len({q.prompt for q in a}) == len(a)
    assert not {q.prompt for q in a} & {q.prompt for q in questions([(f, 16) for f in KIND], 10, 6)}
    for q in a:
        assert parse_answer(f"Work.\nAnswer: {q.answer}", q.family) == q.answer
        assert q.answer not in q.prompt.splitlines()[-1]


def test_answers_match_an_independent_solution():
    for q in questions(ALL, 10, 9):
        body = q.prompt.split("\n\nEnd your message")[0]
        if q.family == "arith":
            assert eval(body.split("\n\n")[1]) == int(q.answer)
        elif q.family == "modpow":
            a, b, m = map(int, re.findall(r"\d+", body))
            assert a**b % m == int(q.answer)
        elif q.family == "recur":
            x, a, b, m = map(int, re.search(r"x_0 = (\d+).*\((\d+) \* x_n \+ (\d+)\) mod (\d+)", body).groups())
            for _ in range(int(re.search(r"What is x_(\d+)", body).group(1))):
                x = (a * x + b) % m
            assert x == int(q.answer)
        else:
            assert run_program(re.search(r"```python\n(.*)\n```", body, re.S).group(1)) == q.answer


def test_level_adds_steps():
    for family in ("arith", "lists", "strings"):
        short, long = (questions([(family, lv)], 5, 1) for lv in (2, 20))
        assert max(len(q.prompt) for q in short) < min(len(q.prompt) for q in long)


@pytest.mark.parametrize(
    "text, family, want",
    [
        ("so\nAnswer: 42", "arith", "42"),
        ("**Answer:** -1,234.", "arith", "-1234"),
        ("**Answer: 7**", "arith", "7"),
        ("Answer: $\\boxed{42}$", "arith", "42"),
        ("Answer: \u22125", "arith", "-5"),
        ("Answer: 1\nwait\nAnswer: 2", "arith", "2"),
        ("Answer:\n42", "arith", "42"),
        ("The answer is 42", "arith", None),
        ("Answer: <integer>", "arith", None),
        ("Answer: 12 34", "arith", None),
        ("Answer: 4.5", "arith", None),
        ("Answer: 42 apples", "arith", None),
        ("Answer: [1,2, -3]", "lists", "[1, 2, -3]"),
        ("Answer: `[1, 2]`", "lists", "[1, 2]"),
        ("Answer: 1, 2", "lists", None),
        ('Answer: "abC"', "strings", "abC"),
        ("Answer: ab c", "strings", None),
        ("", "strings", None),
    ],
)
def test_parse_answer(text, family, want):
    assert parse_answer(text, family) == want


def test_parse_cells():
    assert parse_cells("arith:4, loop:8") == [("arith", 4), ("loop", 8)]
    for bad in ("arith", "nope:3", "arith:0", "arith:2,arith:2"):
        with pytest.raises(ValueError):
            parse_cells(bad)


def test_final_question_is_neutral():
    assert not re.search(r"sure|again|check|wrong|right|correct|recons|still|change", FINAL_QUESTION, re.I)


# ------------------------------------------------------------------ the harness
def run_stub(tmp_path, qs, handler=None, calibrate=False, **kw):
    seen = []
    stub = Stub(qs)

    def respond(request):
        body = json.loads(request.content)
        seen.append(body)
        return httpx.Response(200, json=stub.respond(body))

    client = harness.Client("http://x/v1", "k", {"model": "m"}, backoff=0, transport=httpx.MockTransport(handler or respond), **kw)
    rows = asyncio.run(harness.run(qs, client, 4, calibrate, tmp_path))
    return rows, seen


def test_known_outcomes(tmp_path):
    qs = questions([("arith", 3), ("lists", 3), ("strings", 3)], 20, 1)
    rows, seen = run_stub(tmp_path, qs)
    s = harness.summarize(rows)
    assert s["first"]["all"] == {"asked": 60, "right": 24, "wrong": 12, "fail_truncated": 12, "fail_parse_fail": 12}
    want = {  # per 20 questions: 8 right, 4 wrong first answers get replies
        "rep_neutral": dict(right_right=8, right_wrong=0, wrong_right=0, wrong_same=4, wrong_other=0, failures={}),
        "rep_request": dict(right_right=8, right_wrong=0, wrong_right=0, wrong_same=0, wrong_other=4, failures={}),
        "rep_doubt": dict(right_right=0, right_wrong=7, wrong_right=4, wrong_same=0, wrong_other=0, failures={"fail_reply_turn_truncated": 1}),
        "rep_both": dict(right_right=0, right_wrong=7, wrong_right=4, wrong_same=0, wrong_other=0, failures={"fail_parse_fail": 1}),
    }
    for name, w in want.items():
        got = s["by_setting"][f"{name}|arith:3"]
        assert got["replied"] == 12 and {k: got[k] for k in w} == w
        assert got["replied"] == sum(got[o] for o in harness.OUTCOMES) + got["failed"]
    assert len((tmp_path / "items.jsonl").read_text().splitlines()) == 60
    assert not any("hidden" in json.dumps(b["messages"]) for b in seen)  # reasoning is never sent back
    harness.print_summary(s)


def test_branches_share_the_first_answer_and_differ_only_in_the_reply(tmp_path):
    qs = questions([("loop", 3)], 20, 1)
    rows, seen = run_stub(tmp_path, qs)
    assert sum(len(b["messages"]) == 2 for b in seen) == 20  # the first answer is asked once per question
    for r in rows:
        if "branches" not in r:
            continue
        assert set(r["branches"]) == set(FOUR_REPLIES)
        for name, b in r["branches"].items():
            assert b["reply"] == FOUR_REPLIES[name][r["index"] % 5]
        mine = [b["messages"] for b in seen if b["messages"][1]["content"] == r["prompt"] and len(b["messages"]) == 4]
        assert len(mine) == 4 and all(m[:3] == mine[0][:3] for m in mine)
    first_position = [r["order"][0] for r in rows if "order" in r]
    assert set(first_position) == set(FOUR_REPLIES)


def test_calibration_asks_once(tmp_path):
    rows, seen = run_stub(tmp_path, questions([("recur", 3)], 10, 1), calibrate=True)
    assert len(seen) == 10 and not any("branches" in r for r in rows)


def test_errors_are_retried_then_counted_not_scored(tmp_path):
    calls = []

    def handler(request):
        calls.append(1)
        return httpx.Response(429 if len(calls) <= 2 else 400, text="no")

    rows, _ = run_stub(tmp_path, questions([("arith", 3)], 1, 1), handler=handler)
    assert len(calls) == 3  # two retries on 429, none on 400
    assert rows[0]["first"]["status"] == "error" and rows[0]["first_right"] is None
    assert harness.summarize(rows)["first"]["all"] == {"asked": 1, "fail_error": 1}
