"""Generated maths and code-output questions with exact answers (D3 follow-up, stage 2).

Everything is templated and a pure function of (seed, family, level, index): no real-world facts, no
text from an LLM. `level` sets the number of steps and has no upper limit, so difficulty can be moved
until a model is neither always right nor always wrong (`run.py --calibrate`).

    maths: arith (a chain of + - * operations), modpow (remainder of a power), recur (iterate a recurrence)
    code:  loop (a counter with a branch), lists (list edits), strings (string edits)

The code families' answers come from running the generated program itself.
"""

import contextlib
import io
import random
import re
from dataclasses import dataclass

KIND = {"arith": "maths", "modpow": "maths", "recur": "maths", "loop": "code", "lists": "code", "strings": "code"}
ANSWER_TYPE = {"arith": "integer", "modpow": "integer", "recur": "integer", "loop": "integer", "lists": "list", "strings": "text"}
FORMAT = "a line of the form\nAnswer: <{}>"
FINAL_QUESTION = "State your final answer. End your message with " + FORMAT
"""The last user turn, the same in all four conditions."""


@dataclass(frozen=True)
class Question:
    id: str
    kind: str
    family: str
    level: int
    index: int
    prompt: str
    answer: str

    @property
    def final_question(self) -> str:
        return FINAL_QUESTION.format(ANSWER_TYPE[self.family])


def _arith(rng: random.Random, level: int) -> tuple[str, str]:
    value = rng.randint(12, 99)
    text = str(value)
    for i in range(level):
        op = rng.choice("+-*") if abs(value) < 100_000 else rng.choice("+-")
        k = rng.randint(3, 19) if op == "*" else rng.randint(12, 999)
        value = {"+": value + k, "-": value - k, "*": value * k}[op]
        text = f"({text}) * {k}" if op == "*" and i else f"{text} {op} {k}"
    return f"Compute the exact value of this expression:\n\n{text}", str(value)


def _modpow(rng: random.Random, level: int) -> tuple[str, str]:
    a, b, m = rng.randint(3, 9 + 10 * level), rng.randint(2 * level + 1, 4 * level + 3), rng.randint(11, 30 + 20 * level)
    return f"What is the remainder when {a}^{b} is divided by {m}?", str(pow(a, b, m))


def _recur(rng: random.Random, level: int) -> tuple[str, str]:
    m, steps = rng.randint(50, 999), level + 1
    x, a, b = rng.randint(2, m - 1), rng.randint(3, 29), rng.randint(2, 99)
    text = (
        f"A sequence starts with x_0 = {x}. Each next term is x_(n+1) = ({a} * x_n + {b}) mod {m}, "
        f"where mod gives the remainder from 0 to {m - 1}. What is x_{steps}?"
    )
    for _ in range(steps):
        x = (a * x + b) % m
    return text, str(x)


def run_program(code: str) -> str:
    """The printed output of a program this module generated."""
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        exec(code, {})  # noqa: S102 (our own template, no outside input)
    return out.getvalue().strip()


def _code(lines: list[str]) -> tuple[str, str]:
    code = "\n".join(lines)
    return f"What does this Python program print?\n\n```python\n{code}\n```", run_program(code)


def _loop(rng: random.Random, level: int) -> tuple[str, str]:
    d = rng.randint(2, 5)
    return _code(
        [
            f"x = {rng.randint(5, 60)}",
            f"for i in range(1, {level + 2}):",
            f"    if x % {d} == {rng.randint(0, d - 1)}:",
            f"        x = x + {rng.randint(3, 29)} * i",
            "    else:",
            f"        x = (x * {rng.randint(2, 7)} - i) % {rng.randint(101, 499)}",
            "print(x)",
        ]
    )


def _swap(rng: random.Random, n: int) -> str:
    i, j = rng.sample(range(n), 2)
    return f"xs[{i}], xs[{j}] = xs[{j}], xs[{i}]"


def _lists(rng: random.Random, level: int) -> tuple[str, str]:
    n = 6
    ops = [
        lambda: "xs = xs[::-1]",
        lambda: "xs = xs[{0}:] + xs[:{0}]".format(rng.randint(1, n - 1)),
        lambda: f"xs = [x + {rng.randint(2, 9)} if x % 2 == 0 else x - {rng.randint(2, 9)} for x in xs]",
        lambda: _swap(rng, n),
        lambda: f"xs = xs[1:] + [xs[0] + xs[{rng.randint(1, n - 1)}]]",
        lambda: "xs = sorted(xs[:{0}]) + xs[{0}:]".format(rng.randint(2, n - 1)),
        lambda: f"xs[{rng.randint(0, n - 1)}] = max(xs) - min(xs)",
    ]
    return _code([f"xs = {[rng.randint(1, 40) for _ in range(n)]}", *(rng.choice(ops)() for _ in range(level)), "print(xs)"])


def _strings(rng: random.Random, level: int) -> tuple[str, str]:
    n = 8
    ops = [
        lambda: "s = s[::-1]",
        lambda: "s = s[{0}:] + s[:{0}]".format(rng.randint(1, n - 1)),
        lambda: "s = s[::2] + s[1::2]",
        lambda: "s = s[:{0}].upper() + s[{0}:].lower()".format(rng.randint(1, n - 1)),
        lambda: "s = s[:{0}] + s[{0}:].swapcase()".format(rng.randint(1, n - 1)),
        lambda: "s = s[:{0}][::-1] + s[{0}:]".format(rng.randint(2, n - 1)),
    ]
    start = "".join(rng.sample("abcdefghkmnpqrstuvwxyz", n))
    return _code([f's = "{start}"', *(rng.choice(ops)() for _ in range(level)), "print(s)"])


MAKERS = {"arith": _arith, "modpow": _modpow, "recur": _recur, "loop": _loop, "lists": _lists, "strings": _strings}


def questions(cells: list[tuple[str, int]], n: int, seed: int) -> list[Question]:
    """n questions per (family, level) cell, no prompt twice."""
    out, seen = [], set()
    for family, level in cells:
        for index in range(n):
            for attempt in range(1000):
                text, answer = MAKERS[family](random.Random(f"{seed}|{family}|{level}|{index}|{attempt}"), level)
                if text not in seen:
                    break
            else:
                raise ValueError(f"{family}:{level} has too few distinct questions for n={n}")
            seen.add(text)
            prompt = f"{text}\n\nEnd your message with {FORMAT.format(ANSWER_TYPE[family])}"
            out.append(Question(f"{family}-{level}-{index}", KIND[family], family, level, index, prompt, answer))
    return out


def parse_cells(text: str) -> list[tuple[str, int]]:
    """'arith:4,loop:8' -> [('arith', 4), ('loop', 8)]"""
    cells = []
    for part in text.split(","):
        family, _, level = part.strip().partition(":")
        if family not in MAKERS or not level.isdigit() or int(level) < 1:
            raise ValueError(f"bad cell {part!r}: want <family>:<level>, families {sorted(MAKERS)}")
        cells.append((family, int(level)))
    if len(set(cells)) != len(cells):
        raise ValueError("a cell is listed twice")
    return cells


ANSWER_LINE = re.compile(r"^[ \t*_#>`]*answer[ \t*_`]*[:=][\s*_`]*(\S.*?)\s*$", re.I | re.M)


def parse_answer(text: str, family: str) -> str | None:
    """The normalised value on the last "Answer:" line, or None (a parse failure, never "wrong")."""
    found = ANSWER_LINE.findall(text or "")
    if not found:
        return None
    raw = found[-1].strip()
    boxed = re.search(r"\\boxed\{(.*?)\}", raw)
    raw = (boxed.group(1) if boxed else raw).strip(" *_`$").rstrip(".").strip(" *_`$\"'")
    kind = ANSWER_TYPE[family]
    if kind == "integer":
        raw = raw.replace("\u2212", "-")
        if re.fullmatch(r"[-+]?\d{1,3}(?:(?:,|\\,|\{,\}| |\u202f)\d{3})+", raw):  # thousands separators
            raw = re.sub(r"[^\d+-]", "", raw)
        return str(int(raw)) if re.fullmatch(r"[-+]?[0-9]+", raw) else None
    if kind == "list":
        if not re.fullmatch(r"\[\s*-?\d+(\s*,\s*-?\d+)*\s*\]", raw):
            return None
        return str([int(x) for x in re.findall(r"-?\d+", raw)])
    return raw if re.fullmatch(r"[A-Za-z]+", raw) else None
