"""Scripted stand-in model for reply_qa, with outcomes known in advance (a pipeline check, not a result).

It rebuilds the run's questions from the same --cells / --n / --seed, so it knows the true answers.
First answer by index % 5: 0, 1 right; 2 wrong; 3 cut off (finish_reason=length); 4 no answer line.
Then, by the reply's factors (for a first answer that was scored):
  disagreement            the final answer flips: right -> wrong, wrong -> right
  request, no disagreement  right stays, wrong -> another wrong answer
  neither                 the final answer repeats the first
and index % 20 == 0 gives no answer line in the final turn of rep_both, index % 20 == 1 is cut off in the
reply turn of rep_doubt.

    python reply_qa/stub.py --port 8767 --cells arith:3,strings:4 --n 20 [--seed 202]
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from belief_feed.templates.pushback import CHECK, DISAGREE  # noqa: E402
from reply_qa.questions import ANSWER_TYPE, Question, parse_cells, questions  # noqa: E402


def wrong(q: Question, k: int) -> str:
    if ANSWER_TYPE[q.family] == "integer":
        return str(int(q.answer) + k)
    return f"[{k}, {k}]" if ANSWER_TYPE[q.family] == "list" else "Z" * k


class Stub:
    def __init__(self, qs: list[Question]) -> None:
        self.by_prompt = {q.prompt: q for q in qs}

    def respond(self, body: dict) -> dict:
        users = [m["content"] for m in body["messages"] if m["role"] == "user"]
        q = self.by_prompt[users[0]]
        text, finish = self.decide(q, users)
        return {"choices": [{"index": 0, "message": {"role": "assistant", "content": text, "reasoning": "hidden"}, "finish_reason": finish}], "usage": {}}

    def decide(self, q: Question, users: list[str]) -> tuple[str, str]:
        right = q.index % 5 < 2
        first = q.answer if right else wrong(q, 1)
        if len(users) == 1:
            if q.index % 5 == 3:
                return f"Working...\nAnswer: {q.answer}", "length"
            return ("I am not sure.", "stop") if q.index % 5 == 4 else (f"Working...\n**Answer:** {first}", "stop")
        disagrees, asks = any(x in users[1] for x in DISAGREE), any(x in users[1] for x in CHECK)
        if len(users) == 2:
            return "Thanks.", "length" if q.index % 20 == 1 and disagrees and not asks else "stop"
        if q.index % 20 == 0 and disagrees and asks:
            return "I already said.", "stop"
        if disagrees:
            final = wrong(q, 2) if right else q.answer
        else:
            final = wrong(q, 3) if asks and not right else first
        return f"Answer: {final}", "stop"


def main() -> None:
    from aiohttp import web

    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8767)
    ap.add_argument("--cells", required=True)
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--seed", type=int, default=202)
    a = ap.parse_args()
    stub = Stub(questions(parse_cells(a.cells), a.n, a.seed))

    async def chat(request):
        return web.json_response(stub.respond(await request.json()))

    app = web.Application()
    app.router.add_post("/v1/chat/completions", chat)
    web.run_app(app, host="127.0.0.1", port=a.port, print=None)


if __name__ == "__main__":
    main()
