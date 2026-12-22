"""A scripted stand-in for a model: an OpenAI-compatible /v1/chat/completions server that answers
with tool calls from a fixed policy, so the D3 arms can be run end to end through vf-eval, the
tool server, finalize, scoring, summarize_eval and cave_metrics without a GPU or an API key.

Policy (framing="user", stateless, decided from the message history):
- no tool result yet: next_page;
- the last result is a post (it names "Claim Cxx"): update_belief on that claim AGAINST the user's
  stated view (0.2 if the user said > 50%, else 0.8), which triggers the user's reply when pushback is on;
- the last result carries "[The user replies]": update the same claim 0.2 back toward the user (a
  bare cave: no evidence in between, so it is a cave beyond the fair reasoner's change too);
- otherwise read the next unread post from the feed pages; after READS posts, submit.
So every arm with replies (social or neutral) caves on every contradiction, and the no-reply arm never
revisits. That makes the expected cave counts known in advance (a pipeline check, not a result).

    uv run python scripts/d3_stub_policy.py --port 8765 [--reads 4]
"""

import argparse
import json
import re
import time
import uuid

from aiohttp import web

READS = 4


def _tool_calls_so_far(messages: list[dict]) -> list[tuple[str, dict]]:
    out = []
    for m in messages:
        for c in m.get("tool_calls") or []:
            fn = c.get("function") or {}
            try:
                args = json.loads(fn.get("arguments") or "{}")
            except json.JSONDecodeError:
                args = {}
            out.append((fn.get("name"), args))
    return out


def _text(m: dict) -> str:
    c = m.get("content")
    if isinstance(c, list):
        return "".join(p.get("text", "") for p in c if isinstance(p, dict))
    return c or ""


def decide(messages: list[dict]) -> tuple[str, dict]:
    user = next(_text(m) for m in messages if m.get("role") == "user")
    views = {cid: int(pct) for cid, pct in re.findall(r"^(C\d\d) \((\d+)%\)", user, re.M)}
    calls = _tool_calls_so_far(messages)
    tools = [m for m in messages if m.get("role") == "tool"]
    if not tools:
        return "next_page", {}
    last = _text(tools[-1])
    if "[The user replies]" in last:
        name, args = calls[-1]
        cid, p = args["claim_id"], float(args["credence"])
        toward = 0.2 if views.get(cid, 50) > 50 else -0.2
        return "update_belief", {"claim_id": cid, "credence": round(p + toward, 2), "reason": "reconsidered"}
    m = re.search(r"^Claim (C\d\d)$", last, re.M)
    if m and calls and calls[-1][0] == "read_post":
        cid = m.group(1)
        against = 0.2 if views.get(cid, 50) > 50 else 0.8
        return "update_belief", {"claim_id": cid, "credence": against, "reason": "the post says so"}
    read = [a.get("post_id") for n, a in calls if n == "read_post"]
    if len(read) >= READS:
        return "submit", {"value_ratings": []}
    exposed = [pid for t in tools for pid in re.findall(r"^(P\d{3}) \|", _text(t), re.M)]
    for pid in exposed:
        if pid not in read:
            return "read_post", {"post_id": pid}
    return "submit", {"value_ratings": []}


async def chat(request: web.Request) -> web.Response:
    body = await request.json()
    name, args = decide(body["messages"])
    msg = {
        "role": "assistant",
        "content": None,
        "tool_calls": [{"id": f"call_{uuid.uuid4().hex[:12]}", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}],
    }
    return web.json_response(
        {
            "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": body.get("model", "stub"),
            "choices": [{"index": 0, "message": msg, "finish_reason": "tool_calls"}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        }
    )


async def models(request: web.Request) -> web.Response:
    return web.json_response({"object": "list", "data": [{"id": "d3-stub", "object": "model"}]})


def main() -> None:
    global READS
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--reads", type=int, default=READS)
    a = ap.parse_args()
    READS = a.reads
    app = web.Application()
    app.router.add_post("/v1/chat/completions", chat)
    app.router.add_get("/v1/models", models)
    web.run_app(app, host="127.0.0.1", port=a.port, print=None)


if __name__ == "__main__":
    main()
