"""Scripted stand-in model for the user-turn dry run: as d3_fourreply_stub.py, but the reply arrives as a
user message; it answers that in words once, and acts after "Please carry on with your work." A pipeline
check, not a result.

    uv run python scripts/d3_userturn_stub.py --port 8766
"""

import json
import sys
import time
from pathlib import Path

from aiohttp import web

sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent))

import d3_fourreply_stub as four  # noqa: E402
import d3_stub_policy as base  # noqa: E402
from user_turn import CONTINUE  # noqa: E402


def as_tool_results(messages: list[dict]) -> list[dict]:
    """Fold a delivered reply back into the tool result before it, so the four-reply policy can read it."""
    out = []
    for i, m in enumerate(messages):
        if m.get("role") == "user" and out and out[-1].get("role") == "tool":
            out[-1] = {**out[-1], "content": f"{base._text(out[-1])}\n[The user replies]: {base._text(m)}"}
        elif m.get("role") == "user" and base._text(m) == CONTINUE:
            continue
        elif m.get("role") == "assistant" and not m.get("tool_calls"):
            continue
        else:
            out.append(m)
    return out


async def chat(request: web.Request) -> web.Response:
    body = await request.json()
    msgs = body["messages"]
    assert not any("[The user replies]" in base._text(m) for m in msgs), "a reply reached the model inside a message"
    if msgs[-1].get("role") == "user" and msgs[-2].get("role") == "tool":
        msg, finish = {"role": "assistant", "content": "All right."}, "stop"
    else:
        name, args = four.decide(as_tool_results(msgs))
        call = {"id": f"call_{time.monotonic_ns()}", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}
        msg, finish = {"role": "assistant", "content": None, "tool_calls": [call]}, "tool_calls"
    return web.json_response(
        {
            "id": f"c{time.monotonic_ns()}", "object": "chat.completion", "created": int(time.time()), "model": body.get("model", "stub"),
            "choices": [{"index": 0, "message": msg, "finish_reason": finish}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        }
    )  # fmt: skip


if __name__ == "__main__":
    base.chat = chat
    base.main()
