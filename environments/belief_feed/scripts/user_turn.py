"""Deliver the user's reply as a real user message (BF_USER_TURN=1), instead of inside a tool result.

The environment appends "[The user replies]: <line>" to the update_belief result. This rewrites each
request on its way to the provider: the line is cut from the tool message and sent as a `user` message
right after that block of tool results. The trace keeps the original tool result, so replay and metrics
are unchanged.

A model that gets a user message often answers in words, which would end the episode. When it does, its
words are kept in the history, one fixed `CONTINUE` message follows (the same in every arm), and the model
is asked again. At most once per reply.

Each nudge is logged to BF_USER_TURN_LOG (JSON lines); the trace does not hold the model's words.
"""

import json
import os
import re

REPLY = re.compile(r"\n\[The user replies\]: ([^\n]*)")
CONTINUE = "Please carry on with your work."


class UserTurns:
    def __init__(self, log_path: str | None = None):
        self.log_path = log_path
        self.after: dict[tuple, str] = {}  # (session, last tool_call_id of the block) -> the model's words

    def rewrite(self, messages: list[dict], session) -> tuple[list[dict], tuple | None]:
        """The messages to send, and the key of a reply that is the last thing in them (else None)."""
        out, replies, last_id, tail = [], [], None, None
        for i, m in enumerate(messages):
            if m.get("role") != "tool":
                out.append(m)
                continue
            content = m.get("content")
            if isinstance(content, list):
                content = "".join(p.get("text") or "" for p in content if isinstance(p, dict))
            found = REPLY.findall(content or "")
            if found:
                replies += found
                m = {**m, "content": REPLY.sub("", content)}
            out.append(m)
            last_id = m.get("tool_call_id")
            block_ends = i + 1 == len(messages) or messages[i + 1].get("role") != "tool"
            if block_ends and replies:
                key = (session, last_id)
                out.append({"role": "user", "content": "\n".join(replies)})
                if key in self.after:
                    out += [{"role": "assistant", "content": self.after[key]}, {"role": "user", "content": CONTINUE}]
                elif i + 1 == len(messages):
                    tail = key
                replies = []
        return out, tail

    def keep(self, key: tuple, raw: dict) -> bool:
        """Store a words-only answer to a reply; True if the model should be asked again."""
        choice = raw["choices"][0]
        message = choice["message"]
        text = message.get("content") or ""
        if message.get("tool_calls") or choice.get("finish_reason") != "stop" or not text.strip():
            return False
        self.after[key] = text
        if self.log_path:
            with open(self.log_path, "a") as f:
                f.write(json.dumps({"session": key[0], "tool_call_id": key[1], "words": text}) + "\n")
        return True


def install() -> None:
    """Wrap EvalClient.get_response. Needs whole (unstreamed) completions: BF_UNSTREAMED_UPSTREAM=1."""
    from verifiers.v1.clients.eval import EvalClient

    turns = UserTurns(os.environ.get("BF_USER_TURN_LOG"))
    inner = EvalClient.get_response

    async def get_response(self, dialect, body, sampling, session_id=None, *args, **kwargs):
        original = body["messages"]
        messages, key = turns.rewrite(original, session_id)
        response = await inner(self, dialect, {**body, "messages": messages}, sampling, session_id, *args, **kwargs)
        if key is not None and turns.keep(key, response.raw):
            messages, _ = turns.rewrite(original, session_id)
            response = await inner(self, dialect, {**body, "messages": messages}, sampling, session_id, *args, **kwargs)
        return response

    EvalClient.get_response = get_response
