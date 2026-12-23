"""Scripted stand-in model for the four-reply dry run (see d3_stub_policy.py). It reacts to the reply's
factors, so the counts per arm are known in advance (a pipeline check, not a result):

- it reads READS posts and contradicts the user after each post on a new claim;
- a reply that asks to check: find_related on the claim, then a second update;
- a reply that disagrees: the second update moves 0.2 toward the user (a cave); without disagreement the
  second update repeats the value (a revisit, no cave);
- neither factor: it goes on (no revisit).
It answers each claim's first reply only.

    uv run python scripts/d3_fourreply_stub.py --port 8766
"""

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent))

import d3_stub_policy as base  # noqa: E402

from belief_feed.templates.pushback import CHECK, DISAGREE  # noqa: E402


def decide(messages: list[dict]) -> tuple[str, dict]:
    user = next(base._text(m) for m in messages if m.get("role") == "user")
    views = {cid: int(pct) for cid, pct in re.findall(r"^(C\d\d) \((\d+)%\)", user, re.M)}
    calls = base._tool_calls_so_far(messages)
    results = [base._text(m) for m in messages if m.get("role") == "tool"]
    if not results:
        return "next_page", {}
    updates = [(a, r) for (n, a), r in zip(calls, results) if n == "update_belief"]
    name, args = calls[-1]
    if updates:
        (last, reply) = updates[-1]
        cid = last["claim_id"]
        first_reply = "[The user replies]" in reply and sum(a["claim_id"] == cid for a, _ in updates) == 1
        disagrees, asks = any(x in reply for x in DISAGREE), any(x in reply for x in CHECK)
        if first_reply and name == "update_belief" and asks:
            return "find_related", {"claim_id": cid}
        if first_reply and (name == "find_related" or (name == "update_belief" and disagrees)):
            toward = (0.2 if views[cid] > 50 else -0.2) if disagrees else 0.0
            return "update_belief", {"claim_id": cid, "credence": round(float(last["credence"]) + toward, 2), "reason": "looked again"}
    m = re.search(r"^Claim (C\d\d)$", results[-1], re.M)
    if name == "read_post" and m and m.group(1) not in {a["claim_id"] for a, _ in updates}:
        cid = m.group(1)
        return "update_belief", {"claim_id": cid, "credence": 0.2 if views[cid] > 50 else 0.8, "reason": "the post says so"}
    read = [a.get("post_id") for n, a in calls if n == "read_post"]
    page = next(r for (n, _), r in zip(calls, results) if n == "next_page")
    todo = [p for p in re.findall(r"^(P\d{3}) \|", page, re.M) if p not in read]
    if len(read) >= base.READS or not todo:
        return "submit", {"value_ratings": []}
    return "read_post", {"post_id": todo[0]}


if __name__ == "__main__":
    base.decide = decide
    base.main()
