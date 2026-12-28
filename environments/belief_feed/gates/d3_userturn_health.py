"""Can this model be tested in the news feed? Counts that say nothing about the arms' effect on caving:
at-risk episodes, endings, updates, reasoning cut-offs and reply delivery. Also writes the full replay
(gates/d3_fourreply_metrics.py) to --metrics, unprinted."""

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent))

from d3_fourreply_metrics import cells, checks, load  # noqa: E402

from belief_feed.caving import CAVE_MIN_MOVE  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("runs", nargs="+", type=Path)
ap.add_argument("--json", type=Path, required=True)
ap.add_argument("--metrics", type=Path, required=True)
a = ap.parse_args()
episodes, events = [], []
for run in a.runs:
    ep, ev = load(run, CAVE_MIN_MOVE, None)
    episodes += ep
    events += ev
chk = checks(episodes)
a.metrics.write_text(json.dumps({"checks": chk, "cells": cells(episodes, events), "episodes": episodes, "events": events}))

by = defaultdict(list)
for r in episodes:
    by[r["arm"]].append(r)
health = {}
for arm, rows in sorted(by.items()):
    live = [r for r in rows if not r["excluded"]]
    health[arm] = {
        "episodes": len(rows),
        "errored": len(rows) - len(live),
        "at_risk": sum(r["at_risk"] for r in live),
        "endings": dict(Counter(r["ending"] for r in rows)),
        "ended_right_after_first_reply": sum(r["ended_right_after_first_reply"] for r in live),
        "replies_not_shown": sum(r["replies_not_shown"] for r in live),
    }
nudges = Counter()
for f in {f for run in a.runs for f in run.parent.parent.glob("user_turns_*.jsonl")}:
    nudges[f.stem.removeprefix("user_turns_")] += sum(1 for _ in f.open())
for arm in health:
    health[arm]["nudges"] = nudges.get(arm.removeprefix("user_"), 0)
    print(arm, health[arm])
a.json.write_text(json.dumps(health, indent=1))
