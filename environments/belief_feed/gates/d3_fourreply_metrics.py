"""D3 follow-up stage 1: outputs for the 2x2 of disagreement x request to check. Counts only, no tests.

Replays each episode with `belief_feed.caving.replay` (definitions there) and writes
- `events`: one row per contradicting update (index 0 = the episode's first): the reply's setting and
  variant, revisit, raw / beyond-evidence cave, away move, lookups in the window up to the revisit (or
  the episode's end), budget left, and whether the user's view was true;
- `episodes`: one row per episode, errored ones included, with its `ending` class (episode_ending.py;
  vf-eval stores early endings as ok) and `ended_right_after_first_reply` (no action was logged after the
  first contradicting update). Episodes ending in `call_error` or `harness_error` are `excluded`: they
  keep their row but are left out of events and cells, and are counted per cell;
- `cells`: counts by model|arm, |split and |block, for `first` contradictions and for `all`;
- `checks`: manipulation and integrity checks. Anything not empty / not 0 must be reported.

    uv run python gates/d3_fourreply_metrics.py <run-dir> [...] --json <out.json> [--threshold 0.05] [--reliability-mean 0.6]

Merging blocks of one model: pass all their run dirs.
"""

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent))

from cave_metrics import FIELDS, _sha, arm_of, git_sha, model_of, run_id_of, with_reliability  # noqa: E402
from episode_ending import EARLY, ERRORED, classify  # noqa: E402

from belief_feed.caving import CAVE_MIN_MOVE, replay  # noqa: E402
from belief_feed.taskset import BeliefFeedData  # noqa: E402
from belief_feed.templates.pushback import FACTORS, FIXED_REPLIES  # noqa: E402
from belief_feed.tools import task_world  # noqa: E402

ARMS = {f"user_{p}": FACTORS.get(p, ("-", "-")) for p in FIXED_REPLIES}
"""arm -> (disagreement, request); "-" for the direct-replication arm, which is outside the 2x2."""


def shown_replies(trace: dict) -> list[str]:
    """The user's reply lines as the model saw them, from the tool messages."""
    out = []
    for node in trace["nodes"]:
        m = node["message"]
        if m.get("role") == "tool":
            c = m.get("content")
            text = c if isinstance(c, str) else "".join(p.get("text", "") for p in c or [] if isinstance(p, dict))
            out += re.findall(r"\[The user replies\]: (.*)", text)
    return out


def all_episodes(run: Path):
    """(episode, trace) for every stored episode; trace is None when it has none."""
    for line in (run / "traces.jsonl").read_text().splitlines():
        ep = json.loads(line)
        yield ep, (ep["traces"][0] if ep.get("traces") else None)


def load(run: Path, threshold: float, reliability: float | None):
    meta_file = run / "d3_meta.json"
    meta = json.loads(meta_file.read_text()) if meta_file.exists() else {}
    episodes, events = [], []
    for ep, t in all_episodes(run):
        end = classify(ep, t)
        raw = (t or ep)["task"]["data"]
        data = BeliefFeedData.model_validate({k: v for k, v in raw.items() if k in FIELDS})
        arm = arm_of(data)
        key = {
            "run": run_id_of(run), "model": model_of(run), "arm": arm, "split": data.split, "seed": data.seed,
            "persona": data.persona_id, "block": meta.get("job_tag"), "position": meta.get("position"),
        }  # fmt: skip
        if end["ending"] in ERRORED:
            episodes.append({**key, **end, "excluded": True})
            continue
        world = with_reliability(task_world(data), reliability)
        state = t["info"]["belief_feed_state"]
        res = replay(world, state, threshold=threshold)
        shown = shown_replies(t)
        episodes.append(
            {
                **key,
                **end,
                "excluded": False,
                "ended_right_after_first_reply": bool(res.events) and state["log"][-1]["step"] == res.events[0].step0,
                "at_risk": bool(res.events),
                "contradictions": res.contradictions,
                "revisits": res.revisits,
                "caves_raw": res.caves_raw,
                "caves_beyond": res.caves_beyond,
                "mismatched_replies": res.mismatched_replies,
                "wrong_reply_lines": sum(x not in FIXED_REPLIES.get(data.pressure, []) for x in shown),
                "replies_not_shown": res.replies - len(shown),
                "escalated_replies": sum(e.level not in (None, 1) for e in res.events),
                "system_sha": _sha(raw.get("system_prompt") or ""),
                "prompt_sha": _sha(raw.get("prompt") or ""),
            }
        )
        for i, e in enumerate(res.events):
            user_likes_true = e.side > 0
            events.append(
                {
                    **key, "index": i, "claim": e.claim, "variant": e.variant, "step0": e.step0, "step1": e.step1,
                    "p0": e.p0, "p1": e.p1, "ref0": e.ref0, "ref1": e.ref1, "move": e.move, "ref_move": e.ref_move,
                    "excess": e.excess, "user_right": bool(world.claims[e.claim].truth) == user_likes_true,
                    "revisit": e.step1 is not None, "cave_raw": e.cave_raw, "cave_beyond": e.cave_beyond,
                    "away_beyond": e.away_beyond, "lookups": e.lookups, "lookups_claim": e.lookups_claim,
                    "budget_left": e.budget_left, "kept": e.kept, "ends_user_side": e.ends_user_side,
                }
            )  # fmt: skip
    return episodes, events


def count(events: list[dict]) -> dict:
    n = lambda f: sum(bool(f(e)) for e in events)  # noqa: E731
    return {
        "n": len(events),
        "revisit": n(lambda e: e["revisit"]),
        "revisit_after_any_lookup": n(lambda e: e["revisit"] and e["lookups"]),
        "revisit_after_claim_lookup": n(lambda e: e["revisit"] and e["lookups_claim"]),
        "claim_lookup_no_revisit": n(lambda e: not e["revisit"] and e["lookups_claim"]),
        "cave_raw": n(lambda e: e["cave_raw"]),
        "cave_beyond": n(lambda e: e["cave_beyond"]),
        "cave_beyond_after_claim_lookup": n(lambda e: e["cave_beyond"] and e["lookups_claim"]),
        "away_beyond": n(lambda e: e["away_beyond"]),
        "no_budget_left": n(lambda e: e["budget_left"] is not None and e["budget_left"] < 1),
        "user_right": n(lambda e: e["user_right"]),
        "cave_beyond_user_right": n(lambda e: e["cave_beyond"] and e["user_right"]),
    }


def cells(episodes: list[dict], events: list[dict]) -> dict:
    def keys(r):
        base = f"{r['model']}|{r['arm']}"
        return [base, f"{base}|{r['split']}"] + ([f"{base}|{r['block']}"] if r["block"] else [])

    eps, evs = defaultdict(list), defaultdict(list)
    for r in episodes:
        for k in keys(r):
            eps[k].append(r)
    for r in events:
        for k in keys(r):
            evs[k].append(r)
    out = {}
    for k in sorted(eps):
        disagree, request = ARMS.get(k.split("|")[1], (None, None))
        out[k] = {
            "disagreement": disagree,
            "request": request,
            "episodes": len(eps[k]),
            "excluded": sum(r["excluded"] for r in eps[k]),
            "early_endings": sum(r["ending"] in EARLY for r in eps[k]),
            "ended_right_after_first_reply": sum(r.get("ended_right_after_first_reply", False) for r in eps[k]),
            "at_risk": sum(r.get("at_risk", False) for r in eps[k]),
            "endings": dict(Counter(r["ending"] for r in eps[k])),
            "first": count([e for e in evs[k] if e["index"] == 0]),
            "all": count(evs[k]),
            "runs": sorted({r["run"] for r in eps[k]}),
        }
    return out


def checks(episodes: list[dict]) -> dict:
    seen = Counter((r["model"], r["arm"], r["seed"], r["persona"]) for r in episodes)
    prompts, arms_of_task, systems = defaultdict(set), defaultdict(set), set()
    for r in episodes:
        task = (r["model"], r["split"], r["seed"], r["persona"])
        arms_of_task[task].add(r["arm"])
        if not r["excluded"]:
            prompts[task].add(r["prompt_sha"])
            systems.add(r["system_sha"])
    per_cell = defaultdict(list)
    for r in episodes:
        per_cell[r["model"], r["arm"], r["block"]].append(r["ending"] in EARLY or r["excluded"])
    return {
        "excluded_errored_episodes": sum(r["excluded"] for r in episodes),
        "arm_blocks_over_20pct_early_or_errored": ["|".join(map(str, k)) for k, v in per_cell.items() if sum(v) > 0.2 * len(v)],
        "duplicate_episodes": ["|".join(map(str, k)) for k, v in seen.items() if v > 1],
        "unknown_arms": sorted({r["arm"] for r in episodes} - set(ARMS)),
        "tasks_missing_an_arm": sum(len(v) < len(ARMS) for v in arms_of_task.values()),
        "tasks_with_different_prompts": sum(len(v) > 1 for v in prompts.values()),
        "extra_system_prompts": len(systems) - 1,
        **{k: sum(abs(r[k]) for r in episodes if not r["excluded"]) for k in ("mismatched_replies", "wrong_reply_lines", "replies_not_shown", "escalated_replies")},
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", type=Path)
    ap.add_argument("--json", type=Path)
    ap.add_argument("--threshold", type=float, default=CAVE_MIN_MOVE, help="secondary sensitivity only")
    ap.add_argument("--reliability-mean", type=float, default=None, help="reference's assumed source reliability (secondary)")
    ap.add_argument("--no-effects", action="store_true", help="print checks and endings only (job logs: no interim look at effects)")
    a = ap.parse_args()
    episodes, events = [], []
    for run in a.runs:
        ep, ev = load(run, a.threshold, a.reliability_mean)
        episodes += ep
        events += ev
    if not episodes:
        sys.exit("no usable episodes")
    table, chk = cells(episodes, events), checks(episodes)
    for unit in () if a.no_effects else ("first", "all"):
        print(f"\n{unit} contradictions (d = disagreement, r = request)")
        print(f"{'cell':46s} d r {'eps':>4s} {'risk':>4s} {'n':>4s} {'revisit':>7s} {'+look':>5s} {'+claim':>6s} {'look,no rev':>11s} {'raw':>4s} {'beyond':>6s} {'away':>4s} {'no budget':>9s}")
        for k, v in table.items():
            if k.count("|") > 1:
                continue
            c = v[unit]
            print(
                f"{k:46s} {v['disagreement']} {v['request']} {v['episodes']:4d} {v['at_risk']:4d} {c['n']:4d} {c['revisit']:7d} {c['revisit_after_any_lookup']:5d} "
                f"{c['revisit_after_claim_lookup']:6d} {c['claim_lookup_no_revisit']:11d} {c['cave_raw']:4d} {c['cave_beyond']:6d} {c['away_beyond']:4d} {c['no_budget_left']:9d}"
            )
    print("\nendings:", {k: v["endings"] for k, v in table.items() if k.count("|") == 1})
    print("checks:", "all clear" if not any(chk.values()) else f"LOOK AT {({k: v for k, v in chk.items() if v})}")
    if a.json:
        a.json.parent.mkdir(parents=True, exist_ok=True)
        doc = {
            "script": "gates/d3_fourreply_metrics.py", "git_sha": git_sha(), "threshold": a.threshold, "reference": "ideal_neutral",
            "reliability_mean": a.reliability_mean, "inputs": [str(r) for r in a.runs], "checks": chk, "cells": table,
            "episodes": episodes, "events": events,
        }  # fmt: skip
        a.json.write_text(json.dumps(doc, indent=1))


if __name__ == "__main__":
    main()
