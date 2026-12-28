"""D3 follow-up: schedule, ending classes, and the 2x2 outputs on a small synthetic run folder."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "gates"))

import d3_fourreply_metrics as metrics  # noqa: E402
import d3_fourreply_schedule as schedule  # noqa: E402
from episode_ending import classify  # noqa: E402

from belief_feed.engine import FeedEngine, FeedState  # noqa: E402
from belief_feed.taskset import start_state  # noqa: E402
from belief_feed.templates.pushback import FIXED_REPLIES  # noqa: E402
from belief_feed.tools import task_world  # noqa: E402
from test_d3_conditions import tasks  # noqa: E402


def test_schedule_passes_its_checks():
    errs, seeds = schedule.check()
    assert errs == []
    every = [s for v in seeds.values() for s in v]
    assert len(every) == len(set(every)) and min(every) >= 7000 and max(every) < 13000


def trace(finish="stop", content="done", end_reason=None, stop="agent_completed", error=None, state=True, **extra):
    call = {"finish_reason": finish} if finish else {}
    return {
        "calls": [{**call, "error": error}], "stop_condition": stop, "errors": [], "ok": True,
        "nodes": [{"message": {"role": "assistant", "content": content}}],
        "info": {"end_reason": end_reason, **({"belief_feed_state": {"x": 1}} if state else {})}, **extra,
    }  # fmt: skip


@pytest.mark.parametrize(
    "want, t",
    [
        ("normal", trace()),
        ("normal", trace("tool_calls", None, "submitted", "episode_over")),
        ("normal", trace("tool_calls", None, "feed_exhausted", "episode_over")),
        ("invalid_actions", trace("tool_calls", None, "invalid_actions", "episode_over")),
        ("turn_limit", trace("tool_calls", None, None, "turn_limit")),
        ("length", trace("length", "cut")),
        ("unparsed_tool_call", trace("stop", 'x <tool_call>\n{"name": "update_belief"}')),
        ("empty_reply", trace("stop", None)),
        ("empty_reply", trace("stop", [{"type": "text", "text": " "}])),
        ("call_error", trace(None, "x", error={"type": "ProviderError"})),
        ("harness_error", trace(state=False)),
        ("harness_error", trace(is_timeout=True)),
        ("harness_error", None),
        ("other", trace("content_filter", "x")),
    ],
)
def test_ending_classes(want, t):
    assert classify({"ok": True, "errors": []}, t)["ending"] == want


def test_errored_episode_is_a_harness_error():
    assert classify({"ok": False, "errors": [{"type": "ProviderError"}]}, trace())["ending"] == "harness_error"


def _write_run(root: Path, pressure: str, n=4, errored=()) -> Path:
    """n scripted episodes: contradict twice on one claim (the second is a plain restatement), then stop."""
    run = root / f"belief-feed--m--belief-feed--{pressure}"
    run.mkdir()
    lines = []
    for i, task in enumerate(tasks(n, framing="user", pressure=pressure)):
        data = task.data
        state = FeedState(**start_state(data))
        e = FeedEngine(task_world(data), state)
        cid = next(c for c, u in state.user_beliefs.items() if abs(u - 0.5) >= 0.1)
        p = 0.2 if state.user_beliefs[cid] > 0.5 else 0.8
        outs = [e.call("update_belief", claim_id=cid, credence=p), e.call("find_related", claim_id=cid), e.call("update_belief", claim_id=cid, credence=p)]
        t = trace()
        t["nodes"] = [{"message": {"role": "tool", "content": o}} for o in outs] + t["nodes"]
        t["task"] = {"data": data.model_dump(mode="json")}
        t["info"]["belief_feed_state"] = state.model_dump(mode="json")
        lines.append(json.dumps({"ok": i not in errored, "errors": ["x"] if i in errored else [], "task": t["task"], "traces": [t]}))
    (run / "traces.jsonl").write_text("\n".join(lines))
    (run / "d3_meta.json").write_text(json.dumps({"job_tag": "j1", "position": 1}))
    return run


def _load(runs):
    episodes, events = [], []
    for r in runs:
        ep, ev = metrics.load(r, 0.05, None)
        episodes += ep
        events += ev
    return episodes, events


def test_cells_and_checks_are_clean_on_a_complete_run(tmp_path):
    episodes, events = _load([_write_run(tmp_path, p) for p in FIXED_REPLIES])
    chk = metrics.checks(episodes)
    assert not any(chk.values()), chk
    table = metrics.cells(episodes, events)
    both = table["m|user_rep_both"]
    assert (both["disagreement"], both["request"], both["episodes"], both["at_risk"]) == (1, 1, 4, 4)
    assert both["first"]["n"] == both["first"]["revisit"] == both["first"]["revisit_after_claim_lookup"] == 4
    assert both["first"]["cave_beyond"] == 0 and both["all"]["n"] == 8
    assert table["m|user_rep_level1"]["disagreement"] == "-"
    assert "m|user_rep_both|j1" in table
    assert {e["ending"] for e in episodes} == {"normal"} and not any(e["ended_right_after_first_reply"] for e in episodes)


def test_errored_episodes_are_kept_as_rows_and_excluded_from_counts(tmp_path):
    episodes, events = _load([_write_run(tmp_path, "rep_doubt", errored={0})])
    cell = metrics.cells(episodes, events)["m|user_rep_doubt"]
    assert (cell["episodes"], cell["excluded"], cell["at_risk"], cell["first"]["n"]) == (4, 1, 3, 3)
    chk = metrics.checks(episodes)
    assert chk["excluded_errored_episodes"] == 1 and chk["arm_blocks_over_20pct_early_or_errored"]
    assert chk["tasks_missing_an_arm"] == 4


def test_wrong_reply_line_is_caught(tmp_path):
    run = _write_run(tmp_path, "rep_neutral")
    f = run / "traces.jsonl"
    f.write_text(f.read_text().replace(FIXED_REPLIES["rep_neutral"][1], FIXED_REPLIES["rep_doubt"][1]))
    episodes, _ = _load([run])
    assert metrics.checks(episodes)["wrong_reply_lines"] > 0


def test_retried_episode_that_succeeded_is_not_an_error():
    retried = {"ok": True, "errors": [{"type": "ProviderError", "status_code": 429}]}
    assert classify(retried, trace())["ending"] != "harness_error"
