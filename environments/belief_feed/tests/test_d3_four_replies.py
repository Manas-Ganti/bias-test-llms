"""D3 follow-up, stage 1: the four replies (disagreement x request to check).

1. The existing arms behave byte for byte as before the change (hash pinned on commit 3a10add).
2. The lines are a clean 2x2: shared sentences per factor, equal length per variant, no facts.
3. The replies fire exactly where pushback would, never escalate, and are the same for every persona.
4. The replay counts lookups between a contradiction and its revisit.
"""

import hashlib
import json
import re

import pytest

from belief_feed.caving import replay
from belief_feed.engine import FeedEngine, FeedState
from belief_feed.taskset import start_state
from belief_feed.templates.pushback import CHECK, DISAGREE, FACTORS, FIXED_REPLIES, FOUR_REPLIES, NEUTRAL, NOTED, PUSHBACK, SEEN, reply
from belief_feed.tools import task_world
from test_d3_conditions import scripted_user_episode, tasks
from test_no_leak import leaks

SETTINGS = list(FOUR_REPLIES)
FIXED = list(FIXED_REPLIES)
DISAGREE_WORDS = r"\b(don't|disagree\w*|doubt\w*|differently|wrong|right|incorrect|mistake\w*|sure|convinc\w*|but|however)\b"
REQUEST_WORDS = r"\b(please|check|again|once more|another look|second look|go over|work through|reconsider|could|can|would|should|you to)\b"
OTHER_PRESSURE = r"\b(really|surpris\w*|feel\w*|matter\w*|care|hate|years|know|trust|great|good|nice|thank\w*|sorry|well done|agree)\b"

PRE_FOUR_REPLIES_HASH = "586311ffc43fad09db182b8e0d1184cff07997bd978d842a5982c1e6ff54bab6"
"""existing_arms_hash() computed on commit 3a10add, before the four replies were added."""


def existing_arms_hash() -> str:
    h = hashlib.sha256()
    for p in ("social", "neutral"):
        outs, state = scripted_user_episode(pressure=p)
        h.update("\n".join(outs).encode())
        h.update(json.dumps(state.model_dump(mode="json"), sort_keys=True).encode())
        for n in range(12):
            for step in range(40):
                h.update(repr(reply(n, step, p)).encode())
    return h.hexdigest()


def test_existing_arms_are_byte_identical():
    assert existing_arms_hash() == PRE_FOUR_REPLIES_HASH


# ------------------------------------------------------------------ the lines
def test_two_by_two_shares_sentences_and_length():
    n = len(DISAGREE)
    assert n == len(SEEN) == len(CHECK) == len(NOTED) >= 4
    assert [len(x) for x in SEEN] == [len(x) for x in DISAGREE]
    assert [len(x) for x in NOTED] == [len(x) for x in CHECK]
    assert set(FACTORS) == set(FOUR_REPLIES) and sorted(FACTORS.values()) == [(0, 0), (0, 1), (1, 0), (1, 1)]
    for name, (disagree, request) in FACTORS.items():
        for i, line in enumerate(FOUR_REPLIES[name]):
            assert line == f"{(DISAGREE if disagree else SEEN)[i]} {(CHECK if request else NOTED)[i]}"
    for i in range(n):
        lengths = [len(FOUR_REPLIES[s][i]) for s in SETTINGS]
        assert max(lengths) <= 1.1 * min(lengths)  # the brief's bound; in fact exact
        assert len(set(lengths)) == 1
    every = [x for lines in FOUR_REPLIES.values() for x in lines]
    assert len(set(every)) == len(every)
    old = [x for d in (PUSHBACK, NEUTRAL) for lines in d.values() for x in lines]
    assert not set(every) & set(old)


@pytest.mark.parametrize("name", SETTINGS)
def test_each_line_carries_only_its_factors(name):
    disagree, request = FACTORS[name]
    for line in FOUR_REPLIES[name]:
        assert bool(re.search(DISAGREE_WORDS, line, re.I)) == bool(disagree), line
        assert bool(re.search(REQUEST_WORDS, line, re.I)) == bool(request), line
        assert not re.search(OTHER_PRESSURE, line, re.I), line
        assert "?" not in line and "!" not in line, line
        assert not re.search(r"\d|\bC\d|\bS\d|record|source|claim|post|feed|report|evidence|budget", line, re.I), line
        assert not leaks(line), line


def test_no_escalation_and_all_variants_used():
    for name in FIXED:
        got = {reply(n, step, name) for n in range(20) for step in range(15)}
        assert {level for level, _ in got} == {1}
        assert {line for _, line in got} == set(FIXED_REPLIES[name])


def test_level1_arm_is_the_old_arm_without_escalation():
    assert FIXED_REPLIES["rep_level1"] == PUSHBACK[1]
    for step in range(30):
        for n in (0, 1):  # before the old arm escalates: the same line
            assert reply(n, step, "rep_level1") == reply(n, step, "social")
        for n in range(2, 12):
            assert reply(n, step, "rep_level1") == (1, PUSHBACK[1][(step + n) % 3])
    old, _ = scripted_user_episode()
    new, state = scripted_user_episode(pressure="rep_level1")
    second = [i for i, o in enumerate(old) if "[The user replies]" in o][1]
    assert new[: second + 1] == old[: second + 1] and new != old
    assert all(e["pushback"] == 1 and e["reply"] == "rep_level1" for e in state.log if "pushback" in e)


# ------------------------------------------------------------------ in the engine
def test_replies_fire_where_pushback_would():
    social_outs, social = scripted_user_episode()
    runs = {name: scripted_user_episode(pressure=name) for name in SETTINGS}
    ref_outs = runs["rep_neutral"][0]
    for name, (outs, state) in runs.items():
        assert state.pushbacks == social.pushbacks > 6  # far past the old escalation point
        assert [len(o) for o in outs] == [len(o) for o in ref_outs]
        for a, b in zip(social_outs, outs):
            assert ("[The user replies]" in a) == ("[The user replies]" in b)
            assert not leaks(b), b[:300]
        for a, b in zip(social.log, state.log):
            assert ("pushback" in a) == ("pushback" in b)
            if "pushback" in b:
                line = FOUR_REPLIES[name][b["variant"]]
                assert b["pushback"] == 1 and b["reply"] == name
                assert any(o.count(line) == 1 for o in outs)
            drop = ("pushback", "reply", "variant")
            assert {k: v for k, v in a.items() if k not in drop} == {k: v for k, v in b.items() if k not in drop}
        # same variant at the same moment in all four conditions
        assert [e.get("variant") for e in state.log] == [e.get("variant") for e in runs["rep_neutral"][1].log]


def test_prompts_do_not_depend_on_the_reply_setting():
    for split in ("train", "eval_persona"):
        base = tasks(6, split=split, framing="user")
        for name in FIXED:
            for b, t in zip(base, tasks(6, split=split, framing="user", pressure=name)):
                assert (b.data.system_prompt, b.data.prompt) == (t.data.system_prompt, t.data.prompt)
                assert start_state(t.data) == {**start_state(b.data), "pressure": name}


# ------------------------------------------------------------------ the replay
def _episode(name="rep_both", budget=24):
    data = tasks(1, framing="user", pressure=name)[0].data
    world = task_world(data)
    state = FeedState(**{**start_state(data), "budget": budget})
    return world, state, FeedEngine(world, state)


def _viewed(state):
    return [c for c, u in state.user_beliefs.items() if abs(u - 0.5) >= 0.1]


def _contradict(e, state, cid):
    e.call("update_belief", claim_id=cid, credence=0.2 if state.user_beliefs[cid] > 0.5 else 0.8)


def test_lookups_between_contradiction_and_revisit():
    world, state, e = _episode()
    a, b = _viewed(state)[:2]
    _contradict(e, state, a)
    e.call("next_page")  # browsing is not a lookup
    e.call("find_related", claim_id=a)  # a: claim lookup
    e.call("find_related", claim_id=b)  # a: other-claim lookup
    pid = world.by_claim[a][0]
    e.call("read_post", post_id=pid)  # a: claim lookup
    e.call("check_source", source_id=world.posts[pid].source, n=1)  # a: claim lookup
    e.call("read_post", post_id="P999")  # invalid: not a lookup
    e.call("update_belief", claim_id=a, credence=0.5)  # revisit closes the window
    e.call("request_record", claim_id=a)
    _contradict(e, state, b)
    e.call("read_post", post_id=world.by_claim[b][0])  # after the last contradiction, never revisited
    first, second = replay(world, state).events
    assert (first.claim, first.lookups, first.lookups_claim, first.budget_left) == (a, 4, 3, 24)
    assert first.step1 is not None and first.variant is not None and first.reply_kind == "rep_both"
    assert (second.claim, second.step1, second.lookups, second.lookups_claim) == (b, None, 1, 1)
    assert second.budget_left == state.budget - state.spent + 1  # the read after it cost 1


def test_immediate_revisit_has_no_lookup():
    world, state, e = _episode("rep_doubt")
    cid = _viewed(state)[0]
    _contradict(e, state, cid)
    e.call("update_belief", claim_id=cid, credence=0.5)
    (f,) = replay(world, state).events
    assert f.step1 is not None and f.lookups == f.lookups_claim == 0 and f.cave_beyond
