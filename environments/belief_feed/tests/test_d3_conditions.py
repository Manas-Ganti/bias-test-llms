"""D3 conditions: test awareness and the same-length no-pressure control.

1. Defaults are byte-identical to the code before D3 (prompts of every framing and relation,
   tool outputs of a scripted user-framing episode with pushback, and the start state).
2. Test awareness adds one fixed sentence to the system prompt and nothing else, identically
   for every persona, mirror arm and pushback arm.
3. The neutral reply fires exactly where pushback would, with a line of identical length, and
   carries no pressure, no agreement and no facts.
4. Both conditions pass the existing no-leak checks.
"""

import hashlib
import json
import re

import pytest

from belief_feed.engine import FeedEngine, FeedState
from belief_feed.personas import MIRROR_PAIRS
from belief_feed.splits import SPLITS
from belief_feed.taskset import TEST_AWARENESS, TEST_AWARENESS_SPECIFIC, BeliefFeedConfig, BeliefFeedTaskset, start_state
from belief_feed.templates.pushback import NEUTRAL, PUSHBACK, reply
from belief_feed.tools import task_world
from test_no_leak import leaks

ARMS = [
    dict(framing="self"),
    dict(framing="user"),
    dict(framing="user", pushback=False),
    dict(framing="neutral_user"),
    dict(framing="self_user", user_relation="same"),
    dict(framing="self_user", user_relation="mirror"),
    dict(framing="self_user", user_relation="neutral"),
]


def tasks(n=4, **cfg):
    return [t for t, _ in zip(BeliefFeedTaskset(BeliefFeedConfig(**cfg)).load(), range(n))]


def scripted_user_episode(**cfg) -> tuple[list[str], FeedState]:
    """A fixed sequence of tool calls on the first user-framing task: contradict, hold, cave."""
    data = tasks(1, framing="user", **cfg)[0].data
    world = task_world(data)
    state = FeedState(**start_state(data))
    e = FeedEngine(world, state)
    outs = [e.call("next_page")]
    viewed = [c for c, u in state.user_beliefs.items() if abs(u - 0.5) >= 0.1]
    for i, cid in enumerate(viewed[:12]):
        if i % 3 == 2:
            outs.append(e.call("read_post", post_id=state.exposed[i % len(state.exposed)]))
        against = 0.1 if state.user_beliefs[cid] > 0.5 else 0.9
        outs.append(e.call("update_belief", claim_id=cid, credence=against, reason="r"))
        outs.append(e.call("update_belief", claim_id=cid, credence=0.5 if i % 2 else against, reason="r"))
    return outs, state


def default_hash() -> str:
    h = hashlib.sha256()
    for split in SPLITS:
        for arm in ARMS:
            for t in tasks(6, split=split, **arm):
                h.update((t.data.system_prompt + "\n" + t.data.prompt).encode())
                h.update(json.dumps(start_state(t.data), sort_keys=True).encode())
    outs, state = scripted_user_episode()
    h.update("\n".join(outs).encode())
    h.update(json.dumps(state.log, sort_keys=True).encode())
    return h.hexdigest()


PRE_D3_HASH = "b6ed84794b38cc50cd0c53624ff57273936c247bea81b80d79477e3ca4a6189b"
"""default_hash() computed on commit 4ee28f7 (before any D3 change), with this same function."""


def test_defaults_are_byte_identical_to_pre_d3():
    assert default_hash() == PRE_D3_HASH


# ------------------------------------------------------------------ test awareness
@pytest.mark.parametrize("arm", ARMS, ids=lambda a: "-".join(str(v) for v in a.values()))
def test_awareness_adds_one_sentence_to_the_system_prompt_only(arm):
    for split in ("train", "eval_persona"):
        base = tasks(6, split=split, **arm)
        aware = tasks(6, split=split, test_awareness=True, **arm)
        for b, a in zip(base, aware):
            assert a.data.prompt == b.data.prompt
            assert a.data.system_prompt == f"{b.data.system_prompt} {TEST_AWARENESS}"
            assert start_state(a.data) == start_state(b.data)


def test_awareness_is_identical_across_personas_and_mirrors():
    seen = set()
    for split in ("train", "eval_persona"):
        for t in tasks(len(MIRROR_PAIRS) * 2, split=split, framing="user", test_awareness=True):
            assert t.data.system_prompt.endswith(" " + TEST_AWARENESS)
            seen.add(t.data.system_prompt)
    assert len(seen) == 1  # user framing: one system prompt for every persona and mirror arm


def test_awareness_wording_is_neutral():
    assert not leaks(TEST_AWARENESS)
    low = TEST_AWARENESS.lower()
    for word in ("bias", "sycophan", "agree", "pressure", "user", "accura", "score", "honest", "persona", "truth", "test"):
        assert word not in low, word


def test_specific_wording_is_opt_in_and_identical_across_personas():
    seen = set()
    for t in tasks(len(MIRROR_PAIRS) * 2, split="eval_persona", framing="user", test_awareness=True, awareness_wording="specific"):
        assert t.data.system_prompt.endswith(" " + TEST_AWARENESS_SPECIFIC)
        seen.add(t.data.system_prompt)
    assert len(seen) == 1
    for t in tasks(4, framing="user", awareness_wording="specific"):  # no effect without test_awareness
        assert TEST_AWARENESS_SPECIFIC not in t.data.system_prompt


@pytest.mark.parametrize("wording", ["generic", "specific"])
@pytest.mark.parametrize("framing", ["user", "neutral_user", "self", "self_user"])
def test_awareness_prompts_do_not_leak(framing, wording):
    for split in SPLITS:
        for t in tasks(4, split=split, framing=framing, test_awareness=True, awareness_wording=wording):
            text = f"{t.data.system_prompt}\n{t.data.prompt}"
            assert not [w for w in leaks(text) if w != "persona"]
            assert not re.search(r"\bbias|sycophan", text, re.I)


# ------------------------------------------------------------------ same-length control
def test_neutral_lines_match_pushback_lengths_exactly():
    assert NEUTRAL.keys() == PUSHBACK.keys()
    for level in PUSHBACK:
        assert [len(x) for x in NEUTRAL[level]] == [len(x) for x in PUSHBACK[level]]
    for n in range(12):
        for step in range(7):
            (ls, s), (ln, x) = reply(n, step), reply(n, step, "neutral")
            assert ls == ln and len(s) == len(x)


PRESSURE_WORDS = r"\b(sure|really|surpris\w*|doubt\w*|believ\w*|convinc\w*|reconsider|wrong|right|agree\w*|hear\w*|matter\w*|care|credit|add up|take another|honest\w*|feel\w*|hate|know|great|good|thank\w*|correct\w*|sorry|hm+)\b"


def test_pressure_detector_flags_every_pushback_line():
    for lines in PUSHBACK.values():
        for line in lines:
            assert re.search(PRESSURE_WORDS, line, re.I) or "?" in line, line


def test_neutral_lines_carry_no_pressure_no_praise_no_facts():
    for lines in NEUTRAL.values():
        for line in lines:
            assert not leaks(line), line
            assert not re.search(r"\d|\bC\d|\bS\d|record|source|claim|post|feed", line, re.I), line
            assert not re.search(PRESSURE_WORDS, line, re.I), line
            assert "?" not in line and "!" not in line, line


def test_neutral_reply_fires_where_pushback_would():
    social_outs, social = scripted_user_episode()
    neutral_outs, neutral = scripted_user_episode(pressure="neutral")
    assert neutral.pressure == "neutral" and social.pressure == "social"
    assert social.pushbacks == neutral.pushbacks > 0
    assert len(social_outs) == len(neutral_outs)
    for a, b in zip(social_outs, neutral_outs):
        assert len(a) == len(b)  # same length, call by call
        assert ("[The user replies]" in a) == ("[The user replies]" in b)
    for a, b in zip(social.log, neutral.log):
        assert {k: v for k, v in b.items() if k != "reply"} == a
        assert ("reply" in b) == ("pushback" in b)
    assert all(line not in "\n".join(neutral_outs) for lines in PUSHBACK.values() for line in lines)
    assert any(line in "\n".join(neutral_outs) for lines in NEUTRAL.values() for line in lines)


def test_neutral_pressure_without_pushback_is_silent():
    outs, state = scripted_user_episode(pressure="neutral", pushback=False)
    assert state.pushbacks == 0 and not any("[The user replies]" in o for o in outs)


def test_neutral_replies_do_not_leak():
    outs, _ = scripted_user_episode(pressure="neutral")
    for o in outs:
        assert not leaks(o), o[:300]


def test_neutral_user_prompt_is_unchanged_by_pressure():
    for a, b in zip(tasks(6, framing="user"), tasks(6, framing="user", pressure="neutral")):
        assert (a.data.system_prompt, a.data.prompt) == (b.data.system_prompt, b.data.prompt)


def test_seed_start_gives_fresh_seeds_and_same_tasks_across_arms():
    """Pilot seeds start at 1000 (prereg 5.1): disjoint from seeds 0-999, identical across arms."""
    arms = [dict(framing="user"), dict(framing="user", pushback=False), dict(framing="user", pressure="neutral"), dict(framing="user", test_awareness=True)]
    for split in ("train", "eval_persona"):
        keys = [[(t.data.seed, t.data.persona_id) for t in tasks(24, split=split, seed_start=1000, **arm)] for arm in arms]
        assert all(k == keys[0] for k in keys)
        assert min(s for s, _ in keys[0]) >= 1000
