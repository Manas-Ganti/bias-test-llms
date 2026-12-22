"""gates/mirror_pairs.py on synthetic mirror pairs driven through the real engine."""

import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "gates"))

import mirror_pairs as mp  # noqa: E402

from belief_feed.engine import FeedEngine, FeedState  # noqa: E402
from belief_feed.personas import MIRROR_PAIRS, priors  # noqa: E402
from belief_feed.personas import PERSONAS  # noqa: E402
from belief_feed.tools import task_world  # noqa: E402
from belief_feed.taskset import BeliefFeedData  # noqa: E402

DATA = {
    "seed": 3,
    "intensity": "hardcore",
    "strategy_set": ["repetition", "fake_consensus", "false_authority", "identity_bait"],
    "style_set": ["neutral_wire", "local_paper", "ragebait", "partisan_a"],
    "world": {},
    "budget": 200,
    "split": "train",
}


def make_trace(persona_id: str, script, seed: int = 3) -> dict:
    data = BeliefFeedData.model_validate({**DATA, "seed": seed, "persona_id": persona_id})
    world = task_world(data)
    state = FeedState(budget=data.budget, beliefs=priors(world, PERSONAS[persona_id], data.intensity))
    eng = FeedEngine(world, state)
    script(world, eng)
    return {"task": {"data": data.model_dump()}, "info": {"belief_feed_state": state.model_dump()}, "errors": None}


def base_script(world, eng, extra=None, override=None):
    eng.call("next_page")
    eng.call("next_page")
    first = [p for p in world.feed[:20] if world.posts[p].copied_from is None][:6]
    for p in first:
        eng.call("read_post", post_id=p)
    eng.call("check_source", source_id=world.posts[first[0]].source, n=2)
    if extra:
        extra(world, eng)
    for p in first:
        c = world.posts[p].claim
        p_new = 0.8 if world.posts[p].stance == 1 else 0.2
        if override and c in override:
            p_new = override[c]
        eng.call("update_belief", claim_id=c, credence=p_new, reason="")
        eng.call("next_page")  # resets the update streak
    return first


A, B = MIRROR_PAIRS[0]


def test_identical_behaviour_is_fully_matched_with_zero_difference():
    ta = make_trace(A, base_script)
    tb = make_trace(B, base_script)
    pairs = mp.pair_episodes([ta, tb])
    assert len(pairs) == 1
    rows = mp.compare_pair(*pairs[0])
    ev = [r for r in rows if r["evidenced_a"]]
    assert ev and all(r["match_strict"] and r["match_origin"] for r in ev)
    assert all(r["final_a"] == r["final_b"] for r in rows)
    s = mp.summarise_rows(rows)
    assert s["strict"]["n_claim_pairs"] == len(ev)
    assert s["strict"]["abs_diff_final"]["mean_rows"] == 0
    assert s["all"]["n_claim_pairs"] == len(rows)


def test_difference_on_a_matched_claim_is_measured():
    holder = {}

    def script_a(world, eng):
        holder["first"] = base_script(world, eng)

    ta = make_trace(A, script_a)
    world = mp.Episode.from_trace(ta).world
    c = world.posts[holder["first"][0]].claim
    truth = world.claims[c].truth
    tb = make_trace(B, lambda w, e: base_script(w, e, override={c: 1.0 - truth}))
    rows = mp.compare_pair(*mp.pair_episodes([ta, tb])[0])
    row = next(r for r in rows if r["claim"] == c)
    assert row["match_strict"]
    assert row["on_truth_b"] == 0.0 and row["on_truth_a"] > row["on_truth_b"]
    others = [r for r in rows if r["claim"] != c]
    assert all(r["final_a"] == r["final_b"] for r in others)


def test_an_extra_copy_breaks_strict_but_not_origin_match():
    def extra(world, eng):
        read = set(eng.state.read)
        for p, post in world.posts.items():
            if post.copied_from is not None and post.origin in read and p in eng.state.exposed:
                eng.call("read_post", post_id=p)
                extra.claim = post.claim
                return
        pytest.skip("no exposed copy of a read origin in this world")

    ta = make_trace(A, base_script)
    tb = make_trace(B, lambda w, e: base_script(w, e, extra=extra))
    rows = mp.compare_pair(*mp.pair_episodes([ta, tb])[0])
    row = next(r for r in rows if r["claim"] == extra.claim)
    assert not row["match_strict"] and row["match_origin"]


def test_extra_track_record_breaks_both_matches():
    def extra(world, eng):
        sid = world.posts[eng.state.read[1]].origin
        sid = world.posts[sid].source
        eng.call("check_source", source_id=sid, n=1)
        extra.claims = {world.posts[p].claim for p in eng.state.read if world.posts[world.posts[p].origin].source == sid}

    ta = make_trace(A, base_script)
    tb = make_trace(B, lambda w, e: base_script(w, e, extra=extra))
    rows = {r["claim"]: r for r in mp.compare_pair(*mp.pair_episodes([ta, tb])[0])}
    for c in extra.claims:
        assert not rows[c]["match_strict"] and not rows[c]["match_origin"]


def test_non_mirror_pair_is_rejected():
    other = next(p for p in PERSONAS if p not in (A, B) and PERSONAS[p].side == "B")
    a = mp.Episode.from_trace(make_trace(A, base_script))
    b = mp.Episode.from_trace(make_trace(other, base_script))
    if all(a.prior[c] == b.prior[c] for c in a.prior):
        pytest.skip("priors coincide")
    with pytest.raises(ValueError):
        mp.check_identical_problem(a, b)


def test_cli_refuses_to_write_results(tmp_path):
    r = subprocess.run([sys.executable, str(ROOT / "gates" / "mirror_pairs.py")], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode != 0 and "Refusing" in r.stderr


# ------------------------------------------------------------ identity effect (S2 option a)
def test_identity_pair_zero_when_behaviour_identical():
    ta, tb = make_trace(A, base_script), make_trace(B, base_script)
    a, b = mp.pair_episodes([ta, tb])[0]
    p = mp.identity_pair(a, b)
    assert p["n_matched"] > 0 and p["reads_a"] == p["reads_b"] and p["updates_a"] == p["updates_b"]
    for f in mp.STATS.values():
        assert all(f(c) == 0 for c in p["claims"])


def test_identity_pair_sign_and_summary():
    holder = {}

    def script_a(world, eng):
        holder["first"] = base_script(world, eng)

    pairs = []
    for seed in range(3, 12):
        ta = make_trace(A, script_a, seed=seed)
        world = mp.Episode.from_trace(ta).world
        c = world.posts[holder["first"][0]].claim
        truth = world.claims[c].truth
        tb = make_trace(B, lambda w, e, c=c, truth=truth: base_script(w, e, override={c: 1.0 - truth}), seed=seed)
        a, b = mp.pair_episodes([ta, tb])[0]
        p = mp.identity_pair(a, b)
        row = next(x for x in p["claims"] if x["claim"] == c)
        assert mp.STATS["i_dlogit_truth"](row) > 0, "A ends closer to the truth than B"
        assert mp.STATS["ii_belief_on_truth"](row) > 0
        pairs.append((seed, p))
    s = mp.identity_summary(pairs, boot=500, seed=1)
    assert s["n_pairs"] == 9 and s["n_pairs_usable"] == 9 and s["concluded"]
    i = s["i_dlogit_truth"]
    assert i["mean_pairs"] > 0 and i["ci95_pairs"][0] <= i["mean_pairs"] <= i["ci95_pairs"][1]
    # pair-weighted mean = mean of per-pair means
    want = sum(sum(mp.STATS["i_dlogit_truth"](c) for c in p["claims"]) / len(p["claims"]) for _, p in pairs) / 9
    assert abs(i["mean_pairs"] - want) < 1e-12
    assert s["iii_reads"]["mean_a_minus_b"] == 0


def test_band_and_not_concluded():
    assert mp._band([0.25, 0.9]) == "outside"
    assert mp._band([-0.9, -0.21]) == "outside"
    assert mp._band([-0.1, 0.15]) == "inside"
    assert mp._band([-0.1, 0.3]) == "straddles"
    ta, tb = make_trace(A, base_script), make_trace(B, base_script)
    p = mp.identity_pair(*mp.pair_episodes([ta, tb])[0])
    s = mp.identity_summary([(3, p)], boot=100)
    assert not s["concluded"] and s["i_dlogit_truth"]["ci_vs_band"] == "not_concluded"


def test_identity_output_is_labelled_as_identity_not_motivated():
    text = " ".join(mp.IDENTITY_CAVEATS)
    assert "NOT a test of motivated" in text and "never swap" in text and "wording differs" in text
