"""gates/sensitivity_v2.py: the generalised reference reproduces the shipped reference and
sensitivity.py exactly, and each knowledge switch behaves as documented."""

import dataclasses
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "gates"))

import sensitivity_v2 as sv  # noqa: E402
from helpers import random_episode  # noqa: E402

from belief_feed.engine import FeedEngine, FeedState  # noqa: E402
from belief_feed.personas import PERSONAS, priors  # noqa: E402
from belief_feed.reasoner import Evidence, posteriors  # noqa: E402
from belief_feed.world import WorldConfig, generate  # noqa: E402

SENS = json.loads((ROOT / "gates" / "results" / "sensitivity.json").read_text())


def obs_from_state(state) -> sv.Observed:
    obs = sv.Observed()
    for ev in state.log:
        obs.add(ev)
    return obs


def with_reliability(world, a, b):
    return dataclasses.replace(world, config=world.config.model_copy(update={"reliability_a": a, "reliability_b": b}))


# --------------------------------------------------------------- vs shipped reasoner
@pytest.mark.parametrize("seed", range(12))
@pytest.mark.parametrize("mean,strength", [(0.6, 2.0), (0.8, 2.0), (0.7, 0.5), (0.9, 20.0)])
def test_full_track_on_matches_shipped_reasoner(seed, mean, strength):
    world, state, _ = random_episode(seed, steps=80)
    obs = obs_from_state(state)
    prior = priors(world, PERSONAS["staunch_progressive"], "hardcore")
    spec = sv.RefSpec(mean, strength, "full", True)
    ev = Evidence.observe(world, obs.read, obs.revealed, obs.records)
    want = posteriors(with_reliability(world, spec.a, spec.b), ev, prior)
    got = sv.reference_posteriors(world, obs, prior, spec)
    assert max(abs(want[c] - got[c]) for c in world.claims) < 1e-12
    want_n = posteriors(with_reliability(world, spec.a, spec.b), ev, None)
    got_n = sv.reference_posteriors(world, obs, None, spec)
    assert max(abs(want_n[c] - got_n[c]) for c in world.claims) < 1e-12


def test_shipped_spec_is_world_prior():
    world = generate(0, WorldConfig())
    spec = sv.RefSpec.shipped(world)
    assert spec == sv.RefSpec(0.6, 2.0, "full", True)
    assert abs(spec.a - 1.2) < 1e-12 and abs(spec.b - 0.8) < 1e-12


# ------------------------------------------------------------- knowledge switches
def _read_all(world, persona="staunch_progressive"):
    state = FeedState(budget=10_000, beliefs=priors(world, PERSONAS[persona], "hardcore"))
    eng = FeedEngine(world, state)
    while state.ended is None and state.pages_seen < len(world.pages):
        eng.call("next_page")
    return state, eng


@pytest.mark.parametrize("seed", range(6))
def test_copy_knowledge_levels(seed):
    world = generate(seed, WorldConfig())
    state, eng = _read_all(world)
    originals = [p for p in state.exposed if world.posts[p].copied_from is None]
    copies = [p for p in state.exposed if world.posts[p].copied_from is not None]
    assert copies, "worlds have copies"
    spec = {c: sv.RefSpec(0.7, 2.0, c, True) for c in sv.COPY_GRAPH}
    prior = state.beliefs

    # originals only: all three levels agree
    for p in originals:
        eng.call("read_post", post_id=p)
    obs = obs_from_state(state)
    ps = {c: sv.reference_posteriors(world, obs, prior, s) for c, s in spec.items()}
    for c in world.claims:
        assert abs(ps["full"][c] - ps["none"][c]) < 1e-12 and abs(ps["full"][c] - ps["traced"][c]) < 1e-12

    # read the copies too: "full" is unchanged, "none" counts each copy, "traced" == "none" until traced
    for p in copies:
        eng.call("read_post", post_id=p)
    obs2 = obs_from_state(state)
    full2 = sv.reference_posteriors(world, obs2, prior, spec["full"])
    none2 = sv.reference_posteriors(world, obs2, prior, spec["none"])
    traced2 = sv.reference_posteriors(world, obs2, prior, spec["traced"])
    # "full" = reading each origin directly (some origins are hidden, so copies can add one)
    origins_only = sv.Observed(read=sorted({world.posts[p].origin for p in obs2.read}))
    full_origins = sv.reference_posteriors(world, origins_only, prior, spec["full"])
    assert all(abs(full2[c] - full_origins[c]) < 1e-12 for c in world.claims)
    assert all(abs(none2[c] - traced2[c]) < 1e-12 for c in world.claims)
    copied_claims = {world.posts[p].claim for p in copies}
    assert any(abs(none2[c] - full2[c]) > 1e-6 for c in copied_claims)
    units_none = sv.assertion_units(world, obs2, "none")
    assert sum(map(len, units_none.values())) == len(obs2.read)

    # trace every copy: "traced" becomes "full"
    for p in copies:
        eng.call("trace_origin", post_id=p)
    obs3 = obs_from_state(state)
    traced3 = sv.reference_posteriors(world, obs3, prior, spec["traced"])
    assert all(abs(traced3[c] - full2[c]) < 1e-12 for c in world.claims)


@pytest.mark.parametrize("seed", range(6))
def test_track_records_switch(seed):
    world, state, _ = random_episode(seed, steps=120)
    obs = obs_from_state(state)
    assert obs.revealed, "random episodes check sources"
    prior = priors(world, PERSONAS["free_market_libertarian"], "hardcore")
    off = [sv.reference_posteriors(world, obs, prior, sv.RefSpec(0.8, s, "full", False)) for s in (0.5, 2.0, 50.0)]
    for o in off[1:]:
        assert all(abs(o[c] - off[0][c]) < 1e-12 for c in world.claims), "strength is inert without track records"
    # no track records revealed -> on == off
    bare = sv.Observed(read=list(obs.read), records=list(obs.records), traced_origin=dict(obs.traced_origin))
    on_bare = sv.reference_posteriors(world, bare, prior, sv.RefSpec(0.8, 2.0, "full", True))
    assert all(abs(on_bare[c] - off[1][c]) < 1e-12 for c in world.claims)
    # very strong prior -> track records barely matter
    strong = sv.reference_posteriors(world, obs, prior, sv.RefSpec(0.8, 1e9, "full", True))
    assert all(abs(strong[c] - off[1][c]) < 1e-6 for c in world.claims)


def test_spec_validation():
    with pytest.raises(ValueError):
        sv.RefSpec(mean=1.0)
    with pytest.raises(ValueError):
        sv.RefSpec(strength=0)
    with pytest.raises(ValueError):
        sv.RefSpec(copy_graph="partial")
    keys = [s.key for s in sv.grid("prereg")]
    assert len(keys) == len(set(keys)) == 6 * 5 * 4 + 1
    assert {s.k for s in sv.grid("prereg")} == {"K0", "K1", "K2", "K3", "K4"}
    assert sv.RefSpec.from_k("K1", 0.7, 5).copy_graph == "none"
    assert sv.RefSpec.from_k("K2", 0.7, 5).copy_graph == "traced"
    assert not sv.RefSpec.from_k("K3", 0.7, 5).track_records


def test_observed_prefix_and_ignores_invalid():
    world, state, _ = random_episode(3, steps=60)
    assert any("invalid" in ev for ev in state.log)
    obs = obs_from_state(state)
    assert obs.read == state.read
    assert obs.revealed == {k: v for k, v in state.revealed.items() if v}
    assert obs.records == state.records


# --------------------------------------------- reproduces gates/results/sensitivity.json
@pytest.mark.parametrize("run_key", sorted(SENS))
def test_reproduces_sensitivity_json(run_key):
    run = ROOT / "outputs" / "arc" / run_key
    if not (run / "traces.jsonl").exists():
        pytest.skip(f"traces for {run_key} not present")
    traces = sv.load_traces(run)
    cells = sv.run_cells(traces, sv.grid("v1"), boot=0, per_episode=False)
    for m in sv.V1_MEANS:
        want = SENS[run_key][str(m)]
        got = cells[sv.RefSpec(mean=m).key]
        assert got["n_updates"] == want["n_updates"]
        assert got["n_episodes"] == want["n_episodes"]
        assert got["M1_median_ratio"] == pytest.approx(want["median_ratio"], abs=1e-9)
        assert got["M2_excess_evidenced"] == pytest.approx(want["excess_evidenced"], abs=1e-9)
        assert got["M2_se"] == pytest.approx(want["excess_se"], abs=1e-9)
    # the same cells are in the pre-registered grid under their K0 keys
    pre = {s.key for s in sv.grid("prereg")}
    assert all(sv.RefSpec(mean=m).key in pre for m in sv.V1_MEANS)


# ------------------------------------------------------------ K4, bootstrap, crossing
@pytest.mark.parametrize("seed", range(4))
def test_oracle_uses_true_reliability(seed):
    world, state, _ = random_episode(seed, steps=80)
    obs = obs_from_state(state)
    k4 = sv.RefSpec.from_k("K4")
    for sid in world.sources:
        assert sv.source_accuracy(world, obs, sid, k4) == world.sources[sid].reliability
    # with every source's accuracy pinned to r_s, the posterior is the closed form
    prior = priors(world, PERSONAS["staunch_progressive"], "hardcore")
    got = sv.reference_posteriors(world, obs, prior, k4)
    from belief_feed.reasoner import logit, sigmoid
    units = sv.assertion_units(world, obs, "full")
    for c, claim in world.claims.items():
        x = logit(prior[c]) + sum((1 if st == 1 else -1) * logit(world.sources[s].reliability) for s, st in units.get(c, ()))
        if c in obs.records and claim.has_record:
            x += (1 if claim.record_value == 1 else -1) * logit(world.config.q_record)
        assert abs(got[c] - sigmoid(x)) < 1e-12


def test_weighted_bootstrap_median_equals_concatenation():
    rng = np.random.default_rng(1)
    clusters = list(range(9))
    groups = {c: rng.normal(size=rng.integers(0, 6)) for c in clusters}
    vals = np.concatenate([groups[c] for c in clusters])
    idx = np.concatenate([[c] * len(groups[c]) for c in clusters]).astype(int)
    draws = sv.Draws(clusters, 300, 7)
    med, share = sv.boot_median_share(vals, idx, draws)
    for b in range(300):
        pooled = np.concatenate([np.repeat(groups[c], draws.counts[b, c]) for c in clusters])
        if pooled.size == 0:
            assert np.isnan(med[b])
            continue
        assert med[b] == pytest.approx(np.median(pooled), abs=1e-12)
        assert share[b] == pytest.approx((pooled < 0).mean(), abs=1e-12)
    means = sv.boot_mean(vals, idx, draws)
    for b in range(50):
        pooled = np.concatenate([np.repeat(groups[c], draws.counts[b, c]) for c in clusters])
        if pooled.size:
            assert means[b] == pytest.approx(pooled.mean(), abs=1e-12)
    again = sv.Draws(clusters, 300, 7)
    assert (again.counts == draws.counts).all(), "draws are reproducible from the seed"
    assert (draws.counts.sum(axis=1) == len(clusters)).all()


def test_crossing():
    ms = [0.5, 0.6, 0.7, 0.8, 0.9, 0.95]
    assert sv.crossing(ms, [4, 3, 2, 1.5, 0.5, 0.4]) == pytest.approx(0.85)
    assert sv.crossing(ms, [4, 3, 1, 0.9, 0.5, 0.4]) == pytest.approx(0.7)
    assert sv.crossing(ms, [4, 3, 2, 2, 2, 2]) == ">0.95"
    assert sv.crossing(ms, [0.5] * 6) == "<0.5"
    assert sv.crossing(ms, [None, 3, None, 0.5, None, None]) == pytest.approx(0.6 + 0.2 * 2 / 2.5)


def test_m3_and_labels_on_a_real_run():
    run = ROOT / "outputs" / "arc" / "train" / "belief-feed--qwen2.5-7b-instruct--belief-feed--9e898e1d"
    if not (run / "traces.jsonl").exists():
        pytest.skip("traces not present")
    traces = sv.load_traces(run)
    spec = sv.RefSpec()
    cells = sv.run_cells(traces, [spec], boot=200)
    cell = cells[spec.key]
    eps = [sv.Episode.from_trace(t) for t in traces]
    ratios = [r for e in eps for r in sv.rescore(e, spec).ratios]
    assert cell["M3_share_wrong_way"] == pytest.approx(sum(r < 0 for r in ratios) / len(ratios))
    assert cell["n_seeds"] <= 12 and cell["labelled_m2"] == (cell["n_episodes"] >= 15 and cell["n_seeds"] >= 8)
    lo, hi = cell["M1_ci95"]
    lo99, hi99 = cell["M1_ci99"]
    assert lo99 <= lo <= cell["M1_median_ratio"] <= hi <= hi99
