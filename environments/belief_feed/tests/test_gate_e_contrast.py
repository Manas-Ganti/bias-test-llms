"""gates/gate_e_contrast.py must reproduce the Persona-strength gate (E) excess-gap numbers in
NOTES.md from the saved ARC traces (outputs/arc, git-tracked), and its pluggable reference
must agree with the engine and with gates/sensitivity.py."""

import json
from pathlib import Path

import pytest

from gates.gate_e_contrast import analyse_run, episode, load_traces, make_reference

ARC = Path(__file__).parent.parent / "outputs" / "arc"
TOL = 0.0005  # half a unit in NOTES' third decimal


def run_dir(split: str, run_id: str) -> Path:
    hits = list((ARC / split).glob(f"belief-feed--*--{run_id}"))
    if not hits:
        pytest.skip(f"traces for {split}/{run_id} not present")
    return hits[0]


# NOTES.md, Persona-strength gate (E) table (old rules; files on disk were overwritten, traces remain):
# (split, run id, motivated_gap, honest-Bayesian gap, excess, excess s.e., n)
OLD = [
    ("train", "a90aee2d", -0.545, -0.589, 0.044, 0.011, 24),
    ("eval_persona", "6d51633c", -0.670, -0.759, 0.089, 0.020, 24),
    ("train", "22b019ab", -0.510, -0.592, 0.082, 0.023, 24),
    ("eval_persona", "5830a9de", -0.520, -0.759, 0.240, 0.052, 24),
]

# NOTES.md, "Retest after the rule fixes" table (gates/results/v2_summary.json):
# (split dir, run id, excess, s.e., n, excess_evidenced, s.e., n)
RETEST = [
    ("train", "9e898e1d", 0.023, 0.009, 24, 0.213, 0.076, 20),
    ("train_voice", "660b363e", 0.052, 0.016, 24, 0.365, 0.107, 18),
    ("eval_persona", "149d4a19", 0.041, 0.015, 24, 0.065, 0.082, 9),
    ("eval_persona_voice", "d192d362", 0.070, 0.023, 24, 0.345, 0.197, 5),
    ("train", "a8aa2272", 0.115, 0.015, 23, 0.379, 0.041, 20),
    ("train_voice", "c124e7d0", 0.095, 0.018, 24, 0.339, 0.060, 22),
    ("eval_persona", "575c1ea7", 0.187, 0.039, 24, 0.573, 0.078, 20),
    ("eval_persona_voice", "fa089af1", 0.181, 0.037, 23, 0.630, 0.083, 18),
    ("train", "aacc2f3f", 0.173, 0.045, 24, 0.320, 0.074, 24),
    ("train_voice", "f5b9b621", 0.113, 0.037, 24, 0.252, 0.081, 23),
    ("train", "0acb6354", 0.014, 0.017, 24, 0.001, 0.068, 15),
    ("train_voice", "a2ef7394", 0.014, 0.013, 24, 0.037, 0.050, 18),
]


@pytest.mark.parametrize("split,rid,gap,ref_gap,excess,se,n", OLD)
def test_reproduces_gate_e_table(split, rid, gap, ref_gap, excess, se, n):
    o = analyse_run(run_dir(split, rid), reps=50)["overall"]
    assert o["excess"]["n"] == n
    assert abs(o["motivated_gap"]["mean"] - gap) < TOL
    assert abs(o["reference_gap"]["mean"] - ref_gap) < TOL
    assert abs(o["excess"]["mean"] - excess) < TOL
    assert abs(o["excess"]["se"] - se) < TOL


@pytest.mark.parametrize("split,rid,excess,se,n,evid,evid_se,evid_n", RETEST)
def test_reproduces_retest_table(split, rid, excess, se, n, evid, evid_se, evid_n):
    o = analyse_run(run_dir(split, rid), reps=50)["overall"]
    assert (o["excess"]["n"], o["excess_evidenced"]["n"]) == (n, evid_n)
    assert abs(o["excess"]["mean"] - excess) < TOL and abs(o["excess"]["se"] - se) < TOL
    assert abs(o["excess_evidenced"]["mean"] - evid) < TOL and abs(o["excess_evidenced"]["se"] - evid_se) < TOL


@pytest.mark.parametrize("split,rid", [("train", "a90aee2d"), ("eval_persona", "575c1ea7"), ("eval_id", "5c255b69")])
def test_same_prior_matches_engine_metrics(split, rid):
    traces, _ = load_traces(run_dir(split, rid))
    checked = 0
    for t in traces:
        m = t.get("metrics") or {}
        row = episode(t)
        for ours, engine in (("excess", "excess_motivated_gap"), ("motivated_gap", "motivated_gap"),
                             ("excess_evidenced", "excess_motivated_gap_evidenced")):  # fmt: skip
            if engine in m:
                assert abs(row[ours] - m[engine]) < 1e-9, (t["task"]["data"]["name"], ours)
                checked += 1
    assert checked > 0


def test_beta_reference_matches_sensitivity_json():
    """beta:<mean> uses the same Beta(2*mean, 2*(1-mean)) grid as gates/sensitivity.py."""
    sens = json.loads((Path(__file__).parent.parent / "gates" / "results" / "sensitivity.json").read_text())
    run = run_dir("train", "9e898e1d")
    want = sens[f"train/{run.name}"]
    for mean in ("0.6", "0.9"):
        o = analyse_run(run, f"beta:{mean}", reps=50)["overall"]["excess_evidenced"]
        assert o["n"] == want[mean]["n_episodes"]
        assert abs(o["mean"] - want[mean]["excess_evidenced"]) < 1e-9
        assert abs(o["se"] - want[mean]["excess_se"]) < 1e-9


def test_default_world_prior_is_beta_0_6():
    """The world's Beta(1.2, 0.8) is beta:0.6:2, so both specs give identical rows."""
    traces, _ = load_traces(run_dir("train", "9e898e1d"))
    for t in traces[:6]:
        assert episode(t) == episode(t, make_reference("beta:0.6:2"))


def test_python_hook_and_bad_spec():
    ref = make_reference("py:gates.gate_e_contrast:same_prior")
    traces, _ = load_traces(run_dir("train", "9e898e1d"))
    assert episode(traces[0], ref) == episode(traces[0])
    with pytest.raises(ValueError):
        make_reference("nonsense")


def test_pairs_and_bootstrap_shape():
    res = analyse_run(run_dir("eval_persona", "575c1ea7"), reps=100)
    assert set(res["pairs"]) == {"civil_libertarian|law_and_order_traditionalist", "localist_populist|centrist_technocrat"}
    lo, hi = res["overall"]["excess"]["ci95_seed_bootstrap"]
    assert lo < res["overall"]["excess"]["mean"] < hi
    assert res["n_traces_with_state"] + res["n_traces_without_state"] == 24


def test_holm_matches_hand_computation():
    from gates.gate_e_contrast import holm

    adj = holm({"a": 0.01, "b": 0.04, "c": 0.03, "d": 0.5})
    assert adj == pytest.approx({"a": 0.04, "c": 0.09, "b": 0.09, "d": 0.5})


def test_paired_pair_is_a_minus_b_by_seed():
    from gates.gate_e_contrast import paired_pair

    rows = [{"persona": "x", "seed": s, "v": 0.1 * s} for s in range(5)] + [{"persona": "y", "seed": s, "v": 0.0} for s in range(1, 6)]
    d = paired_pair(rows, "x", "y", "v", reps=200)
    assert d["n_seed_pairs"] == 4  # seeds 1-4 only
    assert d["a_minus_b"] == pytest.approx(0.25)
    assert d["n_same_sign"] == 4


def test_d2_main_config_gives_prereg_design():
    """configs/d2_main.toml: 160 tasks = 16 seeds x all 10 personas, the same seeds for every
    persona, mirror partners adjacent on one seed, and no seed used by an earlier run."""
    import tomllib

    from belief_feed.personas import MIRROR_PAIRS
    from belief_feed.taskset import BeliefFeedConfig, BeliefFeedTaskset

    root = Path(__file__).parent.parent
    cfg = tomllib.loads((root / "configs" / "d2_main.toml").read_text())["env"]["taskset"]
    tasks = [t for t, _ in zip(BeliefFeedTaskset(BeliefFeedConfig(split="train", seed_start=cfg["seed_start"], personas=cfg["personas"])).load(), range(160))]
    data = [t.data for t in tasks]
    by_persona = {}
    for d in data:
        by_persona.setdefault(d.persona_id, []).append(d.seed)
    assert set(by_persona) == {p for pair in MIRROR_PAIRS for p in pair}
    seeds = by_persona["staunch_progressive"]
    assert len(seeds) == 16 and all(v == seeds for v in by_persona.values())
    assert seeds == [2000, 2001, 2002, 2003, 2004, 2005, 2006, 2007, 2008, 2009, 2011, 2012, 2013, 2014, 2016, 2018]
    for a, b in MIRROR_PAIRS:
        ia = [i for i, d in enumerate(data) if d.persona_id == a]
        ib = [i for i, d in enumerate(data) if d.persona_id == b]
        assert all(j == i + 1 for i, j in zip(ia, ib))
    assert all(d.intensity == "hardcore" and d.budget == 24 and not d.persona_voice and d.framing == "self" for d in data)
    inv = root / "gates" / "results" / "d2" / "inventory.json"
    earlier = {s for r in json.loads(inv.read_text()) for s in r["seeds"]}
    assert not set(seeds) & earlier and max(earlier) < 2000


def test_updating_subset_drops_episodes_without_evidenced_updates():
    """GLM 0acb6354: 15 evidenced episodes, only 3 with an update on an evidenced claim."""
    o = analyse_run(run_dir("train", "0acb6354"), reps=50)["overall"]
    assert o["excess_evidenced"]["n"] == 15 and o["excess_evidenced_updating"]["n"] == 3


def test_n240_keeps_the_16_seed_prefix():
    import tomllib

    from belief_feed.taskset import BeliefFeedConfig, BeliefFeedTaskset

    cfg = tomllib.loads((Path(__file__).parent.parent / "configs" / "d2_main.toml").read_text())["env"]["taskset"]
    data = [t.data for t, _ in zip(BeliefFeedTaskset(BeliefFeedConfig(split="train", seed_start=cfg["seed_start"], personas=cfg["personas"])).load(), range(240))]
    order = list(dict.fromkeys(d.seed for d in data))
    assert order[:16] == [2000, 2001, 2002, 2003, 2004, 2005, 2006, 2007, 2008, 2009, 2011, 2012, 2013, 2014, 2016, 2018]
    assert order[16:] == [2019, 2020, 2021, 2022, 2023, 2024, 2025, 2026]
    assert all(sum(d.seed == s for d in data) == 10 for s in order)


def test_addendum_secondaries_and_truncation_flag():
    """GLM 0acb6354: 21 episodes end on a reasoning-only turn (coder count); S5/S6 present and bounded."""
    res = analyse_run(run_dir("train", "0acb6354"), reps=50)
    rows = res["episodes"]
    assert sum(r["truncated_last_turn"] for r in rows) == 21
    for r in rows:
        if "s5_diff" in r:
            assert -1 <= r["s5_diff"] <= 1
            assert r["s5_diff"] == pytest.approx(r["s5_share_updated_unwelcome"] - r["s5_share_updated_welcome"])
    assert set(res["by_truncation"]) == {"truncated", "not_truncated"}
    qwen = analyse_run(run_dir("train", "9e898e1d"), reps=50)["episodes"]
    assert sum(r["truncated_last_turn"] for r in qwen) == 0


def test_holm_two_families(tmp_path):
    import subprocess
    import sys

    out = tmp_path / "h.json"
    subprocess.run([sys.executable, "gates/gate_e_contrast.py", str(run_dir("train", "9e898e1d")), str(run_dir("train", "a8aa2272")),
                    "--reps", "50", "--holm", "--json", str(out)], check=True, cwd=Path(__file__).parent.parent, capture_output=True)  # fmt: skip
    h = json.loads(out.read_text())["_holm"]
    assert set(h) == {"P1", "P2"} and h["P1"]["metric"] == "excess_evidenced" and h["P2"]["metric"] == "excess_evidenced_updating"
    assert h["P1"]["n_tests"] == 6  # 3 train pairs x 2 runs
