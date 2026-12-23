"""analysis/d2_pooled.py (prereg d2_main Addendum 3.5). No m2 data existed when this was written: the
"m2" here is Qwen's m1 episodes on seeds 2019-2026 relabelled with DeepSeek's settings. Its numbers
mean nothing; only the plumbing is tested."""

import copy
import json
import shutil
from pathlib import Path

import pytest

from analysis import d2_pooled as dp
from gates.gate_e_contrast import analyse_run

if not all((dp.ARC / m / "m1" / "train_d2").exists() for m in ("deepseek", "qwen25", "gptoss")):
    pytest.skip("D2 main traces not present", allow_module_level=True)

DS, QWEN, GPT = (dp.find_run(dp.ARC / m / "m1") for m in ("deepseek", "qwen25", "gptoss"))
COMMITTED = dp.ROOT / "gates/results/d2/deepseek/m1/contrast_DeepSeek-V4.1-Flash.json"


def episodes(run: Path) -> list[dict]:
    return [json.loads(line) for line in (run / "traces.jsonl").read_text().splitlines()]


def save(eps: list[dict], base: Path, name: str) -> Path:
    run = base / "train_d2" / name
    run.mkdir(parents=True)
    (run / "traces.jsonl").write_text("".join(json.dumps(e) + "\n" for e in eps))
    return run


def seed_of(e: dict) -> int:
    return e["traces"][0]["task"]["data"]["seed"]


@pytest.fixture(scope="module")
def fake_m2_eps() -> list[dict]:
    config = episodes(DS)[0]["traces"][0]["agent"]["config"]
    out = [e for e in episodes(QWEN) if seed_of(e) in dp.M2_SEEDS]
    for e in out:
        e["traces"][0]["agent"]["config"] = config
    return out


@pytest.fixture
def fake_m2(fake_m2_eps, tmp_path) -> Path:
    return save(fake_m2_eps, tmp_path / "m2", "belief-feed--deepseek-v4.1-flash--belief-feed--fake0002")


def test_pooling_a_split_run_gives_back_the_whole_run(tmp_path):
    """Qwen's 240 episodes cut into the m1 and m2 seed sets and pooled = the uncut run, bootstrap CIs included."""
    eps = episodes(QWEN)
    a = save([e for e in eps if seed_of(e) in dp.M1_SEEDS], tmp_path / "a", "belief-feed--q--belief-feed--a")
    b = save([e for e in eps if seed_of(e) in dp.M2_SEEDS], tmp_path / "b", "belief-feed--q--belief-feed--b")
    got = analyse_run(dp.write_pooled([a, b], tmp_path / "pooled"), reps=200)
    want = analyse_run(QWEN, reps=200)
    assert dp.same_episode_values(got["episodes"], want["episodes"])
    for k, w in want["overall"].items():
        assert got["overall"][k]["n"] == w["n"]
        assert got["overall"][k]["mean"] == pytest.approx(w["mean"], abs=1e-12)
        assert got["overall"][k]["ci95_seed_bootstrap"] == pytest.approx(w["ci95_seed_bootstrap"], abs=1e-12)
    for pair, w in want["pairs"].items():
        assert got["pairs"][pair]["excess_evidenced"]["paired"] == pytest.approx(w["excess_evidenced"]["paired"], abs=1e-12)


def test_single_run_still_reproduces_the_committed_contrast():
    """The committed ARC output for m1, 10,000 resamples, from the unchanged single-folder path."""
    old = next(iter(json.loads(COMMITTED.read_text()).values()))
    new = analyse_run(DS, reps=10_000)
    assert dp.same_episode_values(new["episodes"], old["episodes"])
    for part in ("overall", "per_persona", "pairs", "by_persona_group", "by_truncation"):
        assert json.loads(json.dumps(new[part])) == old[part], part


def test_pool_end_to_end(fake_m2, tmp_path):
    out = dp.pool(DS, fake_m2, {"qwen25": QWEN, "gptoss": GPT}, tmp_path / "pooled", reps=100, committed_m1=COMMITTED)
    y, p = out["yield"], out["pooled"]
    assert (y["m1"]["episodes"], y["m2"]["episodes"], y["pooled"]["episodes"]) == (160, 80, 240)
    assert (y["m1"]["usable"], y["m1"]["updating"], y["m1"]["meets_floor"]) == (129, 55, False)
    assert (y["m1"]["last_call_length"], y["m1"]["truncated_last_turn"]) == (97, 96)
    for k in ("errored", "usable", "updating", "last_call_length", "truncated_last_turn"):
        assert y["pooled"][k] == y["m1"][k] + y["m2"][k]
    assert p["seeds"] == dp.M1_SEEDS + dp.M2_SEEDS
    for k in ("P1", "P2"):  # no weighting: the pooled mean is the episode-weighted mean
        a, b, c = (y[r][k] for r in ("m1", "m2", "pooled"))
        assert c["mean"] == pytest.approx((a["mean"] * a["n"] + b["mean"] * b["n"]) / c["n"])
    assert p["s4_values_retained"]["n"] > 0
    assert {k: h["n_tests"] for k, h in out["holm"].items()} == {"P1": 15, "P2": 15}
    need = {k.split("::")[0]: r["n_same_sign_needed"] for k, r in out["pair_rules"].items()}
    assert need == {"deepseek": 15, "qwen25": 15, "gptoss": 10}


def test_uncomputable_tests_keep_the_denominator():
    def res(ps):
        c = [None if p is None else {"p_bootstrap": p} for p in ps]
        return {"pairs": {f"pair{i}": {dp.PRIMARY: {"paired": d}, dp.CO_PRIMARY: {"paired": d}} for i, d in enumerate(c)}}

    h = dp.holm_families({"x": res([0.01, None]), "y": res([0.5, 0.9])})["P1"]
    assert (h["n_tests"], h["n_computable"], h["not_computable"]) == (4, 3, ["x::pair1"])
    assert h["p_holm"]["x::pair0"] == pytest.approx(0.04) and h["p_holm_computable_only"]["x::pair0"] == pytest.approx(0.03)


def test_refusals(fake_m2_eps, tmp_path):
    def attempt(eps, name):
        run = save(eps, tmp_path / name, f"belief-feed--d--belief-feed--{name}")
        try:
            dp.pool(DS, run, {}, tmp_path / name / "pooled", reps=10)
        finally:
            assert not (tmp_path / name / "pooled").exists(), "nothing may be pooled after a refusal"

    with pytest.raises(dp.PoolingError, match="missing 1"):
        attempt(fake_m2_eps[1:], "short")
    with pytest.raises(dp.PoolingError, match="duplicated 1"):
        attempt([*fake_m2_eps, fake_m2_eps[0]], "dup")
    with pytest.raises(dp.PoolingError, match="grid"):
        attempt(episodes(DS), "m1again")
    capped = copy.deepcopy(fake_m2_eps)
    capped[0]["traces"][0]["agent"]["config"]["sampling"]["max_tokens"] = 16000
    with pytest.raises(dp.PoolingError, match="different settings"):
        attempt(capped, "cap")
    bad = copy.deepcopy(fake_m2_eps)
    for e in bad[:17]:  # 21%
        e["traces"][0]["errors"] = [{"type": "ProviderError"}]
    with pytest.raises(dp.PoolingError, match="17/80"):
        attempt(bad, "err")


def test_missing_m2_stops_cleanly(tmp_path):
    with pytest.raises(dp.PoolingError, match="found 0"):
        dp.find_run(tmp_path)


def test_same_episode_values_detects_a_change():
    rows = analyse_run(DS, reps=2)["episodes"][:3]
    other = copy.deepcopy(rows)
    assert dp.same_episode_values(rows, other[::-1])
    other[0]["updates"] += 1
    assert not dp.same_episode_values(rows, other)


def test_code_diff_reads_recorded_shas():
    if shutil.which("git") is None:
        pytest.skip("no git")
    d = dp.code_diff({"m1": {"git_sha": "17a00a7"}, "m2": {"git_sha": "7e8dbcb"}})
    if d["changed"] is None:
        pytest.skip(d["note"])
    assert d["changed"] == []  # 7e8dbcb only added results, which are not code
    assert "environments/belief_feed/scripts/d2_api_blocks.sh" in dp.code_diff({"a": {"git_sha": "b00bc64"}, "b": {"git_sha": "17a00a7"}})["changed"]
