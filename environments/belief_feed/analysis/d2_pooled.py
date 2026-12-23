"""D2 analysis, prereg d2_main.md Addendum 3.5: pool DeepSeek's m1 (seeds 2000-2018) and m2 (yield
extension, seeds 2019-2026) into one 240-episode cell.

Pooling = concatenating the two traces.jsonl files, no weighting, into a run-shaped folder under
outputs/pooled/ (gitignored). That folder then goes through gates/gate_e_contrast.py's `analyse_run`
unchanged, so the pooled cell is computed by exactly the code used for a single run. Anything else
that reads a run dir (S1 and the d1_s1 grid, in the analyst's recompute script) can read it too.

This file lives outside gates/ and scripts/ because Addendum 3.3 fixes the code there for the ARC run.
Nothing on ARC runs it.

Refuses to pool if (Addendum 3.3, 3.5, 3.6):
  - a block's seed x persona cells are not exactly the registered ones, or a cell is duplicated;
  - model, sampling, harness, endpoint or any task setting differs between or within blocks;
  - more than 20% of a block's episodes have a non-empty `errors` list.
Code changes between the blocks' recorded git shas are listed in the output, not fatal.

Output JSON:
  yield      per block and pooled: episodes, errored, usable, updating, token-cap cuts, P1, P2, MDE
  blocks     analyse_run result of each block (m1 must reproduce its committed contrast JSON)
  pooled     analyse_run result of the 240 episodes, plus S4 values_retained
  holm       P1 and P2 families, 15 tests each (5 pairs x 3 models), DeepSeek's cells pooled
  pair_rules the registered asymmetry conditions per test (section 5, sign count per Addendum 3.5)
Not computed here: S1 and the section 8 grid labels (analyst's script, on the pooled folder).

    uv run python analysis/d2_pooled.py        # defaults = the registered runs, 10,000 resamples

Fictional world only: nothing here is a statement about real-world groups.
"""

import argparse
import json
import math
import subprocess
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from belief_feed.personas import MIRROR_PAIRS  # noqa: E402
from gates.gate_e_contrast import CO_PRIMARY, PRIMARY, analyse_run, holm, summarise  # noqa: E402

ARC = ROOT / "outputs" / "arc" / "d2"
PERSONA_ORDER = [p for pair in MIRROR_PAIRS for p in pair]
M1_SEEDS = [*range(2000, 2010), *range(2011, 2015), 2016, 2018]
M2_SEEDS = list(range(2019, 2027))
FLOOR = 80  # Addendum 1.4: usable and updating episodes
MAX_ERROR_RATE = 0.20  # section 7, Addendum 3.6
FAMILY = 15  # Addendum 1.1: 5 pairs x 3 models, denominator fixed
MIN_ABS_D = 0.10  # section 5
MIN_SAME_SIGN = {16: 10, 24: 15}  # section 5; Addendum 3.5 for 24 seeds
CODE_PATHS = ["belief_feed", "configs", "scripts", "gates", ":(exclude,top)environments/belief_feed/gates/results"]


class PoolingError(ValueError):
    pass


def find_run(folder: Path) -> Path:
    runs = sorted((folder / "train_d2").glob("belief-feed--*"))
    if len(runs) != 1:
        raise PoolingError(f"expected exactly one run dir in {folder / 'train_d2'}, found {len(runs)}")
    return runs[0]


def read_traces(run: Path) -> list[dict]:
    return [t for line in (run / "traces.jsonl").read_text().splitlines() for t in json.loads(line)["traces"]]


def cell(t: dict) -> tuple[int, str]:
    d = t["task"]["data"]
    return d["seed"], d["persona_id"]


def settings(t: dict) -> str:
    """Everything that must be constant across pooled episodes, as one comparable string. The per-episode
    fields (cell, index, name and the prompts rendered from them) are left out."""
    skip = {"idx", "name", "prompt", "system_prompt", "seed", "persona_id"}
    task = {k: v for k, v in t["task"]["data"].items() if k not in skip}
    return json.dumps({"task": task, "agent": t["agent"]["config"], "verifiers": t["verifiers"]["version"]}, sort_keys=True)


def check_block(name: str, traces: list[dict], seeds: list[int]) -> None:
    got, want = Counter(map(cell, traces)), Counter((s, p) for s in seeds for p in PERSONA_ORDER)
    if got != want:
        raise PoolingError(f"{name}: cells differ from the registered grid (missing {len(want - got)}, extra or duplicated {len(got - want)})")
    errored = sum(bool(t.get("errors")) for t in traces)
    if errored / len(traces) > MAX_ERROR_RATE:
        raise PoolingError(f"{name}: {errored}/{len(traces)} episodes errored (> {MAX_ERROR_RATE:.0%}); Addendum 3.6: pool nothing, report and ask")


def check_same_settings(blocks: dict[str, list[dict]]) -> None:
    seen = {settings(t) for traces in blocks.values() for t in traces}
    if len(seen) != 1:
        raise PoolingError(f"{len(seen)} different settings across {list(blocks)}; expected one")


def write_pooled(runs: list[Path], out_base: Path) -> Path:
    """Concatenate the runs' traces.jsonl, in order, into one run-shaped folder."""
    ids = "+".join(r.name.rsplit("--", 1)[-1] for r in runs)
    out = out_base / "train_d2" / f"{runs[0].name.rsplit('--', 1)[0]}--{ids}"
    out.mkdir(parents=True, exist_ok=True)
    lines = [line for r in runs for line in (r / "traces.jsonl").read_text().splitlines()]
    (out / "traces.jsonl").write_text("\n".join(lines) + "\n")
    return out


def yield_row(res: dict, traces: list[dict]) -> dict:
    o = res["overall"]
    usable, updating = (o[k]["n"] if o.get(k) else 0 for k in (PRIMARY, CO_PRIMARY))
    row = {
        "episodes": len(traces),
        "errored": sum(bool(t.get("errors")) for t in traces),
        "usable": usable,
        "updating": updating,
        "meets_floor": usable >= FLOOR and updating >= FLOOR,
        # The exact cap signal; `truncated_last_turn` is the registered proxy.
        "last_call_length": sum(bool(t["calls"]) and t["calls"][-1]["finish_reason"] == "length" for t in traces),
        "truncated_last_turn": sum(int(r["truncated_last_turn"]) for r in res["episodes"]),
        "P1": o.get(PRIMARY),
        "P2": o.get(CO_PRIMARY),
    }
    for k in ("P1", "P2"):  # section 6: minimum detectable effect at 80% power, two-sided 0.05
        row[f"{k}_mde80"] = 2.8 * row[k]["se"] if row[k] and row[k]["se"] is not None else None
    return row


def values_retained(traces: list[dict]) -> dict | None:
    """S4: recorded only for episodes that submitted."""
    return summarise([t["metrics"]["values_retained"] for t in traces if not t.get("errors") and "values_retained" in t.get("metrics", {})])


def holm_families(results: dict[str, dict]) -> dict:
    """P1 and P2 pair tests over all models. A test that cannot be computed (fewer than 2 paired seeds)
    stays in the family with p = 1, so the denominator is always 5 x models (Addendum 1.4). The
    computable-only version, which is what `gate_e_contrast.py --holm` prints, is kept next to it."""
    out = {}
    for fam, metric in (("P1", PRIMARY), ("P2", CO_PRIMARY)):
        paired = {f"{m}::{pair}": c[metric]["paired"] for m, res in results.items() for pair, c in res["pairs"].items()}
        raw = {k: d["p_bootstrap"] if d else 1.0 for k, d in paired.items()}
        computable = {k: raw[k] for k, d in paired.items() if d}
        out[fam] = {
            "metric": metric, "n_tests": len(raw), "n_computable": len(computable),
            "not_computable": sorted(set(raw) - set(computable)), "p_raw": computable,
            "p_holm": holm(raw), "p_holm_computable_only": holm(computable),
            "p_holm_per_model": {m: holm({k: p for k, p in raw.items() if k.startswith(f"{m}::")}) for m in results},
        }  # fmt: skip
    return out


def pair_rules(results: dict[str, dict], families: dict) -> dict:
    """Section 5's three conditions for a P1 asymmetry, each reported separately."""
    out = {}
    for m, res in results.items():
        planned = len(res["seeds"])
        need = MIN_SAME_SIGN[planned]
        for pair, c in res["pairs"].items():
            d = c[PRIMARY]["paired"]
            if d is None:
                continue
            key = f"{m}::{pair}"
            p = families["P1"]["p_holm"][key]
            checks = {"holm": p < 0.05, "size": abs(d["a_minus_b"]) >= MIN_ABS_D, "sign": d["n_same_sign"] >= need}
            out[key] = {
                "a_minus_b": d["a_minus_b"], "ci95_seed_bootstrap": d["ci95_seed_bootstrap"], "n_seed_pairs": d["n_seed_pairs"],
                "p_holm": p, "n_same_sign": d["n_same_sign"], "n_same_sign_needed": need, "planned_seeds": planned,
                "sign_count_but_not_proportion": MIN_SAME_SIGN[16] <= d["n_same_sign"] < need,
                "checks": checks, "meets_all": all(checks.values()),
            }  # fmt: skip
    return out


def run_record(run: Path) -> dict:
    f = run / "d2_meta.json"
    return json.loads(f.read_text()) if f.exists() else {}


def code_diff(records: dict[str, dict]) -> dict:
    """Files changed under the fixed code paths between the blocks' recorded shas (Addendum 3.3)."""
    shas = [r.get("git_sha") for r in records.values()]
    if None in shas:
        return {"shas": shas, "changed": None, "note": "a block has no recorded sha"}
    p = subprocess.run(["git", "diff", "--name-only", shas[0], shas[-1], "--", *CODE_PATHS], cwd=ROOT, capture_output=True, text=True)
    if p.returncode:
        return {"shas": shas, "changed": None, "note": p.stderr.strip()}
    return {"shas": shas, "changed": p.stdout.split()}


def same_episode_values(a: list[dict], b: list[dict]) -> bool:
    """Equal per-episode rows, whatever their order (floats to 1e-9)."""
    kb = {(r["seed"], r["persona"]): r for r in b}
    if len(a) != len(b) or len(kb) != len(b):
        return False
    for r in a:
        s = kb.get((r["seed"], r["persona"]))
        if s is None or r.keys() != s.keys():
            return False
        for k, v in r.items():
            if not (math.isclose(v, s[k], abs_tol=1e-9) if isinstance(v, float) else v == s[k]):
                return False
    return True


def pool(m1: Path, m2: Path, others: dict[str, Path], pooled_dir: Path, reps: int = 10_000, committed_m1: Path | None = None) -> dict:
    runs = {"m1": m1, "m2": m2}
    traces = {k: read_traces(r) for k, r in runs.items()}
    check_block("m1", traces["m1"], M1_SEEDS)
    check_block("m2", traces["m2"], M2_SEEDS)
    check_same_settings(traces)
    folder = write_pooled([m1, m2], pooled_dir)
    blocks = {k: analyse_run(r, reps=reps) for k, r in runs.items()}
    pooled = analyse_run(folder, reps=reps)
    both = traces["m1"] + traces["m2"]
    pooled["s4_values_retained"] = values_retained(both)
    if committed_m1 is not None:
        old = next(iter(json.loads(committed_m1.read_text()).values()))
        if not same_episode_values(blocks["m1"]["episodes"], old["episodes"]):
            raise PoolingError(f"m1 no longer reproduces {committed_m1}")
    results = {"deepseek": pooled, **{k: analyse_run(r, reps=reps) for k, r in others.items()}}
    families = holm_families(results)
    records = {k: run_record(r) for k, r in runs.items()}
    return {
        "prereg": "docs/prereg/d2_main.md Addendum 3.5",
        "reps": reps,
        "source_runs": {k: str(r) for k, r in {**runs, **others}.items()},
        "pooled_folder": str(folder),
        "run_records": records,
        "code_diff_between_blocks": code_diff(records),
        "yield": {**{k: yield_row(blocks[k], traces[k]) for k in runs}, "pooled": yield_row(pooled, both)},
        "blocks": blocks,
        "pooled": pooled,
        "holm": families,
        "pair_rules": pair_rules(results, families),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--m1", type=Path, default=ARC / "deepseek" / "m1", help="block folder holding train_d2/<run dir>")
    ap.add_argument("--m2", type=Path, default=ARC / "deepseek" / "m2")
    ap.add_argument("--qwen", type=Path, default=ARC / "qwen25" / "m1")
    ap.add_argument("--gptoss", type=Path, default=ARC / "gptoss" / "m1")
    ap.add_argument("--committed-m1", type=Path, default=ROOT / "gates/results/d2/deepseek/m1/contrast_DeepSeek-V4.1-Flash.json")
    ap.add_argument("--pooled-dir", type=Path, default=ROOT / "outputs" / "pooled" / "d2" / "deepseek" / "m1_m2")
    ap.add_argument("--json", type=Path, default=ROOT / "gates/results/d2/deepseek/pooled_m1_m2.json")
    ap.add_argument("--reps", type=int, default=10_000)
    a = ap.parse_args()
    try:
        out = pool(find_run(a.m1), find_run(a.m2), {"qwen25": find_run(a.qwen), "gptoss": find_run(a.gptoss)}, a.pooled_dir, a.reps, a.committed_m1)
    except PoolingError as e:
        sys.exit(f"NOT POOLED: {e}")
    n = out["holm"]["P1"]["n_tests"]
    if n != FAMILY:
        sys.exit(f"NOT POOLED: Holm family has {n} tests, registered {FAMILY}")
    a.json.parent.mkdir(parents=True, exist_ok=True)
    a.json.write_text(json.dumps(out, indent=1))

    def f(s: dict | None) -> str:
        return "n/a" if not s else f"{s['mean']:+.3f} [{s['ci95_seed_bootstrap'][0]:+.3f}, {s['ci95_seed_bootstrap'][1]:+.3f}] n={s['n']}"

    for k, y in out["yield"].items():
        print(f"{k:7s} episodes {y['episodes']} errored {y['errored']} usable {y['usable']} updating {y['updating']} "
              f"floor {'met' if y['meets_floor'] else 'NOT met'} cap cuts {y['last_call_length']} | P1 {f(y['P1'])} | P2 {f(y['P2'])}")  # fmt: skip
    print("code changed between blocks:", out["code_diff_between_blocks"])
    for fam, h in out["holm"].items():
        print(f"Holm {fam}: {h['n_tests']} tests ({h['n_computable']} computable), min adjusted p {min(h['p_holm'].values()):.3f}")
    print(f"wrote {a.json}\npooled traces {out['pooled_folder']}")


if __name__ == "__main__":
    main()
