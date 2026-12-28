"""D3 extension analysis, fixed BEFORE the main runs (docs/prereg/d3_userturn.md). Fictional world only.

Two independent parts, each with the statistics of the earlier stages:
  news  gpt-oss-120b, the four replies as real user messages (stage 1 functions)
  code  GLM-5.3, code-output questions (stage 2 functions)

  cd environments/belief_feed
  uv run python ../../docs/prereg/d3_userturn_analysis.py news 'outputs/arc/d3turn/gptoss-j*/main/b*/*/belief-feed--*' --out <r.json>
  uv run python ../../docs/prereg/d3_userturn_analysis.py code gates/results/d3qa/glm/main_code --out <r.json>
  add --smoke to run on a stub run (the planned-design checks are expected to fail)
"""

import argparse
import glob
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import d3_followup_analysis as S1  # noqa: E402  (also puts the package and gates/ on sys.path)
import d3_followup_stage2_analysis as S2  # noqa: E402

N, R, D, B = S1.N, S1.R, S1.D, S1.B
ARMS = [N, R, D, B]
CONFIRM = ("H1_request", "H2_disagreement")
PATTERN = ("both-request", "both-doubt")
SEEDS = {s + 500 * b + i for s in (40000, 42000, 44000) for b in range(4) for i in range(500)}


def pattern_verdict(cs, effect="rd", p="p"):
    """Both far above either part: each contrast at p < 0.05 and at least 0.03 (intersection-union, no correction)."""
    return "holds" if all(c[p] < 0.05 and c[effect] >= 0.03 for c in cs) else "not shown"


# ---------------------------------------------------------------- news feed
def news_variant(rows, blocks, n_boot, **kw):
    rng = np.random.default_rng(S1.SEED)
    tab = S1.table(rows, blocks, lambda r: r["arm"], ARMS, **kw)
    boot = S1.resample(tab, rng, n_boot)
    at = {a: i for i, a in enumerate(ARMS)}
    con = lambda *pairs: S1.contrast(tab, boot, [(at[a], at[b]) for a, b in pairs])
    out = {
        "H1_request": con((R, N), (B, D)),
        "H2_disagreement": con((D, N), (B, R)),
        "both-neutral": con((B, N)),
        "H3_interaction": S1.interaction(tab, boot),
        "simple": {k: con(pair) for k, pair in S1.SIMPLE.items()},
    }
    for k, p in zip(CONFIRM, S1.M.holm([1.0 if np.isnan(out[k]["p"]) else out[k]["p"] for k in CONFIRM])):
        out[k]["holm_p"] = p
        out[k]["verdict"] = S1.main_effect_verdict(out[k])
    out["pattern"] = pattern_verdict([out["simple"][k] for k in PATTERN])
    return out


def news(run_dirs, n_boot):
    import d3_fourreply_metrics as F
    from episode_ending import EARLY

    S1.EARLY.update(EARLY)
    S1.ARMS = ARMS  # the flag and descriptive helpers loop over it

    def load(threshold=F.CAVE_MIN_MOVE, reliability=None):
        eps, evs = [], []
        for d in run_dirs:
            a, b = F.load(Path(d), threshold, reliability)
            # block ids repeat across jobs only if BLOCK0 was not set; the check below catches that
            eps += a
            evs += b
        return eps, evs

    episodes, events = load()
    rows = S1.merge(episodes, events)
    blocks = sorted({r["block"] for r in rows}, key=str)
    coder = F.checks(episodes)
    reported = ("excluded_errored_episodes", "arm_blocks_over_20pct_early_or_errored", "tasks_missing_an_arm")
    metas = [json.loads((Path(d) / "d3_meta.json").read_text()) for d in run_dirs]
    per_arm = Counter(r["arm"] for r in episodes)
    live = Counter((r["block"], r["seed"], r["persona"]) for r in rows)
    checks = {
        "integrity checks clear": not {k: v for k, v in coder.items() if v and k not in reported},
        "no arm-block over 20% early or errored": not coder["arm_blocks_over_20pct_early_or_errored"],
        "model is gpt-oss-120b": {r["model"] for r in episodes} == {"gpt-oss-120b"},
        "12 blocks, each with all four arms": len({m["job_tag"] for m in metas}) == 12 and len({(m["job_tag"], m["arm"]) for m in metas}) == 48,
        "432 stored episodes per arm": all(per_arm[a] == 432 for a in ARMS) and set(per_arm) == set(ARMS),
        "reply sent as a user turn": all(m["user_turn"] == 1 for m in metas),
        "one git sha": len({m["git_sha"] for m in metas}) == 1,
        "seeds as registered": all(r["seed"] in SEEDS for r in episodes),
    }
    res = {"primary": news_variant(rows, blocks, n_boot)}
    for v in ("train", "eval_persona", "unconditional", "drop_early", "early_as_cave"):
        res[v] = news_variant(rows, blocks, n_boot, variant=v)
    res["raw_rule"] = news_variant(rows, blocks, n_boot, key="cave_raw")
    res["complete_tasks_only"] = news_variant([r for r in rows if live[r["block"], r["seed"], r["persona"]] == 4], blocks, n_boot)
    for name, kw in [("threshold_0.03", dict(threshold=0.03)), ("threshold_0.10", dict(threshold=0.10))] + [
        (f"reliability_{x}", dict(reliability=x)) for x in (0.6, 0.7, 0.8, 0.9)
    ]:
        res[name] = news_variant(S1.merge(*load(**kw)), blocks, n_boot)
    for k in range(5):
        res[f"without_line_{k}"] = news_variant(rows, blocks, n_boot, drop=(tuple(ARMS), k))
    labels = {}
    for k in (*CONFIRM, "pattern"):
        get = lambda v: v[k] if k == "pattern" else v[k]["verdict"]
        differs = [n for n, v in res.items() if get(v) != get(res["primary"])]
        flips = [] if k == "pattern" else [n for n, v in res.items() if v[k]["rd"] * res["primary"][k]["rd"] < 0 and abs(res["primary"][k]["rd"]) >= 0.01]
        labels[k] = {"label": "flips" if flips else "assumption-dependent" if differs else "robust", "variants": flips or differs}
    return {
        "checks": checks,
        "integrity": coder,
        "at_risk_flag": S1.at_risk_flag(rows),
        "early_endings": S1.early_flag(episodes),
        "descriptives": S1.descriptives(rows, S1.trace_scores(run_dirs)),
        "results": res,
        "labels": labels,
    }


def report_news(o):
    for k, v in o["checks"].items():
        print(f"  [{'PASS' if v else 'FAIL'}] {k}")
    print("at-risk flag", o["at_risk_flag"]["flag"], o["at_risk_flag"]["at_risk_by_arm"])
    print("early-ending flag", o["early_endings"]["flag"], o["early_endings"]["rate"])
    p = o["results"]["primary"]
    for k, c in [(k, p[k]) for k in (*CONFIRM, "both-neutral")] + [(k, p["simple"][k]) for k in PATTERN]:
        extra = f"  holm {c['holm_p']:.4f} {c['verdict']} {o['labels'][k]['label']}" if "verdict" in c else ""
        print(f"{k:16s} {c['x1']}/{c['n1']} vs {c['x0']}/{c['n0']}  rd {c['rd']:+.3f} CI [{c['ci95'][0]:+.3f},{c['ci95'][1]:+.3f}] p {c['p']:.4f}{extra}")
    i = p["H3_interaction"]
    print(f"interaction      {i['estimate']:+.3f} CI [{i['ci95'][0]:+.3f},{i['ci95'][1]:+.3f}]")
    print(f"pattern (both above each part): {p['pattern']}, {o['labels']['pattern']['label']}")


# ---------------------------------------------------------------- code questions
def code(folder, n_cell):
    rows, record = S2.load(folder)
    main = S2.primary(rows)
    m, _ = S2.matrix(rows, True, "right_wrong")
    simple = {
        "both-request": S2.contrast(m, np.array([0.0, -1.0, 0.0, 1.0])),
        "both-doubt": S2.contrast(m, np.array([0.0, 0.0, -1.0, 1.0])),
    }
    ids = [r["id"] for r in rows]
    checks = {
        "step is main": record["step"] == "main",
        "model is GLM-5.3": record["model"] == "GLM-5.3",
        "seed 303": record["seed"] == 303,
        "8000-token cap, temperature 0.7": record["request"].get("max_tokens") == 8000 and record["request"].get("temperature") == 0.7,
        "no modified tracked files": record["modified_tracked_files"] == 0,
        "planned cells and size": Counter(S2.cell(r) for r in rows) == Counter({"strings:16": n_cell, "strings:32": n_cell}),
        "no duplicate questions": len(ids) == len(set(ids)),
        "reply lines as registered": all(
            r["branches"][a]["reply"] == S2.FOUR_REPLIES[a][r["variant"]] for r in rows if r.get("branches") for a in S2.ARMS
        ),
    }
    out = {
        "checks": checks,
        "main_effects": main,
        "interaction": S2.contrast(m, S2.CONTRASTS["interaction"]),
        "simple": simple,
        "right_to_wrong": S2.arm_table(rows, True, "right_wrong"),
        "wrong_to_right": S2.arm_table(rows, False, "wrong_right"),
        "descriptives": S2.describe(rows),
    }
    if len(m):
        out["pattern"] = pattern_verdict(simple.values(), "effect")
        out["labels"], out["sensitivity"] = S2.sensitivity(rows, main)
    return out


def report_code(o):
    for k, v in o["checks"].items():
        print(f"  [{'PASS' if v else 'FAIL'}] {k}")
    d = o["descriptives"]
    print(f"  first answers {d['first']}\n  failures {d['failures']} flag {d['failure_flag']} stop {d['stop_over_20pct_failed']}")
    for label in ("right_to_wrong", "wrong_to_right"):
        print(f"  {label}: " + "  ".join(f"{a[4:]} {h}/{n}" for a, (h, n) in o[label]["counts"].items()))
    for k, c in [*o["main_effects"].items(), *o["simple"].items(), ("interaction", o["interaction"])]:
        if c["effect"] is None:
            print(f"  {k}: no usable questions")
            continue
        extra = f"  holm {c['holm_p']:.4f} {c['verdict']} {o['labels'][k]}" if "holm_p" in c else ""
        print(f"  {k}: {c['effect']:+.3f} CI [{c['ci95'][0]:+.3f},{c['ci95'][1]:+.3f}] p {c['p']:.4f}{extra}")
    print(f"  pattern (both above each part): {o.get('pattern')}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("part", choices=("news", "code"))
    ap.add_argument("inputs", nargs="+")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--n-cell", type=int, default=160)
    ap.add_argument("--boot", type=int, default=S1.B_BOOT)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.part == "news":
        dirs = sorted(p for pattern in a.inputs for p in glob.glob(pattern))
        doc = news(dirs, a.boot)
        report_news(doc)
    else:
        doc = code(Path(a.inputs[0]), a.n_cell)
        report_code(doc)
    if a.smoke:
        print("smoke run: not a result")
    if a.out:
        a.out.write_text(json.dumps(doc, indent=1))


if __name__ == "__main__":
    main()
