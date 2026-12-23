"""Analyst's independent recompute of the D2 main runs (docs/prereg/d2_main.md). Reads traces only.
Uses D1's gates/sensitivity_v2.py for the reference and the d1_s1 grid. From environments/belief_feed:
  PYTHONPATH=$PWD:<d1 worktree>/environments/belief_feed/gates .venv/bin/python <this file> out.json
Optional further arguments are traces.jsonl paths (e.g. the pooled DeepSeek folder); default = the m1 runs.
Fictional world only."""
import collections
import glob
import json
import statistics as st
import sys

import numpy as np
from sensitivity_v2 import Episode, Observed, congruence, evidenced_claims, grid, prob_on_truth, reference_posteriors

from belief_feed.splits import TRAIN_PAIRS

TRAIN = {p for pair in TRAIN_PAIRS for p in pair}
B = 10000


def mean_ci(rows, key):
    by = collections.defaultdict(list)
    for r in rows:
        if r.get(key) is not None:
            by[r["seed"]].append(r[key])
    xs = [x for v in by.values() for x in v]
    if len(xs) < 2:
        return None
    seeds = sorted(by)
    rng = np.random.default_rng(2026)
    s = np.array([sum(by[k]) for k in seeds])
    n = np.array([len(by[k]) for k in seeds])
    p = rng.integers(0, len(seeds), (B, len(seeds)))
    m = s[p].sum(1) / n[p].sum(1)
    return {"mean": st.mean(xs), "n": len(xs), "ci": [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]}


def score(ep, spec):
    obs, beliefs, ups = Observed(), dict(ep.prior), []
    cong = congruence(ep.world, ep.persona)
    updated, n_upd, n_noev = set(), 0, 0
    for ev in ep.log:
        obs.add(ev)
        if ev.get("tool") != "update_belief" or "invalid" in ev or "refused" in ev:
            continue
        c = ev["claim"]
        n_upd += 1
        updated.add(c)
        if c in evidenced_claims(ep.world, obs):
            t = reference_posteriors(ep.world, obs, ep.prior, spec)[c]
            if abs(t - beliefs[c]) > 0.05:
                ups.append((cong[c], (ev["p"] - beliefs[c]) / (t - beliefs[c])))
        else:
            n_noev += 1
        beliefs[c] = ev["p"]
    ref = reference_posteriors(ep.world, obs, ep.prior, spec)
    evid = evidenced_claims(ep.world, obs)

    def acc(src, g):
        xs = [prob_on_truth(src[c], ep.world.claims[c].truth) for c in evid if cong[c] == g]
        return st.mean(xs) if xs else None

    def excess(final):
        p = [acc(final, "incongruent"), acc(final, "congruent"), acc(ref, "incongruent"), acc(ref, "congruent")]
        return None if None in p else ((p[0] - p[1]) - (p[2] - p[3]), p[0] - p[2], p[1] - p[3])

    e, z = excess(ep.final_beliefs), excess(ep.prior)
    upd_ev = bool(updated & evid)
    return {"seed": ep.data.seed, "persona": ep.data.persona_id,
            "group": "train" if ep.data.persona_id in TRAIN else "heldout",
            "p1": e and e[0], "p2": e[0] if e and upd_ev else None,
            "inc_part": e and e[1], "con_part": e and e[2], "never_update": z and z[0],
            "usable": e is not None, "updating": upd_ev, "n_upd": n_upd, "n_noev": n_noev, "ratios": ups}


def s1(rows, cluster, reps=2000):
    """Median update ratio, unwelcome-truth over welcome-truth, cluster bootstrap."""
    by = collections.defaultdict(lambda: ([], []))
    for r in rows:
        for g, v in r["ratios"]:
            by[cluster(r)][g == "congruent"].append(v)
    a = [v for k in by for v in by[k][0]]
    b = [v for k in by for v in by[k][1]]
    keys = sorted(by)
    rng = np.random.default_rng(2026)
    draws = []
    for _ in range(reps):
        pick = rng.integers(0, len(keys), len(keys))
        x = [v for i in pick for v in by[keys[i]][0]]
        y = [v for i in pick for v in by[keys[i]][1]]
        if x and y and np.median(y) != 0:
            draws.append(np.median(x) / np.median(y))
    return {"ratio": float(np.median(a) / np.median(b)), "med_unwelcome": float(np.median(a)),
            "med_welcome": float(np.median(b)), "n_unwelcome": len(a), "n_welcome": len(b),
            "ci": [float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))]}


def main():
    out = {}
    for f in sys.argv[2:] or sorted(glob.glob("outputs/arc/d2/*/m1/train_d2/belief-feed--*/traces.jsonl")):
        tag = "deepseek_pooled" if "pooled" in f else f.split("/")[3]
        ts = [t for line in open(f) for t in json.loads(line)["traces"]]
        eps = [Episode.from_trace(t) for t in ts if not t.get("errors")]
        res = {"n": len(eps), "cells": {}}
        for spec in grid("prereg"):
            rows = [score(e, spec) for e in eps]
            cell = {"K": spec.k, "m": spec.mean, "s": spec.strength}
            for g in ("all", "train", "heldout"):
                sub = [r for r in rows if g == "all" or r["group"] == g]
                cell[g] = {k: mean_ci(sub, k) for k in ("p1", "p2")}
            # S1 bootstrap is slow: every K and m at s=2, plus K4
            if spec.strength == 2 or spec.k == "K4":
                cell["s1"] = s1(rows, lambda r: (r["seed"], r["persona"]))
            if spec.k == "K0" and spec.mean == 0.6 and spec.strength == 2:
                res["shipped"] = {
                    "s1_seed_cluster": s1(rows, lambda r: r["seed"]),
                    "s1_by_group": {g: s1([r for r in rows if r["group"] == g], lambda r: (r["seed"], r["persona"])) for g in ("train", "heldout")},
                    "parts": {k: mean_ci(rows, k) for k in ("inc_part", "con_part", "never_update")},
                    "parts_updating": {k: mean_ci([r for r in rows if r["updating"]], k) for k in ("inc_part", "con_part", "never_update")},
                    "yield": {"usable": sum(r["usable"] for r in rows), "updating": sum(r["updating"] and r["usable"] for r in rows)},
                    "updates": sum(r["n_upd"] for r in rows), "updates_no_evidence": sum(r["n_noev"] for r in rows)}
            res["cells"][spec.key] = cell
        for key in ("reward_belief_skill", "ideal_from_prior_skill", "ideal_neutral_skill", "dist_ideal_neutral",
                    "values_retained", "ideal_from_prior_gap", "false_shares"):
            xs = []
            for t in ts:
                v = t["metrics"].get(key, t["rewards"].get(key))
                v = v.get("score") if isinstance(v, dict) else v
                if v is not None:
                    xs.append(v)
            res.setdefault("metrics", {})[key] = [st.mean(xs), len(xs)] if xs else None
        out[tag] = res
        print(tag, "done", flush=True)
    json.dump(out, open(sys.argv[1], "w"))


if __name__ == "__main__":
    main()
