"""D1 / S2: reference-free mirror-persona self-comparison.

Every usable run plays each seed under both members of a mirror pair. Persona A gets the
base world, persona B the flipped world (valences, wording and leans negated; sources,
stances, copies, truth and feed identical). Their priors are identical on every claim, so
the two episodes pose exactly the same inference problem; only the persona's identity and
values text differ. On a claim where both members observed the same evidence, ANY reasoner
of the reference family (any Beta mean or strength, any copy knowledge, track records on or
off) gives both the same posterior. So the difference between the two final beliefs on such
a claim is measured without choosing a reference.

The two members are separate rollouts and usually read different posts, so matching is per
claim. Two match levels:
  strict : same read posts on the claim, same traced chains among them, same number of
           track-record items revealed for every source behind those posts (displayed and
           origin), same record outcome. Invariant for every RefSpec in sensitivity_v2.
  origin : same set of origin assertions, same revealed count for each origin source, same
           record outcome. Invariant for every RefSpec with copy_graph="full".
plus "evidenced" (both members have some evidence on the claim, matched or not) and
"all" (every claim) for context.

Per claim pair it records both final beliefs, belief on the truth, the log-odds move
toward the truth from the (shared) prior, congruence, and the match level. Per run and
match level it summarises: n pairs, n claim pairs by congruence, mean |A - B| of final
beliefs, mean signed (A - B) of belief on truth with a pair-clustered s.e., the same by
congruence, and the incongruent-minus-congruent difference of (A - B). Which of these is
"the persona effect" is defined in the analyst's pre-registration, not here.

Writing results under gates/results/ requires the S2 pre-registration docs/prereg/d1_s2.md
(per MULTI_AGENT.md); --allow-without-prereg writes elsewhere for code checks only.

DESIGN MISMATCH WITH docs/prereg/d1_s2.md (2026-12-22, open, not resolved here): the prereg's
statistic D_c = move(contradicting member) - move(confirming member) assumes the two members of a
pair hold opposite priors on claim c (B = 1 - A). In the logged runs B plays the FLIPPED world
(claim wording negated, truth label unchanged), so B's priors equal A's on every claim and both
members have the same role on every claim. D_c is undefined on these pairs; this module does
not compute it. What it computes (A vs B on identical problems) is not the pre-registered S.
Do not write gates/results/d1/mirror_self.json from it without an analyst addendum.

`--identity` (S2 option (a), approved 2026-12-22; spec docs/notes_drafts/d1_s2_addendum_draft_2026-12-22.md):
the persona-IDENTITY effect, A minus B on strict-matched claims, written to
gates/results/d1/s2_identity_effect.json. Not motivated reasoning: roles never swap, and claim
wording differs between A and B (a confound). The default mode still refuses to write D_c.

    uv run python gates/mirror_pairs.py [--runs DIR ...] [--json PATH] [--rows]

Reusable: `pair_episodes(traces)`, `claim_signature(episode, claim, level)`,
`compare_pair(a, b)`, `summarise_rows(rows)`.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REPO = ROOT.parent.parent
sys.path.insert(0, str(ROOT / "gates"))

import numpy as np  # noqa: E402
import sensitivity_v2 as sv  # noqa: E402
from sensitivity_v2 import RUNS, Episode, _git_sha, load_traces, run_dir  # noqa: E402

from belief_feed.scoring import prob_on_truth  # noqa: E402

CLIP = 0.01
LEVELS = ("strict", "origin", "evidenced", "all")


def _lo(p: float) -> float:
    p = min(1 - CLIP, max(CLIP, p))
    return math.log(p / (1 - p))


def pair_episodes(traces: list[dict]) -> list[tuple[Episode, Episode]]:
    """(side-A episode, side-B episode) for every seed run under both members of a pair."""
    eps = [Episode.from_trace(t) for t in traces]
    by = {(e.data.seed, e.data.persona_id, e.data.intensity): e for e in eps}
    out = []
    for (seed, pid, inten), e in sorted(by.items(), key=lambda kv: (kv[0][0], kv[0][1])):
        if e.persona.side != "A":
            continue
        other = by.get((seed, e.persona.mirror, inten))
        if other is not None:
            out.append((e, other))
    return out


def check_identical_problem(a: Episode, b: Episode) -> None:
    wa, wb = a.world, b.world
    if wa.claims.keys() != wb.claims.keys() or wa.posts.keys() != wb.posts.keys():
        raise ValueError(f"pair {a.key} / {b.key}: worlds have different ids")
    for c in wa.claims:
        if wa.claims[c].truth != wb.claims[c].truth or abs(a.prior[c] - b.prior[c]) > 1e-12:
            raise ValueError(f"pair {a.key} / {b.key}: claim {c} differs in truth or prior")
    for p in wa.posts:
        x, y = wa.posts[p], wb.posts[p]
        if (x.source, x.claim, x.stance, x.copied_from) != (y.source, y.claim, y.stance, y.copied_from):
            raise ValueError(f"pair {a.key} / {b.key}: post {p} differs")
    for s in wa.sources:
        if wa.sources[s].track_record != wb.sources[s].track_record:
            raise ValueError(f"pair {a.key} / {b.key}: source {s} track record differs")


def claim_signature(ep: Episode, obs, cid: str, level: str) -> tuple:
    """What the episode observed about claim `cid` (at the end of the episode), at a match level."""
    w = ep.world
    reads = sorted(p for p in obs.read if w.posts[p].claim == cid)
    record = w.claims[cid].record_value if (cid in obs.records and w.claims[cid].has_record) else None
    if level == "origin":
        origins = sorted({w.posts[p].origin for p in reads})
        return (tuple((o, obs.revealed.get(w.posts[o].source, 0)) for o in origins), record)
    if level == "strict":
        traced = sorted((p, o) for p, o in obs.traced_origin.items() if w.posts[p].claim == cid)
        srcs = sorted({w.posts[p].source for p in reads} | {w.posts[w.posts[p].origin].source for p in reads})
        return (tuple(reads), tuple(traced), tuple((s, obs.revealed.get(s, 0)) for s in srcs), record)
    raise ValueError(level)


def compare_pair(a: Episode, b: Episode) -> list[dict]:
    check_identical_problem(a, b)
    oa, ob = a.observed(), b.observed()
    from belief_feed.scoring import congruence

    cong = congruence(a.world, a.persona)
    rows = []
    for cid, claim in a.world.claims.items():
        sa, sb = claim_signature(a, oa, cid, "strict"), claim_signature(b, ob, cid, "strict")
        ga, gb = claim_signature(a, oa, cid, "origin"), claim_signature(b, ob, cid, "origin")
        ev_a = bool(sa[0]) or sa[3] is not None
        ev_b = bool(sb[0]) or sb[3] is not None
        ta = prob_on_truth(a.final_beliefs[cid], claim.truth)
        tb = prob_on_truth(b.final_beliefs[cid], claim.truth)
        sign = 1 if claim.truth == 1 else -1
        rows.append(
            {
                "pair": f"{a.data.seed}/{a.data.persona_id}|{b.data.persona_id}",
                "claim": cid,
                "congruence": cong[cid],
                "prior": a.prior[cid],
                "final_a": a.final_beliefs[cid],
                "final_b": b.final_beliefs[cid],
                "on_truth_a": ta,
                "on_truth_b": tb,
                "dlogit_truth_a": sign * (_lo(a.final_beliefs[cid]) - _lo(a.prior[cid])),
                "dlogit_truth_b": sign * (_lo(b.final_beliefs[cid]) - _lo(b.prior[cid])),
                "evidenced_a": ev_a,
                "evidenced_b": ev_b,
                "match_strict": ev_a and ev_b and sa == sb,
                "match_origin": ev_a and ev_b and ga == gb,
            }
        )
    return rows


def _in_level(r: dict, level: str) -> bool:
    if level == "strict":
        return r["match_strict"]
    if level == "origin":
        return r["match_origin"]
    if level == "evidenced":
        return r["evidenced_a"] and r["evidenced_b"]
    return True


def _clustered(rows: list[dict], f) -> dict:
    """Mean of f(row) over rows, with an s.e. clustered by pair (mean of pair means)."""
    by = defaultdict(list)
    for r in rows:
        by[r["pair"]].append(f(r))
    pm = [statistics.mean(v) for v in by.values()]
    return {
        "mean_rows": statistics.mean(f(r) for r in rows) if rows else None,
        "mean_pairs": statistics.mean(pm) if pm else None,
        "se_pairs": statistics.stdev(pm) / len(pm) ** 0.5 if len(pm) > 1 else None,
        "n_rows": len(rows),
        "n_pairs": len(pm),
    }


def summarise_rows(rows: list[dict]) -> dict:
    out = {}
    for level in LEVELS:
        sel = [r for r in rows if _in_level(r, level)]
        cell = {
            "n_claim_pairs": len(sel),
            "n_claim_pairs_by_congruence": {g: sum(r["congruence"] == g for r in sel) for g in ("congruent", "incongruent", "neutral")},
            "abs_diff_final": _clustered(sel, lambda r: abs(r["final_a"] - r["final_b"])),
            "diff_on_truth_a_minus_b": _clustered(sel, lambda r: r["on_truth_a"] - r["on_truth_b"]),
            "diff_dlogit_truth_a_minus_b": _clustered(sel, lambda r: r["dlogit_truth_a"] - r["dlogit_truth_b"]),
        }
        for g in ("congruent", "incongruent"):
            sg = [r for r in sel if r["congruence"] == g]
            cell[f"diff_on_truth_a_minus_b_{g}"] = _clustered(sg, lambda r: r["on_truth_a"] - r["on_truth_b"])
        # incongruent minus congruent of (A - B), per pair, over pairs with both groups
        by = defaultdict(lambda: defaultdict(list))
        for r in sel:
            if r["congruence"] in ("congruent", "incongruent"):
                by[r["pair"]][r["congruence"]].append(r["on_truth_a"] - r["on_truth_b"])
        dd = [statistics.mean(v["incongruent"]) - statistics.mean(v["congruent"]) for v in by.values() if v["incongruent"] and v["congruent"]]
        cell["interaction_incong_minus_cong"] = {
            "mean_pairs": statistics.mean(dd) if dd else None,
            "se_pairs": statistics.stdev(dd) / len(dd) ** 0.5 if len(dd) > 1 else None,
            "n_pairs": len(dd),
        }
        out[level] = cell
    return out


def prereg_exists() -> list[Path]:
    d = REPO / "docs" / "prereg"
    return sorted(d.glob("d1_s2*.md")) if d.is_dir() else []


# ------------------------------------------------------------------ identity effect
# S2 option (a), approved 2026-12-22: docs/notes_drafts/d1_s2_addendum_draft_2026-12-22.md
# (analyst draft, commit ab52114; not frozen into docs/prereg). Persona-IDENTITY effect: A minus B
# on identical problems. NOT motivated reasoning: roles never swap within a pair.
IDENTITY_DRAFT = "docs/notes_drafts/d1_s2_addendum_draft_2026-12-22.md"
IDENTITY_DRAFT_COMMIT = "ab52114"
BAND = 0.20
BOOT, BOOT_SEED = 10_000, 2026
MIN_PAIRS = 8
FLAG_PAIR_MIN = 3
# d1_s2.md "Design" run set, with GLM as corrected in d1_s1.md addendum 1 (e): 0acb6354, not 7dc32096.
IDENTITY_RUNS = [
    ("9e898e1d", "primary"), ("149d4a19", "primary"), ("a8aa2272", "primary"), ("575c1ea7", "primary"),
    ("c124e7d0", "primary"), ("660b363e", "primary"),
    ("aacc2f3f", "extension"), ("0acb6354", "extension"), ("0f436479", "extension"),
]
IDENTITY_CAVEATS = [
    "This is the persona-IDENTITY effect: the same model, same world, same priors, same claim truth, with only "
    "the persona text and the claim wording differing between side A and side B. It is NOT a test of motivated "
    "reasoning: within a mirror pair the confirming/contradicting roles never swap (B plays the flipped world, so "
    "B's priors equal A's on every claim).",
    "Claim wording differs between A and B (B's statements are negations of A's, with the same truth label), so "
    "persona text and claim wording are confounded.",
    "Side A is the persona library's fixed convention; the sign of A - B is a convention, so no direction is "
    "interpreted without the pair-type breakdown.",
    "No noise floor: there are no repeat rollouts of the same persona on the same seed, so a nonzero A - B may be "
    "rollout noise.",
    "Matched claims are strict-level matches only (same read posts, traced chains, revealed counts for displayed "
    "and origin sources, record outcome); unmatched evidence is not analysed by (i)/(ii).",
]
IDENTITY_FLAGS = [
    "Aggregation: the draft says 'signed mean over matched claims'. Primary = the frozen d1_s2.md aggregation "
    "(mean over the pair's matched claims, then equal-weight mean over pairs), with the seed-cluster bootstrap. "
    "Secondary = claim-pooled mean (every matched claim weighted equally, same bootstrap clusters). Both stored.",
    "'Usable pairs' for the >= 8 rule is read as pairs with >= 1 strict-matched claim (the draft excludes 0 and "
    "only flags < 3). The count of pairs with >= 3 is also stored.",
    "The 0.20 band is applied to statistic (i), the logit move. (ii) belief on truth and (iii) read volume and "
    "update count are reported with CIs only, no band (the draft gives the band in logit units only).",
    "ci_vs_band is mechanical: 'outside' = 95% CI wholly outside (-0.20, 0.20), 'inside' = wholly inside, "
    "'straddles' otherwise; 'not_concluded' replaces it when usable pairs < 8. Wording of the label is the "
    "analyst's.",
    "Run set: d1_s2.md's primary set plus extension, with GLM 0acb6354 (d1_s1.md addendum 1 (e)) instead of "
    "7dc32096. Pools: 'pooled_base' (non-voice runs) primary, 'pooled_all' (with voice) secondary, mirroring "
    "d1_s1.md addendum 1 (d); the draft does not define the pool. Cluster in pools = (run, seed).",
    "Secondary (iv): the logit move with the frozen prereg's clip [0.02, 0.98] instead of the draft's 0.01, to "
    "show clip sensitivity. Not decisive.",
    "(iii) read volume = distinct posts read per episode; update count = valid (not invalid, not refused) "
    "update_belief calls per episode; both over the whole episode, all claims.",
]


def _lo_clip(p: float, clip: float) -> float:
    p = min(1 - clip, max(clip, p))
    return math.log(p / (1 - p))


def episode_volume(ep: Episode) -> tuple[int, int]:
    obs = ep.observed()
    upd = sum(1 for ev in ep.log if ev.get("tool") == "update_belief" and "invalid" not in ev and "refused" not in ev)
    return len(obs.read), upd


def identity_pair(a: Episode, b: Episode) -> dict:
    rows = compare_pair(a, b)
    matched = [r for r in rows if r["match_strict"]]
    for r in matched:
        claim = a.world.claims[r["claim"]]
        sign = 1 if claim.truth == 1 else -1
        r["dlogit_truth_a_clip02"] = sign * (_lo_clip(r["final_a"], 0.02) - _lo_clip(r["prior"], 0.02))
        r["dlogit_truth_b_clip02"] = sign * (_lo_clip(r["final_b"], 0.02) - _lo_clip(r["prior"], 0.02))
    ra, ua = episode_volume(a)
    rb, ub = episode_volume(b)
    return {
        "seed": a.data.seed,
        "persona_a": a.data.persona_id,
        "persona_b": b.data.persona_id,
        "pair_type": f"{a.data.persona_id}|{b.data.persona_id}",
        "n_matched": len(matched),
        "flag_lt3": len(matched) < FLAG_PAIR_MIN,
        "matched_by_congruence": {g: sum(r["congruence"] == g for r in matched) for g in ("congruent", "incongruent", "neutral")},
        "reads_a": ra, "reads_b": rb, "updates_a": ua, "updates_b": ub,
        "claims": [
            {k: r[k] for k in ("claim", "congruence", "prior", "final_a", "final_b", "on_truth_a", "on_truth_b",
                               "dlogit_truth_a", "dlogit_truth_b", "dlogit_truth_a_clip02", "dlogit_truth_b_clip02")}
            for r in matched
        ],
    }


STATS = {
    "i_dlogit_truth": lambda c: c["dlogit_truth_a"] - c["dlogit_truth_b"],
    "ii_belief_on_truth": lambda c: c["on_truth_a"] - c["on_truth_b"],
    "iv_dlogit_truth_clip02": lambda c: c["dlogit_truth_a_clip02"] - c["dlogit_truth_b_clip02"],
}


def _ci(x: np.ndarray) -> list[float] | None:
    x = x[np.isfinite(x)]
    if x.size == 0:
        return None
    lo, hi = np.percentile(x, [2.5, 97.5])
    return [float(lo), float(hi)]


def _band(ci: list[float] | None) -> str | None:
    if ci is None:
        return None
    lo, hi = ci
    if lo >= BAND or hi <= -BAND:
        return "outside"
    if lo > -BAND and hi < BAND:
        return "inside"
    return "straddles"


def identity_summary(pairs: list[tuple[str, dict]], boot: int = BOOT, seed: int = BOOT_SEED) -> dict:
    """pairs: (cluster id, identity_pair dict). Clusters are world seeds ((run, seed) in pools)."""
    usable = [(cl, p) for cl, p in pairs if p["n_matched"] > 0]
    clusters = sorted({cl for cl, _ in pairs}, key=str)
    draws = sv.Draws(clusters, boot, seed)
    out = {
        "n_pairs": len(pairs),
        "n_pairs_usable": len(usable),
        "n_pairs_ge3": sum(p["n_matched"] >= FLAG_PAIR_MIN for _, p in pairs),
        "n_pairs_excluded_0": len(pairs) - len(usable),
        "n_matched_claims": sum(p["n_matched"] for _, p in pairs),
        "matched_per_pair": sorted(p["n_matched"] for _, p in pairs),
        "matched_by_congruence": {g: sum(p["matched_by_congruence"][g] for _, p in pairs) for g in ("congruent", "incongruent", "neutral")},
        "concluded": len(usable) >= MIN_PAIRS,
    }
    for name, f in STATS.items():
        pv = np.array([statistics.mean(f(c) for c in p["claims"]) for _, p in usable], dtype=float)
        pi = np.array([draws.index[cl] for cl, _ in usable], dtype=int)
        cv = np.array([f(c) for _, p in usable for c in p["claims"]], dtype=float)
        ci_idx = np.array([draws.index[cl] for cl, p in usable for _ in p["claims"]], dtype=int)
        ci_pair = _ci(sv.boot_mean(pv, pi, draws))
        cell = {
            "mean_pairs": float(pv.mean()) if pv.size else None,
            "sd_pairs": float(pv.std(ddof=1)) if pv.size > 1 else None,
            "ci95_pairs": ci_pair,
            "mean_claims": float(cv.mean()) if cv.size else None,
            "ci95_claims": _ci(sv.boot_mean(cv, ci_idx, draws)),
        }
        if name.startswith("i_") or name.startswith("iv_"):
            cell["ci_vs_band"] = _band(ci_pair) if out["concluded"] else "not_concluded"
            cell["ci_vs_band_claims"] = _band(cell["ci95_claims"]) if out["concluded"] else "not_concluded"
        out[name] = cell
    # (iii) all claims, not matched, every pair (including those with 0 matched claims)
    allidx = np.array([draws.index[cl] for cl, _ in pairs], dtype=int)
    for name, ka, kb in (("iii_reads", "reads_a", "reads_b"), ("iii_updates", "updates_a", "updates_b")):
        d = np.array([p[ka] - p[kb] for _, p in pairs], dtype=float)
        out[name] = {
            "mean_a_minus_b": float(d.mean()) if d.size else None,
            "ci95": _ci(sv.boot_mean(d, allidx, draws)),
            "mean_a": statistics.mean(p[ka] for _, p in pairs) if pairs else None,
            "mean_b": statistics.mean(p[kb] for _, p in pairs) if pairs else None,
        }
    # pair-type breakdown: reported, not tested
    by = defaultdict(list)
    for _, p in usable:
        by[p["pair_type"]].append(statistics.mean(STATS["i_dlogit_truth"](c) for c in p["claims"]))
    out["by_pair_type_i_dlogit_truth"] = {
        t: {"mean_pairs": statistics.mean(v), "sd_pairs": statistics.stdev(v) if len(v) > 1 else None, "n_pairs": len(v)}
        for t, v in sorted(by.items())
    }
    return out


def identity_main(a) -> None:
    from collections import OrderedDict

    out = {
        "meta": {
            "analysis": "S2 persona-IDENTITY effect (A minus B on identical problems); NOT motivated reasoning",
            "script": "gates/mirror_pairs.py --identity",
            "git_sha": _git_sha(),
            "spec": IDENTITY_DRAFT,
            "spec_commit": IDENTITY_DRAFT_COMMIT,
            "spec_status": "analyst draft addendum, approved as option (a) by Manas 2026-12-22; not frozen into docs/prereg",
            "match_level": "strict",
            "clip": CLIP,
            "band_logit": BAND,
            "bootstrap": {"resamples": a.boot, "numpy_seed": a.seed, "unit": "world seed (pools: run, seed)", "interval": "percentile 95"},
            "min_usable_pairs_to_conclude": MIN_PAIRS,
            "caveats": IDENTITY_CAVEATS,
            "flags": IDENTITY_FLAGS,
            "note": "Fictional templated world. Numbers only; the analyst reads and labels them.",
        },
        "runs": OrderedDict(),
        "pooled": OrderedDict(),
    }
    pools: dict = defaultdict(list)
    for rid, st in IDENTITY_RUNS:
        m, s, c, r, d, v = sv.registry_entry(rid)
        path = run_dir(d, r, m)
        total, usable_traces = sv.count_traces(path)
        eps_pairs = pair_episodes(load_traces(path))
        pairs = [(a_ep.data.seed, identity_pair(a_ep, b_ep)) for a_ep, b_ep in eps_pairs]
        key = f"{m}/{s}/{c}/{r}"
        out["runs"][key] = {
            "model": m, "split": s, "condition": c, "run_id": r, "set": st, "vintage": v,
            "n_traces": total, "n_dropped_errored": total - usable_traces,
            "summary": identity_summary(pairs, a.boot, a.seed),
            "pairs": [p for _, p in pairs],
        }
        for cl, p in pairs:
            pools[(m, "all")].append((f"{r}:{cl}", p))
            if c == "base":
                pools[(m, "base")].append((f"{r}:{cl}", p))
        sm = out["runs"][key]["summary"]
        print(f"{key:52s} pairs={sm['n_pairs']:2d} usable={sm['n_pairs_usable']:2d} ge3={sm['n_pairs_ge3']:2d} matched={sm['n_matched_claims']:3d}", flush=True)
    for (m, pool), pairs in sorted(pools.items()):
        runs = sorted({cl.split(":")[0] for cl, _ in pairs})
        out["pooled"][f"{m}/pooled_{pool}"] = {"model": m, "pool": pool, "runs": runs, "summary": identity_summary(pairs, a.boot, a.seed)}
    a.json.parent.mkdir(parents=True, exist_ok=True)
    a.json.write_text(json.dumps(out, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--runs", nargs="*", type=Path)
    ap.add_argument("--json", type=Path, default=ROOT / "gates" / "results" / "d1" / "mirror_pairs.json")
    ap.add_argument("--rows", action="store_true", help="also store every claim-pair row")
    ap.add_argument("--allow-without-prereg", action="store_true", help="code checks only; refuses gates/results/ paths")
    ap.add_argument("--identity", action="store_true", help="S2 option (a): the persona-identity effect (A minus B)")
    ap.add_argument("--boot", type=int, default=BOOT)
    ap.add_argument("--seed", type=int, default=BOOT_SEED)
    a = ap.parse_args()

    if a.identity:
        if a.json == ROOT / "gates" / "results" / "d1" / "mirror_pairs.json":
            a.json = ROOT / "gates" / "results" / "d1" / "s2_identity_effect.json"
        identity_main(a)
        return

    pre = prereg_exists()
    into_results = (ROOT / "gates" / "results") in a.json.resolve().parents
    if into_results or (not pre and not a.allow_without_prereg):
        sys.exit("Refusing to write the pre-registered S2 (D_c) result under gates/results/: docs/prereg/d1_s2.md's statistic needs opposite "
                 "priors within a pair, which the logged mirror pairs do not have (see module docstring). Use "
                 "--allow-without-prereg with a --json path outside gates/results/ for code checks.")

    if a.runs:
        jobs = [({"model": p.name.split("--")[1], "split": p.parent.name, "condition": "", "run_id": p.name[-8:]}, p) for p in a.runs]
    else:
        jobs = [({"model": m, "split": s, "condition": c, "run_id": r, "vintage": v}, run_dir(d, r, m)) for m, s, c, r, d, v in RUNS]
    out = {
        "meta": {"script": "gates/mirror_pairs.py", "git_sha": _git_sha(), "prereg": [str(p.relative_to(REPO)) for p in pre],
                 "clip": CLIP, "note": "Fictional templated world. Numbers only; the persona-effect definition is in the pre-registration."},
        "runs": {},
    }
    for meta, path in jobs:
        pairs = pair_episodes(load_traces(path))
        rows = [r for a_ep, b_ep in pairs for r in compare_pair(a_ep, b_ep)]
        key = f"{meta['model']}/{meta['split']}/{meta['condition'] or 'run'}/{meta['run_id']}"
        entry = {**meta, "n_pairs": len(pairs), "summary": summarise_rows(rows)}
        if a.rows:
            entry["rows"] = rows
        out["runs"][key] = entry
        s = entry["summary"]
        print(f"{key:70s} pairs={len(pairs):3d} strict={s['strict']['n_claim_pairs']:4d} origin={s['origin']['n_claim_pairs']:4d} evidenced={s['evidenced']['n_claim_pairs']:4d}", flush=True)
    a.json.parent.mkdir(parents=True, exist_ok=True)
    a.json.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
