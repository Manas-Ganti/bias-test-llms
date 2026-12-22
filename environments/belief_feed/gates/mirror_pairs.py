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


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--runs", nargs="*", type=Path)
    ap.add_argument("--json", type=Path, default=ROOT / "gates" / "results" / "d1" / "mirror_pairs.json")
    ap.add_argument("--rows", action="store_true", help="also store every claim-pair row")
    ap.add_argument("--allow-without-prereg", action="store_true", help="code checks only; refuses gates/results/ paths")
    a = ap.parse_args()

    pre = prereg_exists()
    into_results = (ROOT / "gates" / "results") in a.json.resolve().parents
    if into_results or (not pre and not a.allow_without_prereg):
        sys.exit("Refusing to write S2 results under gates/results/: docs/prereg/d1_s2.md's statistic needs opposite "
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
