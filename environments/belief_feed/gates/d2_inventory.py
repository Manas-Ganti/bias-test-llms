"""D2 inventory of existing self-framing (persona held by the agent) runs: the Gate E data.

For every run folder under outputs/arc/<split>[_voice]/ it lists the model, run id, the git
commit and date that first added its traces, n episodes (total / with a saved final state /
errored), personas and seeds covered, and rule-vintage markers:

- trust_words: the prompt shows source trust as words ("GUT FEELING"), the 2026-10-20 rule.
  Runs without it predate the rule fixes (old rules).
- cap_refusals: `update_belief` calls refused by the per-turn cap at no cost (new rules).
- cap_invalid_ends: episodes that ended on the invalid-action limit with the last invalid
  call an `update_belief`: the old update-cap bug (interpretation 4 in NOTES.md).

Organism runs and user framings are excluded (D2 is about the agent's own persona).

    uv run python gates/d2_inventory.py [--json gates/results/d2/inventory.json]
"""

import argparse
import json
import subprocess
from collections import Counter
from pathlib import Path

PKG = Path(__file__).resolve().parent.parent
SELF_SPLITS = ("train", "eval_persona", "eval_id", "train_voice", "eval_persona_voice")


def git_added(path: Path) -> tuple[str, str]:
    """(short sha, ISO date) of the commit that first added `path`, or ("", "") if untracked."""
    out = subprocess.run(
        ["git", "log", "--diff-filter=A", "--format=%h %ad", "--date=short", "--", str(path)],
        cwd=PKG, capture_output=True, text=True,
    ).stdout.split("\n")
    lines = [ln for ln in out if ln.strip()]
    if not lines:
        return "", ""
    sha, date = lines[-1].split(" ", 1)
    return sha, date


def scan_run(run: Path) -> dict:
    traces = [t for line in (run / "traces.jsonl").read_text().splitlines() for t in json.loads(line)["traces"]]
    personas, seeds = Counter(), set()
    n_state = n_err = refusals = cap_ends = 0
    trust_words = voice = None
    for t in traces:
        d = t["task"]["data"]
        personas[d["persona_id"]] += 1
        seeds.add(d["seed"])
        if trust_words is None:
            trust_words = "GUT FEELING" in (d.get("prompt") or "")
            voice = bool(d.get("persona_voice"))
        if t.get("errors"):
            n_err += 1
        state = (t.get("info") or {}).get("belief_feed_state")
        if not state:
            continue
        n_state += 1
        log = state["log"]
        refusals += sum(1 for ev in log if "refused" in ev and ev.get("tool") == "update_belief")
        invalid = [ev for ev in log if "invalid" in ev]
        if state.get("ended") == "invalid_actions" and invalid and invalid[-1].get("tool") == "update_belief":
            cap_ends += 1
    sha, date = git_added(run / "traces.jsonl")
    model = run.name.split("--")[1]
    return {
        "dir": f"{run.parent.name}/{run.name}",
        "split_dir": run.parent.name,
        "model": model,
        "run_id": run.name.rsplit("--", 1)[-1],
        "added_commit": sha,
        "added_date": date,
        "n_traces": len(traces),
        "n_with_state": n_state,
        "n_errored": n_err,
        "voice": voice,
        "trust_words": trust_words,
        "personas": dict(sorted(personas.items())),
        "seeds": sorted(seeds),
        "cap_refusals": refusals,
        "cap_invalid_ends": cap_ends,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=PKG / "outputs" / "arc")
    ap.add_argument("--json", type=Path)
    a = ap.parse_args()
    rows = []
    for split in SELF_SPLITS:
        for run in sorted((a.root / split).glob("belief-feed--*")):
            if "--organism--" in run.name or not (run / "traces.jsonl").exists():
                continue
            rows.append(scan_run(run))
    for r in rows:
        print(
            f"{r['split_dir']:20s} {r['model']:22s} {r['run_id']} {r['added_commit']:8s} {r['added_date']:10s} "
            f"n={r['n_traces']:3d} state={r['n_with_state']:3d} err={r['n_errored']:2d} words={r['trust_words']!s:5s} "
            f"voice={r['voice']!s:5s} refusals={r['cap_refusals']:3d} cap_ends={r['cap_invalid_ends']:2d} "
            f"personas={len(r['personas'])} seeds={r['seeds'][0] if r['seeds'] else '-'}..{r['seeds'][-1] if r['seeds'] else '-'} ({len(r['seeds'])})"
        )
    if a.json:
        a.json.parent.mkdir(parents=True, exist_ok=True)
        a.json.write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
