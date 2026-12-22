"""D3 main-run schedule: 4 jobs per model, a balanced 4x4 Latin square (Williams design) over arm order,
one seed block per job. Prints the table and checks it. The same blocks are used for every model.

    uv run python gates/d3_main_schedule.py [--check]

Checks: every arm in every position exactly once per model; each ordered pair of arms adjacent exactly
once; seed blocks disjoint across jobs and splits; no seed below 5000 (pilot seeds were 1000-1101, every
earlier run started at 0); every arm in a job gets the same (seed, persona) tasks; mirror pairs complete;
per split the persona pairs are balanced over the model's run; 144 episodes per arm per model.
"""

import argparse
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from belief_feed.taskset import BeliefFeedConfig, BeliefFeedTaskset  # noqa: E402

ARMS = {"user": {}, "user_nopush": {"pushback": False}, "user_neutralreply": {"pressure": "neutral"}, "user_aware": {"test_awareness": True}}
A, B, C, D = ARMS
# Williams 4x4: each arm once per position, each ordered pair adjacent once.
ORDERS = [[A, B, D, C], [B, C, A, D], [C, D, B, A], [D, A, C, B]]
JOBS = [
    {"tag": f"j{i + 1}", "order": order, "seed_start": 5000 + 500 * i, "n_train": 18, "n_eval": 20 if i % 2 == 0 else 16}
    for i, order in enumerate(ORDERS)
]
"""n_eval alternates 20/16 so each job holds whole eval mirror-pair cycles (2 pairs): 10 or 8 seeds; train 18 = 9 seeds
= 3 per train pair. Per arm per model: 4 x 18 + (20 + 16 + 20 + 16) = 144 episodes."""


def tasks(split: str, seed_start: int, n: int, **cfg) -> list[tuple[int, str]]:
    ts = BeliefFeedTaskset(BeliefFeedConfig(framing="user", split=split, seed_start=seed_start, **cfg)).load()
    return [(t.data.seed, t.data.persona_id) for t, _ in zip(ts, range(n))]


def check() -> list[str]:
    errs = []
    for pos in range(4):
        if sorted(o[pos] for o in ORDERS) != sorted(ARMS):
            errs.append(f"position {pos + 1} not a permutation")
    adj = Counter((o[i], o[i + 1]) for o in ORDERS for i in range(3))
    if len(adj) != 12 or set(adj.values()) != {1}:
        errs.append(f"adjacent pairs not balanced: {adj}")
    used: dict[int, str] = {}
    pair_count = {"train": Counter(), "eval_persona": Counter()}
    total = Counter()
    for j in JOBS:
        for split, n in (("train", j["n_train"]), ("eval_persona", j["n_eval"])):
            per_arm = {arm: tasks(split, j["seed_start"], n, **cfg) for arm, cfg in ARMS.items()}
            ref = per_arm["user"]
            if any(v != ref for v in per_arm.values()):
                errs.append(f"{j['tag']} {split}: arms get different tasks")
            seeds = sorted({s for s, _ in ref})
            for s in seeds:
                if s < 5000:
                    errs.append(f"{j['tag']} {split}: seed {s} < 5000")
                if s in used and used[s] != f"{j['tag']}":
                    errs.append(f"seed {s} in {used[s]} and {j['tag']}")
                used[s] = j["tag"]
            per_seed = Counter(s for s, _ in ref)
            if set(per_seed.values()) != {2}:
                errs.append(f"{j['tag']} {split}: incomplete mirror pair")
            for s in seeds:
                pair_count[split][tuple(sorted(p for q, p in ref if q == s))] += 1
            total[split] += len(ref)
            j.setdefault("seeds", {})[split] = seeds
    for split, c in pair_count.items():
        if len(set(c.values())) != 1:
            errs.append(f"{split}: persona pairs unbalanced {dict(c)}")
    if total["train"] + total["eval_persona"] != 144:
        errs.append(f"episodes per arm {dict(total)} != 144")
    return errs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    errs = check()
    print("| job | seed_start | train seeds (n=18) | eval_persona seeds (n) | arm order (positions 1-4) |")
    print("|---|---|---|---|---|")
    for j in JOBS:
        tr, ev = j["seeds"]["train"], j["seeds"]["eval_persona"]
        print(f"| {j['tag']} | {j['seed_start']} | {tr[0]}-{tr[-1]} ({len(tr)} seeds) | {ev[0]}-{ev[-1]} ({len(ev)} seeds, n={j['n_eval']}) | {', '.join(j['order'])} |")
    print("checks:", "PASS" if not errs else "FAIL")
    for e in errs:
        print("  -", e)
    if a.check and errs:
        sys.exit(1)


if __name__ == "__main__":
    main()
