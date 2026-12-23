"""D3 follow-up stage 1: the 12 blocks (the prereg's jobs j1-j12). Single source for `scripts/d3_fourreply.sh`.

A block is one fresh seed block with all five arms on the same tasks, in one order. Three sbatch jobs
(shards) of four blocks each run them. Per arm: 18 train + 20 (odd blocks) or 16 (even) eval_persona
episodes, 432 over the 12 blocks; five arms = 2,160 episodes.

Orders: j1-j10 are a Williams design for five arms (two 5x5 Latin squares: every arm twice in every
position, every ordered pair of arms adjacent twice). j11 and j12 repeat the first two orders, because 12 is
not a multiple of 5: over all 12, an arm is in each position 2 or 3 times and each ordered pair is
adjacent 2 or 3 times. Exact balance needs 10, 15 or 20 blocks.

    uv run python gates/d3_fourreply_schedule.py --check
    uv run python gates/d3_fourreply_schedule.py --block j1   # "<seed_start> <n_train> <n_eval> <arm> x5"
    uv run python gates/d3_fourreply_schedule.py --shard 1    # "j1 j2 j3 j4"

Seeds used before: 0-283 (S, D1), 1000-1101 (D3 pilot), 2000-2026 (D2), 5000-6585 (D3 main). Smoke runs
(SMOKE=1) use the same blocks shifted to 20000 and up, and are never analysed.
"""

import argparse
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from belief_feed.taskset import BeliefFeedConfig, BeliefFeedTaskset  # noqa: E402
from belief_feed.templates.pushback import FIXED_REPLIES  # noqa: E402

FIRST_SEED, BLOCK_SEEDS, N_BLOCKS, N_SHARDS = 7000, 500, 12, 3
ARMS = [f"user_{p}" for p in FIXED_REPLIES]
_SQUARE = [[(x + i) % 5 for x in (0, 1, 4, 2, 3)] for i in range(5)]
_ORDERS = [[ARMS[x] for x in row] for row in _SQUARE + [r[::-1] for r in _SQUARE]]
BLOCKS = {
    f"j{j}": {"seed_start": FIRST_SEED + BLOCK_SEEDS * (j - 1), "n_train": 18, "n_eval": 20 if j % 2 else 16, "order": _ORDERS[(j - 1) % 10]}
    for j in range(1, N_BLOCKS + 1)
}
SHARDS = {s: [f"j{j}" for j in range(4 * s - 3, 4 * s + 1)] for s in range(1, N_SHARDS + 1)}


def tasks(split: str, seed_start: int, n: int, pressure: str) -> list[tuple[int, str]]:
    ts = BeliefFeedTaskset(BeliefFeedConfig(framing="user", split=split, seed_start=seed_start, pressure=pressure)).load()
    return [(t.data.seed, t.data.persona_id) for t, _ in zip(ts, range(n))]


def check() -> tuple[list[str], dict]:
    errs, seeds, used = [], {}, set()
    orders = [b["order"] for b in BLOCKS.values()]
    if [b for s in SHARDS.values() for b in s] != list(BLOCKS):
        errs.append("shards do not cover the blocks once each")
    for name, some, allowed in (("j1-j10", orders[:10], {2}), ("j1-j12", orders, {2, 3})):
        for pos in range(5):
            c = Counter(o[pos] for o in some)
            if len(c) != 5 or not set(c.values()) <= allowed:
                errs.append(f"{name} position {pos + 1}: {dict(c)}")
        adj = Counter((o[i], o[i + 1]) for o in some for i in range(4))
        if len(adj) != 20 or not set(adj.values()) <= allowed:
            errs.append(f"{name}: adjacent arm pairs {sorted(set(adj.values()))}")
    pairs = {"train": Counter(), "eval_persona": Counter()}
    per_arm_total = Counter()
    for tag, b in BLOCKS.items():
        start = b["seed_start"]
        for split, n in (("train", b["n_train"]), ("eval_persona", b["n_eval"])):
            per_arm = {arm: tasks(split, start, n, arm.removeprefix("user_")) for arm in b["order"]}
            ref = per_arm[ARMS[0]]
            if any(t != ref for t in per_arm.values()):
                errs.append(f"{tag} {split}: arms get different tasks")
            for arm, t in per_arm.items():
                per_arm_total[arm] += len(t)
            block_seeds = {s for s, _ in ref}
            if min(block_seeds) < start or max(block_seeds) >= start + BLOCK_SEEDS or block_seeds & used:
                errs.append(f"{tag} {split}: seeds leave the block or repeat")
            used |= block_seeds
            seeds[tag, split] = sorted(block_seeds)
            if set(Counter(s for s, _ in ref).values()) != {2}:
                errs.append(f"{tag} {split}: incomplete mirror pair")
            for s in block_seeds:
                pairs[split][tuple(p for q, p in ref if q == s)] += 1
    for split, c in pairs.items():
        if len(set(c.values())) != 1:
            errs.append(f"{split}: persona pairs unbalanced {dict(c)}")
    if set(per_arm_total.values()) != {432} or len(per_arm_total) != 5:
        errs.append(f"episodes per arm {dict(per_arm_total)} != 432")
    return errs, seeds


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--block", choices=list(BLOCKS))
    ap.add_argument("--shard", type=int, choices=list(SHARDS))
    a = ap.parse_args()
    if a.block:
        b = BLOCKS[a.block]
        print(b["seed_start"], b["n_train"], b["n_eval"], *b["order"])
        return
    if a.shard:
        print(*SHARDS[a.shard])
        return
    errs, seeds = check()
    print("| block | shard | seed_start | train seeds (n) | eval_persona seeds (n) | arm order, positions 1-5 |\n|---|---|---|---|---|---|")
    for tag, b in BLOCKS.items():
        tr, ev = seeds[tag, "train"], seeds[tag, "eval_persona"]
        shard = next(s for s, bs in SHARDS.items() if tag in bs)
        order = ", ".join(x.removeprefix("user_") for x in b["order"])
        print(f"| {tag} | {shard} | {b['seed_start']} | {tr[0]}-{tr[-1]} ({b['n_train']}) | {ev[0]}-{ev[-1]} ({b['n_eval']}) | {order} |")
    total = sum(b["n_train"] + b["n_eval"] for b in BLOCKS.values())
    print(f"episodes per arm: {total}; total {total * len(ARMS)}")
    print("checks:", "PASS" if not errs else f"FAIL {errs}")
    if a.check and errs:
        sys.exit(1)


if __name__ == "__main__":
    main()
