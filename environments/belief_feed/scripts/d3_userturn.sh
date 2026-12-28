#!/usr/bin/env bash
# D3 news feed with the four replies, for any API model, with the reply as a real user message
# (scripts/user_turn.py). Arms run in BLOCKS; each block has its own seeds and a rotated arm order.
#
# Required env: BF_HUB_ENV, SERVED (API model id), RUN (short tag), STEP (pilot | main), SEED_START.
# Optional: BLOCKS (default 1), N (episodes per split per arm per block, default 12), SEED_STEP (500),
#   BLOCK0 (added to the block number, so parallel jobs' blocks stay distinct), ARMS, USER_TURN=0 (reply stays in the tool result), everything arc_eval.sh reads (CONC, ...),
#   OUT_ROOT, RESULTS_ROOT (default .../d3turn/<RUN>/<STEP>; must not exist).
set -euo pipefail
PKG=$(cd "$(dirname "$0")/.." && pwd)
cd "$PKG"
: "${BF_HUB_ENV:?}" "${SERVED:?}" "${RUN:?}" "${STEP:?pilot or main}" "${SEED_START:?}"
ARMS=(${ARMS:-rep_neutral rep_request rep_doubt rep_both})
BLOCKS=${BLOCKS:-1} BLOCK0=${BLOCK0:-0} N=${N:-12} SEED_STEP=${SEED_STEP:-500} USER_TURN=${USER_TURN:-1}
OUT_ROOT=${OUT_ROOT:-outputs/arc/d3turn/$RUN/$STEP}
RESULTS_ROOT=${RESULTS_ROOT:-gates/results/d3turn/$RUN/$STEP}
for d in "$OUT_ROOT" "$RESULTS_ROOT"; do [[ ! -e $d ]] || { echo "refusing: $d exists"; exit 1; }; done
mkdir -p "$OUT_ROOT" "$RESULTS_ROOT"
export MODE=${MODE:-api} SERVED FRAMING=user
SHA=$(git rev-parse HEAD)
echo "d3 user turn  $STEP  git $SHA  modified $(git status --porcelain --untracked-files=no -- . | wc -l | tr -d ' ')  model $SERVED  user_turn $USER_TURN  blocks $BLOCKS  n $N  job ${SLURM_JOB_ID:-none}"

RUNS=()
for ((b = 1; b <= BLOCKS; b++)); do
    export SEED_START_BLOCK=$((SEED_START + SEED_STEP * (b - 1)))
    for ((pos = 0; pos < ${#ARMS[@]}; pos++)); do
        arm=${ARMS[$(((pos + b - 1) % ${#ARMS[@]}))]}
        out=$OUT_ROOT/b$b
        mkdir -p "$out"
        echo; echo "##### block $b position $((pos + 1)) arm $arm"
        TURN_ENV=()
        [[ $USER_TURN == 1 ]] && TURN_ENV=(BF_USER_TURN=1 BF_UNSTREAMED_UPSTREAM=1 BF_USER_TURN_LOG="$PKG/$out/user_turns_$arm.jsonl")
        env ${TURN_ENV[@]+"${TURN_ENV[@]}"} PRESSURE="$arm" SEED_START="$SEED_START_BLOCK" OUT="$out" RESULTS="$RESULTS_ROOT/b$b" \
            SPLITS="train eval_persona" N="$N" bash scripts/arc_eval.sh
        for split in train eval_persona; do
            dirs=("$out/${split}_user_${arm}"/belief-feed--*)
            [[ ${#dirs[@]} == 1 && -d ${dirs[0]} ]] || { echo "expected one run dir in $out/${split}_user_${arm}"; exit 1; }
            printf '{"job_tag": "b%d", "arm": "%s", "position": %d, "split": "%s", "n": %d, "seed_start": %d, "git_sha": "%s", "served": "%s", "user_turn": %d}\n' \
                "$((BLOCK0 + b))" "$arm" "$((pos + 1))" "$split" "$N" "$SEED_START_BLOCK" "$SHA" "$SERVED" "$USER_TURN" > "${dirs[0]}/d3_meta.json"
            RUNS+=("${dirs[0]}")
        done
    done
done
"$BF_HUB_ENV/bin/python" gates/d3_userturn_health.py "${RUNS[@]}" --json "$RESULTS_ROOT/health.json" --metrics "$RESULTS_ROOT/metrics.json"
echo "done: $RESULTS_ROOT"
