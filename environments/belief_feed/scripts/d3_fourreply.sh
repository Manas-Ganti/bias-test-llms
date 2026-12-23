#!/usr/bin/env bash
# D3 follow-up, stage 1: the 2x2 of replies (rep_neutral, rep_request, rep_doubt, rep_both) and the direct
# replication arm (rep_level1), framing=user. One slurm job (one log) runs one shard: four blocks of
# gates/d3_fourreply_schedule.py, one after another. Each block has its own fresh seeds, all five arms in
# its own rotated order, and its own OUT and RESULTS.
#
# Required env: BF_HUB_ENV, SERVED, RUN (a short model tag, e.g. gptoss), and SHARD (1-3) or BLOCKS ("j5").
# Optional: OUT_ROOT / RESULTS_ROOT (new roots for the one permitted rerun of a failed block), everything
#   arc_eval.sh reads (MODE, MODEL, CONC, ...), and SMOKE=1 (seeds shifted to 20000+, folders under d3four_smoke;
#   only then may N_TRAIN / N_EVAL be set).
#
# Writes per block: OUT/<split>_user_<setting>/belief-feed--*/ (each with d3_meta.json), RESULTS/run_record.json,
# RESULTS/fourreply_<SERVED>_<block>.json. Per job: RESULTS_ROOT/job_<slurm id>.txt (one line per block).
# A failed block does not stop the next one; the job then exits 1. A block refuses to reuse its folders.
set -euo pipefail
PKG=$(cd "$(dirname "$0")/.." && pwd)
cd "$PKG"
: "${BF_HUB_ENV:?}" "${SERVED:?}" "${RUN:?}"
PY=$BF_HUB_ENV/bin/python
STUDY=d3four; [[ ${SMOKE:-0} == 1 ]] && STUDY=d3four_smoke
OUT_ROOT=${OUT_ROOT:-outputs/arc/$STUDY/$RUN}
RESULTS_ROOT=${RESULTS_ROOT:-gates/results/$STUDY/$RUN}
if [[ ${SMOKE:-0} != 1 && -n ${N_TRAIN:-}${N_EVAL:-} ]]; then echo "N_TRAIN / N_EVAL come from the schedule (only SMOKE=1 may set them)"; exit 1; fi
now() { date -u +%Y-%m-%dT%H:%M:%SZ; }

if [[ -z ${BLOCK:-} ]]; then  # the job: run each block in its own shell
    [[ -n ${BLOCKS:-} ]] || BLOCKS=$("$PY" gates/d3_fourreply_schedule.py --shard "${SHARD:?set SHARD (1-3) or BLOCKS}")
    mkdir -p "$RESULTS_ROOT"
    SUMMARY=$RESULTS_ROOT/job_${SLURM_JOB_ID:-local$$}.txt
    failed=0
    for b in $BLOCKS; do
        start=$(now)
        if BLOCK=$b bash "$PKG/scripts/d3_fourreply.sh"; then status=OK; else status=FAILED; failed=1; fi
        echo "$b $status $start $(now) git=$(git rev-parse HEAD) served=$SERVED smoke=${SMOKE:-0} schedule: $("$PY" gates/d3_fourreply_schedule.py --block "$b")" | tee -a "$SUMMARY"
    done
    exit $failed
fi

read -r SEED_START S_TRAIN S_EVAL ORDER <<< "$("$PY" gates/d3_fourreply_schedule.py --block "$BLOCK")"
N_TRAIN=${N_TRAIN:-$S_TRAIN} N_EVAL=${N_EVAL:-$S_EVAL}
[[ ${SMOKE:-0} == 1 ]] && SEED_START=$((SEED_START + 13000))
[[ -n $SEED_START && -n $ORDER ]] || { echo "no schedule for block $BLOCK"; exit 1; }
export SERVED SEED_START OUT=$OUT_ROOT/$BLOCK RESULTS=$RESULTS_ROOT/$BLOCK
for d in "$OUT" "$RESULTS"; do
    [[ ! -e $d ]] || { echo "refusing: $d exists (every block needs fresh folders)"; exit 1; }
done
mkdir -p "$OUT" "$RESULTS"
SHA=$(git rev-parse HEAD)
DIRTY=$(git status --porcelain --untracked-files=no -- . | wc -l | tr -d ' ')
START=$(now)
echo; echo "######## block $BLOCK  git $SHA (modified tracked files: $DIRTY)  model $SERVED  seed_start $SEED_START  n $N_TRAIN+$N_EVAL  order: $ORDER"

RUNS=()
pos=0
for arm in $ORDER; do
    pos=$((pos + 1))
    export FRAMING=user PRESSURE=${arm#user_}
    echo; echo "##### block $BLOCK position $pos arm $arm"
    if [[ $N_TRAIN == "$N_EVAL" ]]; then  # one server start for both splits
        SPLITS="train eval_persona" N=$N_TRAIN bash scripts/arc_eval.sh
    else
        SPLITS=train N=$N_TRAIN bash scripts/arc_eval.sh
        SPLITS=eval_persona N=$N_EVAL bash scripts/arc_eval.sh
    fi
    for log in "$OUT"/vllm-*.log; do [[ -f $log ]] && mv "$log" "$OUT/server_$arm.log"; done
    for split in train eval_persona; do
        n=$N_TRAIN; [[ $split == eval_persona ]] && n=$N_EVAL
        dirs=("$OUT/${split}_${arm}"/belief-feed--*)
        [[ ${#dirs[@]} == 1 && -d ${dirs[0]} ]] || { echo "expected exactly one run dir in $OUT/${split}_${arm}, found ${#dirs[@]}"; exit 1; }
        printf '{"job_tag": "%s", "arm": "%s", "position": %d, "split": "%s", "n": %d, "seed_start": %d, "arm_order": "%s", "git_sha": "%s"}\n' \
            "$BLOCK" "$arm" "$pos" "$split" "$n" "$SEED_START" "$ORDER" "$SHA" > "${dirs[0]}/d3_meta.json"
        RUNS+=("${dirs[0]}")
    done
done

STACK=api GPU=none
if [[ ${MODE:-vllm} == vllm ]]; then
    STACK=$("$BF_VLLM_ENV/bin/python" -c 'import importlib.metadata as m; print(" ".join(f"{p}={m.version(p)}" for p in ("vllm", "torch", "transformers")))')
    GPU=$(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader | head -1)
fi
R_SHA=$SHA R_DIRTY=$DIRTY R_START=$START R_END=$(now) R_ORDER=$ORDER R_STACK=$STACK R_GPU=$GPU R_BLOCK=$BLOCK R_NT=$N_TRAIN R_NE=$N_EVAL \
    "$PY" - "$RESULTS/run_record.json" "${RUNS[@]}" <<'PYEOF'
import importlib.metadata as m, json, os, socket, sys
e = os.environ
json.dump({
    "study": "d3-fourreply", "block": e["R_BLOCK"], "served": e["SERVED"], "model": e.get("MODEL"), "mode": e.get("MODE", "vllm"),
    "git_sha": e["R_SHA"], "modified_tracked_files": int(e["R_DIRTY"]), "arm_order": e["R_ORDER"].split(),
    "seed_start": int(e["SEED_START"]), "n_train": int(e["R_NT"]), "n_eval": int(e["R_NE"]),
    "stack": e["R_STACK"], "gpu": e["R_GPU"], "verifiers": m.version("verifiers"),
    "smoke": e.get("SMOKE") == "1", "slurm_job": e.get("SLURM_JOB_ID"), "host": socket.gethostname(), "start_utc": e["R_START"], "end_utc": e["R_END"],
    "overrides": {k: e[k] for k in ("TEMPERATURE", "MAX_TOKENS", "CONC", "REASONING", "MAX_MODEL_LEN") if k in e},
    "run_dirs": sys.argv[2:],
}, open(sys.argv[1], "w"), indent=1)
PYEOF
"$PY" gates/d3_fourreply_metrics.py "${RUNS[@]}" --no-effects --json "$RESULTS/fourreply_${SERVED}_${BLOCK}.json"
echo "block $BLOCK done: $RESULTS/fourreply_${SERVED}_${BLOCK}.json"
