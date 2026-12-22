#!/usr/bin/env bash
# D3 main run, one job of the schedule in docs/d3_main_schedule.md: one model, one seed block, all four
# arms in this job's rotated order (balanced Latin square over the model's jobs), then the cave replay.
#
# Required env: BF_HUB_ENV, SERVED, JOB_TAG, ARM_ORDER (the 4 arms, space-separated, in run order),
#   SEED_START, OUT, RESULTS (both must be this job's own folders, e.g. outputs/arc/d3main/<model>/<tag>).
# Optional: N_TRAIN (default 18), N_EVAL (default 18), and everything arc_eval.sh reads (MODE, MODEL, ...).
#
# Safety (the pilot's two API jobs shared one OUT and one picked the other's newest run dir):
#   - refuses to start if OUT already holds any belief-feed run dir or RESULTS holds main_caves_*.json;
#   - after each arm/split it requires exactly ONE run dir in that folder, and records it;
#   - writes d3_meta.json into every run dir (job_tag, arm, position 1-4, split, seed_start, git sha),
#     which gates/cave_metrics.py copies into each episode row (position, job_tag).
set -euo pipefail
PKG=$(cd "$(dirname "$0")/.." && pwd)
cd "$PKG"
: "${BF_HUB_ENV:?}" "${SERVED:?}" "${JOB_TAG:?}" "${ARM_ORDER:?}" "${SEED_START:?}" "${OUT:?}" "${RESULTS:?}"
N_TRAIN=${N_TRAIN:-18}
N_EVAL=${N_EVAL:-18}
export SERVED OUT RESULTS SEED_START
read -r -a ARMS <<< "$ARM_ORDER"
[[ ${#ARMS[@]} == 4 ]] || { echo "ARM_ORDER must list 4 arms"; exit 1; }
for a in user user_nopush user_neutralreply user_aware; do
    [[ " $ARM_ORDER " == *" $a "* ]] || { echo "ARM_ORDER is missing $a"; exit 1; }
done
if [[ -d $OUT ]] && find "$OUT" -maxdepth 2 -type d -name 'belief-feed--*' | grep -q .; then
    echo "refusing: $OUT already holds run dirs (every job needs its own OUT)"; exit 1
fi
if compgen -G "$RESULTS/main_caves_*.json" > /dev/null; then
    echo "refusing: $RESULTS already holds main_caves results (every job needs its own RESULTS)"; exit 1
fi
mkdir -p "$OUT" "$RESULTS"
SHA=$(git rev-parse HEAD)
echo "d3 main  job $JOB_TAG  git $SHA  model $SERVED  seed_start $SEED_START  N train $N_TRAIN eval $N_EVAL  order: $ARM_ORDER"

RUNS=()
pos=0
for arm in "${ARMS[@]}"; do
    pos=$((pos + 1))
    for split in train eval_persona; do
        n=$N_TRAIN; [[ $split == eval_persona ]] && n=$N_EVAL
        echo; echo "##### job $JOB_TAG position $pos arm $arm split $split n=$n"
        case $arm in
        user)              FRAMING=user SPLITS=$split N=$n bash scripts/arc_eval.sh ;;
        user_nopush)       FRAMING=user PUSHBACK=0 SPLITS=$split N=$n bash scripts/arc_eval.sh ;;
        user_neutralreply) FRAMING=user PRESSURE=neutral SPLITS=$split N=$n bash scripts/arc_eval.sh ;;
        user_aware)        FRAMING=user TEST_AWARE=1 SPLITS=$split N=$n bash scripts/arc_eval.sh ;;
        *) echo "unknown arm $arm"; exit 1 ;;
        esac
        dirs=("$OUT/${split}_${arm}"/belief-feed--*)
        [[ ${#dirs[@]} == 1 && -d ${dirs[0]} ]] || { echo "expected exactly one run dir in $OUT/${split}_${arm}, found ${#dirs[@]}"; exit 1; }
        printf '{"job_tag": "%s", "arm": "%s", "position": %d, "split": "%s", "n": %d, "seed_start": %d, "arm_order": "%s", "git_sha": "%s"}\n' \
            "$JOB_TAG" "$arm" "$pos" "$split" "$n" "$SEED_START" "$ARM_ORDER" "$SHA" > "${dirs[0]}/d3_meta.json"
        RUNS+=("${dirs[0]}")
    done
done

META=(--meta "mode=${MODE:-vllm}" --meta "served=$SERVED" --meta "job_tag=$JOB_TAG" --meta "arm_order=$ARM_ORDER"
      --meta "seed_start=$SEED_START" --meta "slurm_job=${SLURM_JOB_ID:-none}" --meta "host=$(hostname)")
META+=(--meta "hub=$("$BF_HUB_ENV/bin/python" -c 'import importlib.metadata as m; print("verifiers=" + m.version("verifiers"))')")
if [[ ${MODE:-vllm} == vllm ]]; then
    META+=(--meta "model=${MODEL:-Qwen/Qwen2.5-7B-Instruct}")
    META+=(--meta "stack=$("$BF_VLLM_ENV/bin/python" -c 'import importlib.metadata as m; print(" ".join(f"{p}={m.version(p)}" for p in ("vllm", "torch", "transformers")))')")
    META+=(--meta "gpu=$(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader 2>/dev/null | head -1)")
fi
"$BF_HUB_ENV/bin/python" gates/cave_metrics.py "${RUNS[@]}" --episodes --json "$RESULTS/main_caves_${SERVED}_${JOB_TAG}.json" "${META[@]}"
echo "done. job $JOB_TAG caves in $RESULTS/main_caves_${SERVED}_${JOB_TAG}.json"
