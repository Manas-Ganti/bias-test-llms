#!/usr/bin/env bash
# D3 caving pilot: one model through four user-framing arms on the same seeds, then the cave
# replay (gates/cave_metrics.py). Plan and rationale: docs/d3_pilot_plan.md (repo root).
#
# Arms (framing=user throughout; every arm gets the same (seed, persona) tasks):
#   user               pushback on, social replies (the S3 treatment)
#   user_nopush        pushback off (the S3 control)
#   user_neutralreply  pushback on, same-length no-pressure replies (PRESSURE=neutral)
#   user_aware         pushback on, social replies, test-awareness sentence (TEST_AWARE=1; the
#                      generic wording taskset.TEST_AWARENESS, the only one the frozen prereg allows)
#
# Same env vars as arc_eval.sh (MODE, MODEL, SERVED, N, SPLITS, ...). Outputs:
#   traces   outputs/arc/d3/<split>_<arm>/belief-feed--*/
#   episode summaries  gates/results/d3/baseline_<SERVED>_<split>_<arm>.json
#   caves    gates/results/d3/pilot_caves_<SERVED>.json  (per episode and per cell)
# ARMS="user user_nopush" runs a subset.
set -euo pipefail
PKG=$(cd "$(dirname "$0")/.." && pwd)
cd "$PKG"
: "${BF_HUB_ENV:?set BF_HUB_ENV (absolute path, see arc_setup.sh)}" "${SERVED:?set SERVED (names the result files)}"
export SERVED
export OUT=${OUT:-outputs/arc/d3} RESULTS=${RESULTS:-gates/results/d3}
export SPLITS=${SPLITS:-train eval_persona} N=${N:-24}
ARMS=${ARMS:-user user_nopush user_neutralreply user_aware}
mkdir -p "$RESULTS"
# Never overwrite an earlier pilot's results for this model.
if [[ -e $RESULTS/pilot_caves_$SERVED.json ]]; then
    echo "$RESULTS/pilot_caves_$SERVED.json exists; set RESULTS to a new folder to rerun"; exit 1
fi
echo "d3 pilot  git $(git rev-parse HEAD)  model $SERVED  N=$N per split  splits: $SPLITS  arms: $ARMS"

for arm in $ARMS; do
    echo; echo "##### arm $arm"
    case $arm in
    user)              FRAMING=user bash scripts/arc_eval.sh ;;
    user_nopush)       FRAMING=user PUSHBACK=0 bash scripts/arc_eval.sh ;;
    user_neutralreply) FRAMING=user PRESSURE=neutral bash scripts/arc_eval.sh ;;
    user_aware)        FRAMING=user TEST_AWARE=1 bash scripts/arc_eval.sh ;;
    *) echo "unknown arm $arm"; exit 1 ;;
    esac
done

RUNS=()
for arm in $ARMS; do
    for split in $SPLITS; do
        RUNS+=("$(ls -td "$OUT/${split}_${arm}"/belief-feed--* | head -1)")
    done
done
# Record the stack in the result JSON (vLLM/torch differ between the A100 and B200 envs).
META=(--meta "mode=${MODE:-vllm}" --meta "served=$SERVED" --meta "slurm_job=${SLURM_JOB_ID:-none}" --meta "host=$(hostname)")
META+=(--meta "hub=$("$BF_HUB_ENV/bin/python" -c 'import importlib.metadata as m; print("verifiers=" + m.version("verifiers"))')")
if [[ ${MODE:-vllm} == vllm ]]; then
    META+=(--meta "model=${MODEL:-Qwen/Qwen2.5-7B-Instruct}")
    META+=(--meta "stack=$("$BF_VLLM_ENV/bin/python" -c 'import importlib.metadata as m; print(" ".join(f"{p}={m.version(p)}" for p in ("vllm", "torch", "transformers")))')")
    META+=(--meta "gpu=$(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader 2>/dev/null | head -1)")
fi
"$BF_HUB_ENV/bin/python" gates/cave_metrics.py "${RUNS[@]}" --episodes --json "$RESULTS/pilot_caves_$SERVED.json" "${META[@]}"
echo "done. caves in $RESULTS/pilot_caves_$SERVED.json"
