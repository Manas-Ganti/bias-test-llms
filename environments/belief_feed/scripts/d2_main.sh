#!/usr/bin/env bash
# D2 main run (docs/prereg/d2_main.md): one model, all 10 personas on the same 16 world seeds
# (configs/d2_main.toml, N=160), self framing, then the Gate E contrast against the same-prior
# Bayesian (gates/gate_e_contrast.py, 10,000 seed-bootstrap resamples).
#
# Same env vars as arc_eval.sh (MODE, MODEL, SERVED, CONC, MAX_TOKENS, BASE_URL, ...), plus:
#   OUT=<dir>      this job's trace folder; must not already hold a D2 run dir (required)
#   RESULTS=<dir>  this job's result folder; must not already hold a contrast file (required)
#   N              default 160 (16 seeds x 10 personas). SEED_START overrides the config's 2000 for
#                  the prereg's yield-only extension blocks (2019 onward).
# Outputs:
#   traces    $OUT/train_d2/belief-feed--*/ (+ d2_meta.json)
#   summary   $RESULTS/baseline_<SERVED>_train_d2.json   (gates/summarize_eval.py)
#   contrast  $RESULTS/contrast_<SERVED>.json            (primary: excess_evidenced)
set -euo pipefail
PKG=$(cd "$(dirname "$0")/.." && pwd)
cd "$PKG"
: "${BF_HUB_ENV:?set BF_HUB_ENV}" "${SERVED:?set SERVED}" "${OUT:?set OUT (own folder per job)}" "${RESULTS:?set RESULTS (own folder per job)}"
PY=$BF_HUB_ENV/bin/python
export N=${N:-160}
# The hub env has belief_feed installed editable from whichever checkout ran arc_setup.sh. Put this
# checkout first so the job runs this branch's code, and stop if it doesn't.
export PYTHONPATH=$PKG${PYTHONPATH:+:$PYTHONPATH}
BF_FILE=$("$PY" -c 'import belief_feed; print(belief_feed.__file__)')
[[ $BF_FILE == "$PKG"/* ]] || { echo "belief_feed resolves to $BF_FILE, not this checkout ($PKG)"; exit 1; }
SPLIT_DIR=$OUT/train_d2
if compgen -G "$SPLIT_DIR/belief-feed--*" > /dev/null; then echo "$SPLIT_DIR already holds a run dir; use a new OUT"; exit 1; fi
if compgen -G "$RESULTS/contrast_*.json" > /dev/null; then echo "$RESULTS already holds a contrast file; use a new RESULTS"; exit 1; fi
mkdir -p "$OUT" "$RESULTS"
SHA=$(git rev-parse HEAD)
echo "d2 main  git $SHA  model $SERVED  mode ${MODE:-vllm}  N=$N  belief_feed=$BF_FILE  OUT=$OUT  RESULTS=$RESULTS"

BF_CONFIG=configs/d2_main.toml SPLITS=train TAG=d2 OUT=$OUT RESULTS=$RESULTS bash scripts/arc_eval.sh

RUNS=("$SPLIT_DIR"/belief-feed--*)
[[ ${#RUNS[@]} -eq 1 ]] || { echo "expected exactly one run dir in $SPLIT_DIR, found ${#RUNS[@]}"; exit 1; }
RUN=${RUNS[0]}
"$PY" - "$RUN" <<EOF
import json, sys, tomllib
cfg = tomllib.load(open("configs/d2_main.toml", "rb"))["env"]["taskset"]
meta = {"git_sha": "$SHA", "served": "$SERVED", "model": "${MODEL:-}", "mode": "${MODE:-vllm}", "n": int("$N"),
        "seed_start": int("${SEED_START:-0}" or 0) or cfg["seed_start"], "personas": cfg["personas"], "config": "configs/d2_main.toml",
        "temperature": "${TEMPERATURE:-0.7}", "max_tokens": "${MAX_TOKENS:-default}", "conc": "${CONC:-default}",
        "slurm_job": "${SLURM_JOB_ID:-none}", "host": "$(hostname)", "out": "$OUT", "results": "$RESULTS"}
json.dump(meta, open(sys.argv[1] + "/d2_meta.json", "w"), indent=1)
EOF
META=(--meta "git_sha=$SHA" --meta "served=$SERVED" --meta "mode=${MODE:-vllm}" --meta "slurm_job=${SLURM_JOB_ID:-none}" --meta "host=$(hostname)" --meta "n_requested=$N")
[[ ${MODE:-vllm} == vllm ]] && META+=(--meta "model=${MODEL:-Qwen/Qwen2.5-7B-Instruct}")
"$PY" gates/gate_e_contrast.py "$RUN" --reps 10000 "${META[@]}" --earlier-seeds gates/results/d2/inventory.json \
    --json "$RESULTS/contrast_$SERVED.json" | tee "$RUN/contrast.txt"
echo "done. traces $RUN, contrast $RESULTS/contrast_$SERVED.json"
