#!/usr/bin/env bash
# D1 / S2: larger-N self-framing runs for mirror-pair matching. A thin wrapper around
# scripts/arc_eval.sh (unchanged) that gives every job its own traces folder and results
# folder, so nothing under gates/results/ (the files V flagged) is overwritten.
#
# Run from the repo root (cd ~/bias-test-llms), one line, e.g.:
#   mkdir -p logs/d1 && sbatch --account=<alloc> --partition=normal_q --cpus-per-task=8 --mem=16G --time=04:00:00 --export=ALL --output=logs/d1/bf-d1s2-gptoss-%j.log --wrap='MODE=api SERVED=gpt-oss-120b N=144 RUN_ID=d1-s2-gptoss-144 bash environments/belief_feed/scripts/d1_s2.sh'
#
# Env: everything arc_eval.sh takes (MODE, SERVED, MODEL, N, CONC, ...), plus
#   RUN_ID   required; names the folders: outputs/arc/d1/$RUN_ID and gates/results/d1/$RUN_ID
#   SPLITS   default "train eval_persona"
# The API key comes from arc_eval.sh's usual source (~/.vtarc_key); never put it on the command line.
set -euo pipefail
: "${RUN_ID:?set RUN_ID, e.g. d1-s2-gptoss-144}"
PKG=$(cd "$(dirname "$0")/.." && pwd)
cd "$PKG"
export OUT=outputs/arc/d1/$RUN_ID
export TAG=d1s2
export SPLITS=${SPLITS:-train eval_persona}
RES=gates/results/d1/$RUN_ID
mkdir -p "$OUT" "$RES"
echo "d1-s2 run $RUN_ID  git $(git rev-parse HEAD)  model ${SERVED:-?}  mode ${MODE:-vllm}  N=${N:-24} per split  splits: $SPLITS  conc ${CONC:-default}  job ${SLURM_JOB_ID:-none}  start $(date -Is)"
bash scripts/arc_eval.sh
for split in $SPLITS; do
    f=gates/results/baseline_${SERVED}_${split}_${TAG}.json
    if [[ -f $f ]]; then mv "$f" "$RES/"; else echo "missing summary $f"; fi
done
echo "d1-s2 run $RUN_ID done $(date -Is); traces in $OUT, summaries in $RES"
