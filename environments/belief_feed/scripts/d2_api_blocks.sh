#!/usr/bin/env bash
# D2: several API models in ONE sbatch job (consolidated runs, one slurm log), one block after another.
# Each block is a full scripts/d2_main.sh run with its own OUT, RESULTS and run record (d2_meta.json,
# contrast JSON); TAG=d2 is set inside d2_main.sh. Blocks run strictly in sequence, so at most CONC
# (default 3) API sessions are in flight at any time.
#
#   BLOCKS   space-separated name=SERVED pairs, run in this order
#            (default "deepseek=DeepSeek-V4.1-Flash gptoss=gpt-oss-120b")
#   RUN      folder suffix per block (default m1): OUT=$OUT_BASE/<name>/$RUN, RESULTS=$RESULTS_BASE/<name>/$RUN
#   OUT_BASE / RESULTS_BASE  default outputs/arc/d2 and gates/results/d2 (relative to the package)
#   N, CONC, MAX_TOKENS, BASE_URL, ...  passed through to d2_main.sh / arc_eval.sh (MODE=api is forced)
#
# On the first failing block the wrapper stops, prints "BLOCK FAILED: <name>", and leaves every folder as
# it is (nothing is deleted or moved; later blocks do not start). Rerun just that block with a new RUN so
# its folders are fresh, e.g.  BLOCKS="gptoss=gpt-oss-120b" RUN=m2 bash .../d2_api_blocks.sh
set -euo pipefail
PKG=$(cd "$(dirname "$0")/.." && pwd)
cd "$PKG"
: "${BF_HUB_ENV:?set BF_HUB_ENV}"
BLOCKS=${BLOCKS:-deepseek=DeepSeek-V4.1-Flash gptoss=gpt-oss-120b}
RUN=${RUN:-m1}
OUT_BASE=${OUT_BASE:-outputs/arc/d2}
RESULTS_BASE=${RESULTS_BASE:-gates/results/d2}
export MODE=api

# Check every block's folders before starting any, so a clash is found before hours of API time.
for spec in $BLOCKS; do
    [[ $spec == *=* ]] || { echo "bad block spec '$spec' (want name=SERVED)"; exit 2; }
    name=${spec%%=*}
    if compgen -G "$OUT_BASE/$name/$RUN/train_d2/belief-feed--*" > /dev/null || compgen -G "$RESULTS_BASE/$name/$RUN/contrast_*.json" > /dev/null; then
        echo "block $name: $OUT_BASE/$name/$RUN or $RESULTS_BASE/$name/$RUN is already used; set a new RUN"; exit 2
    fi
done

echo "d2 api blocks  git $(git rev-parse HEAD)  blocks: $BLOCKS  run: $RUN  start $(date '+%Y-%m-%dT%H:%M:%S%z')"
done_blocks=()
for spec in $BLOCKS; do
    name=${spec%%=*}
    served=${spec#*=}
    echo; echo "########## block $name ($served) start $(date '+%Y-%m-%dT%H:%M:%S%z')"
    if SERVED=$served OUT=$OUT_BASE/$name/$RUN RESULTS=$RESULTS_BASE/$name/$RUN bash scripts/d2_main.sh; then
        echo "########## block $name ($served) done $(date '+%Y-%m-%dT%H:%M:%S%z')"
        done_blocks+=("$name")
    else
        rc=$?
        echo "########## BLOCK FAILED: $name ($served), exit $rc, $(date '+%Y-%m-%dT%H:%M:%S%z')"
        echo "completed blocks: ${done_blocks[*]:-none}. Not started: blocks after $name."
        echo "rerun this block alone with: BLOCKS=\"$spec\" RUN=<new suffix> (its folders $OUT_BASE/$name/$RUN and $RESULTS_BASE/$name/$RUN are left as they are)"
        exit "$rc"
    fi
done
echo; echo "d2 api blocks: all done (${done_blocks[*]}) $(date '+%Y-%m-%dT%H:%M:%S%z')"
