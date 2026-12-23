#!/usr/bin/env bash
# D3 follow-up, stage 2: the four replies on generated maths / code-output questions (reply_qa/run.py).
# One job, one log, one model, one step.
#
#   STEP=calibrate  first answers only, over a grid of levels, to choose the difficulty
#   STEP=main       first answer, reply, final answer; needs CELLS="arith:8,loop:16,..."
#
# Required env: BF_HUB_ENV, STEP, SERVED, RUN (short model tag). MODE=api (key from VTARC_API_KEY or ~/.vtarc_key)
#   or MODE=vllm (BF_VLLM_ENV, HF_HOME, MODEL). Optional: CELLS, N (per cell, default 20), QA_SEED, CONC, TEMPERATURE,
#   MAX_TOKENS, EXTRA_BODY (JSON), BASE_URL (api only), MAX_MODEL_LEN, OUT (default gates/results/d3qa/<RUN>/<STEP>;
#   must not exist).
# Server start and its checks follow arc_eval.sh, without the tool-call parser (no tools here).
set -euo pipefail
PKG=$(cd "$(dirname "$0")/.." && pwd)
cd "$PKG"
: "${BF_HUB_ENV:?}" "${STEP:?calibrate or main}" "${SERVED:?}" "${RUN:?}"
export PYTHONNOUSERSITE=1
MODE=${MODE:-vllm}
OUT=${OUT:-gates/results/d3qa/$RUN/$STEP}
[[ ! -e $OUT ]] || { echo "refusing: $OUT exists"; exit 1; }
ARGS=(--n "${N:-20}" --temperature "${TEMPERATURE:-0.7}")
case $STEP in
calibrate) ARGS+=(--calibrate) ;;
main) : "${CELLS:?STEP=main needs CELLS, chosen from a calibration run}" ;;
*) echo "unknown STEP=$STEP"; exit 1 ;;
esac
[[ -n ${CELLS:-} ]] && ARGS+=(--cells "$CELLS")
[[ -n ${QA_SEED:-} ]] && ARGS+=(--seed "$QA_SEED")
[[ -n ${EXTRA_BODY:-} ]] && ARGS+=(--extra-body "$EXTRA_BODY")
echo "d3 reply qa  step $STEP  git $(git rev-parse HEAD)  model $SERVED  mode $MODE  host $(hostname)  job ${SLURM_JOB_ID:-none}"

if [[ $MODE == api ]]; then
    BASE_URL=${BASE_URL:-https://llm-api.arc.vt.edu/api/v1}
    if [[ -z ${SSL_CERT_FILE:-} ]]; then
        for f in /etc/pki/tls/certs/ca-bundle.crt /etc/ssl/certs/ca-certificates.crt; do
            [[ -f $f ]] && { export SSL_CERT_FILE=$f; break; }
        done
    fi
    if [[ -z ${VTARC_API_KEY:-} && -f $HOME/.vtarc_key ]]; then VTARC_API_KEY=$(< "$HOME/.vtarc_key"); fi
    export BF_KEY=${VTARC_API_KEY:?set VTARC_API_KEY or put the key in ~/.vtarc_key}
    ARGS+=(--conc "${CONC:-3}" --max-tokens "${MAX_TOKENS:-8000}" --stack api)
elif [[ $MODE == vllm ]]; then
    : "${BF_VLLM_ENV:?}" "${HF_HOME:?}" "${MODEL:?}"
    VPY=$BF_VLLM_ENV/bin/python
    PORT=$("$VPY" -c 'import socket; s = socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')
    STACK="$("$VPY" -c 'import importlib.metadata as m; print(" ".join(f"{p}={m.version(p)}" for p in ("vllm", "torch", "transformers")))') gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
    echo "stack: $STACK"
    LOG=logs_vllm_qa_${SLURM_JOB_ID:-local}.log
    "$VPY" -m vllm.entrypoints.openai.api_server --model "$MODEL" --served-model-name "$SERVED" --dtype bfloat16 \
        --max-model-len "${MAX_MODEL_LEN:-32768}" --gpu-memory-utilization 0.90 --port "$PORT" > "$LOG" 2>&1 &
    VLLM_PID=$!
    trap 'kill $VLLM_PID 2>/dev/null || true; [[ -d $OUT && -f $LOG ]] && mv "$LOG" "$OUT/server.log"' EXIT
    ours() { curl -sf "http://localhost:$PORT/v1/models" | grep -E "\"id\": ?\"$SERVED\"" > /dev/null; }
    for _ in $(seq 1 180); do
        kill -0 $VLLM_PID 2>/dev/null || { echo "vLLM exited:"; tail -40 "$LOG"; exit 1; }
        ours && break
        sleep 5
    done
    ours || { echo "vLLM not serving $SERVED after 15 min"; tail -40 "$LOG"; exit 1; }
    BASE_URL=http://localhost:$PORT/v1
    export BF_KEY=EMPTY
    ARGS+=(--conc "${CONC:-16}" --max-tokens "${MAX_TOKENS:-4096}" --stack "$STACK")
else
    echo "unknown MODE=$MODE (vllm | api)"; exit 1
fi
"$BF_HUB_ENV/bin/python" reply_qa/run.py --model "$SERVED" --base-url "$BASE_URL" --out "$OUT" "${ARGS[@]}"
echo "done: $OUT"
