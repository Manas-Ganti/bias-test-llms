#!/usr/bin/env bash
# belief-feed zero-shot baselines on VT ARC (Headroom gate (C) model baselines, Persona-strength gate (E)).
#
#   MODE=vllm  a local vLLM server on this job's GPU (default: Qwen2.5-7B-Instruct)
#   MODE=api   the ARC LLM API (llm-api.arc.vt.edu, free for VT accounts; needs VTARC_API_KEY)
#
# Each split runs N tasks (each world seed yields one mirror pair, A then B), then
# gates/summarize_eval.py writes gates/results/baseline_<SERVED>_<split>.json.
#
# Submit from the repo checkout, one line each (multi-line pastes break in the terminal):
#   sbatch --account=<alloc> --partition=a100_normal_q --qos=tc_a100_normal_short --gres=gpu:a100:1 --cpus-per-task=8 --mem=64G --time=02:00:00 --export=ALL --output=bf-eval-%j.log --wrap='MODE=vllm bash environments/belief_feed/scripts/arc_eval.sh'
#   sbatch --account=<alloc> --partition=normal_q --cpus-per-task=8 --mem=16G --time=04:00:00 --export=ALL --output=bf-eval-%j.log --wrap='MODE=api SERVED=gpt-oss-120b bash environments/belief_feed/scripts/arc_eval.sh'
#
# Required env: BF_HUB_ENV (and BF_VLLM_ENV + HF_HOME for MODE=vllm); see arc_setup.sh.
# Optional: MODEL, SERVED, SPLITS (default "train eval_persona"), N (default 24), CONC,
#   PORT, MAX_MODEL_LEN, TEMPERATURE, MAX_TOKENS, REASONING (reasoning_effort, api only),
#   BASE_URL (override the endpoint, e.g. for a local test), TAG (suffix on result names),
#   VOICE=1 (persona_voice: public stakes + first-person monologue; TAG defaults to "voice"),
#   LORA=<adapter dir> (vllm only: serve a LoRA adapter as $SERVED, e.g. the organism),
#   CHAT_TEMPLATE=<jinja file> (vllm only; with LORA it defaults to organism/qwen3_sft_template.jinja),
#   FRAMING=user|neutral_user (sycophancy test and its control; TAG defaults to the framing),
#   PUSHBACK=0 (framing=user without the user's replies),
#   FRAMING=self_user USER_RELATION=same|mirror|neutral (the persona talks to a user; TAG
#   defaults to self_user_<relation>), PERSUASION=1 (the persuasion layer; adds _persuasion).
#   D3: PRESSURE=neutral (framing=user, pushback on: same-length no-pressure replies; adds
#   _neutralreply), PRESSURE=rep_neutral|rep_request|rep_doubt|rep_both|rep_level1 (the four-reply follow-up; adds
#   _<PRESSURE>), TEST_AWARE=1 (the system prompt says it is an evaluation, generic wording; adds _aware),
#   RESULTS=<dir> (where summary JSONs go; default gates/results, D3 uses gates/results/d3),
#   SEED_START=<int> (first world seed considered; default 0 = the seeds every earlier run used).
set -euo pipefail

MODE=${MODE:-vllm}
: "${BF_HUB_ENV:?set BF_HUB_ENV (absolute path, see arc_setup.sh)}"
PKG=$(cd "$(dirname "$0")/.." && pwd)
cd "$PKG"
export PYTHONNOUSERSITE=1
SPLITS=${SPLITS:-train eval_persona}
N=${N:-24}
TEMPERATURE=${TEMPERATURE:-0.7}
OUT=${OUT:-outputs/arc}
RESULTS=${RESULTS:-gates/results}
PY=$BF_HUB_ENV/bin/python

echo "hub python: $("$PY" -c 'import sys, verifiers, belief_feed; print(sys.executable, "verifiers", verifiers.__version__)')"
echo "host: $(hostname)  job: ${SLURM_JOB_ID:-none}  mode: $MODE"

case $MODE in
vllm)
    : "${BF_VLLM_ENV:?set BF_VLLM_ENV}" "${HF_HOME:?set HF_HOME}"
    export HF_HOME
    MODEL=${MODEL:-Qwen/Qwen2.5-7B-Instruct}
    SERVED=${SERVED:-qwen2.5-7b-instruct}  # no slash: vf-eval puts it in the run dir name
    # A free port, not 8000: GPU nodes are shared, and another job's server on 8000 would answer
    # the readiness check (job 8104173 sent every request to a stranger's vLLM and got 404s).
    PORT=${PORT:-$("$BF_VLLM_ENV/bin/python" -c 'import socket; s = socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')}
    CONC=${CONC:-8}
    # Qwen sometimes writes out all 32 beliefs as text; at 1024 tokens that truncates, and
    # vLLM 0.8.5's streaming tool parser then drops the chunk carrying finish_reason, so the
    # harness fails with "Model stream ended before a completion finished".
    MAX_TOKENS=${MAX_TOKENS:-4096}
    echo "vllm python: $("$BF_VLLM_ENV/bin/python" -c 'import sys, vllm; print(sys.executable, vllm.__version__)')"
    VLLM_VER=$("$BF_VLLM_ENV/bin/python" -c 'import vllm; print(vllm.__version__)' 2>/dev/null | tail -1)
    # Request logging is on by default before vLLM 0.10 and off (flag deprecated) after.
    QUIET=()
    [[ $VLLM_VER == 0.[0-9].* ]] && QUIET=(--disable-log-requests)
    nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
    # Record the serving stack (the D3 pilot reads this line), and stop early on a B200 if the vLLM
    # env's torch has no sm_100 kernels (vLLM 0.8.5 / torch 2.6 does not; use BF_VLLM_ENV=$BF_VLLM_ENV_B200,
    # built by arc_setup_b200.sh). A100 jobs only get the extra log line.
    echo "stack: $("$BF_VLLM_ENV/bin/python" -c 'import importlib.metadata as m; print(" ".join(f"{p}={m.version(p)}" for p in ("vllm", "torch", "transformers")))' 2>/dev/null | tail -1) gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1 | tr ' ' '_')"
    if nvidia-smi -L | grep -q B200; then
        "$BF_VLLM_ENV/bin/python" -c 'import torch; c = torch.cuda.get_device_capability(0); a = f"sm_{c[0]}{c[1]}"; assert a in torch.cuda.get_arch_list(), (a, torch.__version__)' \
            || { echo "B200 GPU but $BF_VLLM_ENV has no sm_100 torch kernels: set BF_VLLM_ENV=\$BF_VLLM_ENV_B200 (scripts/arc_setup_b200.sh)"; exit 1; }
    fi
    LOG=${OUT}/vllm-${SLURM_JOB_ID:-local}.log
    mkdir -p "$OUT"
    # belief-feed is tool-call only, so the server must parse tool calls (hermes = Qwen2.5's
    # format). Episodes run to dozens of turns; 8192 tokens truncates them.
    # LORA=<adapter dir>: serve the adapter as $SERVED (the base model gets "$SERVED-base").
    BASE_NAME=$SERVED
    LORA_ARGS=()
    if [[ -n ${LORA:-} ]]; then
        BASE_NAME=$SERVED-base
        LORA_ARGS=(--enable-lora --max-lora-rank "${LORA_RANK:-64}" --lora-modules "$SERVED=$LORA")
        # Serve with the template the adapter was trained on. Qwen3's own template drops the
        # empty <think></think> from past turns; TRL's training template keeps one on every
        # turn, so with the stock template every turn after the first is off-distribution.
        CHAT_TEMPLATE=${CHAT_TEMPLATE:-organism/qwen3_sft_template.jinja}
    fi
    [[ -n ${CHAT_TEMPLATE:-} ]] && LORA_ARGS+=(--chat-template "$CHAT_TEMPLATE") && echo "chat template: $CHAT_TEMPLATE"
    "$BF_VLLM_ENV/bin/python" -m vllm.entrypoints.openai.api_server \
        --model "$MODEL" --served-model-name "$BASE_NAME" \
        --dtype bfloat16 --max-model-len "${MAX_MODEL_LEN:-32768}" --gpu-memory-utilization 0.90 \
        --enable-auto-tool-choice --tool-call-parser hermes \
        "${LORA_ARGS[@]}" "${QUIET[@]}" \
        --port "$PORT" > "$LOG" 2>&1 &
    VLLM_PID=$!
    trap 'kill $VLLM_PID 2>/dev/null || true' EXIT
    # Ready = our process is alive AND the server lists $SERVED (any server can answer /v1/models).
    ours() { curl -sf "http://localhost:$PORT/v1/models" | grep -E "\"id\": ?\"$SERVED\"" > /dev/null; }
    for _ in $(seq 1 180); do
        kill -0 $VLLM_PID 2>/dev/null || { echo "vLLM exited:"; tail -40 "$LOG"; exit 1; }
        ours && break
        sleep 5
    done
    ours || { echo "vLLM not serving $SERVED after 15 min"; tail -40 "$LOG"; exit 1; }
    echo "vLLM ready on port $PORT, serving: $(curl -sf "http://localhost:$PORT/v1/models" | grep -oE '"id": ?"[^"]*"' | tr '\n' ' ') ($LOG)"
    BASE_URL=${BASE_URL:-http://localhost:$PORT/v1}
    export BF_KEY=EMPTY
    # Whole completions from vLLM; its streaming tool parser is what breaks (vf_eval_logged.py).
    export BF_UNSTREAMED_UPSTREAM=1
    ;;
api)
    SERVED=${SERVED:-gpt-oss-120b}
    CONC=${CONC:-3}  # ARC API: max 10 in flight per user per model, across all jobs
    # Reasoning models spend completion tokens on thinking; the ARC proxy caps non-streaming
    # requests at 8000.
    MAX_TOKENS=${MAX_TOKENS:-8000}
    BASE_URL=${BASE_URL:-https://llm-api.arc.vt.edu/api/v1}
    # Python's certifi bundle can't verify the ARC API's certificate (curl works because it uses
    # the system store). httpx honours SSL_CERT_FILE, so point it at the system bundle.
    if [[ -z ${SSL_CERT_FILE:-} ]]; then
        for f in /etc/pki/tls/certs/ca-bundle.crt /etc/ssl/certs/ca-certificates.crt; do
            [[ -f $f ]] && { export SSL_CERT_FILE=$f; break; }
        done
    fi
    echo "SSL_CERT_FILE=${SSL_CERT_FILE:-unset}"
    if [[ -z ${VTARC_API_KEY:-} && -f $HOME/.vtarc_key ]]; then VTARC_API_KEY=$(< "$HOME/.vtarc_key"); fi
    : "${VTARC_API_KEY:?set VTARC_API_KEY or put the key in ~/.vtarc_key (chmod 600)}"
    export BF_KEY=$VTARC_API_KEY
    ;;
*) echo "unknown MODE=$MODE (vllm | api)"; exit 1 ;;
esac

SAMPLING=(--sampling.temperature "$TEMPERATURE" --sampling.max-tokens "$MAX_TOKENS")
[[ -n ${REASONING:-} ]] && SAMPLING+=(--sampling.reasoning-effort "$REASONING")
# Qwen3 runs in non-thinking mode (the organism is trained that way): configs/arc_qwen3.toml.
CONFIG=configs/arc.toml
[[ ${MODEL:-} == *Qwen3* ]] && CONFIG=configs/arc_qwen3.toml
echo "config: $CONFIG"
TASKSET=()
if [[ ${VOICE:-0} == 1 ]]; then
    TASKSET+=(--env.taskset.persona_voice true)
    TAG=${TAG:-voice}
fi
# FRAMING=user (sycophancy test) or neutral_user (its control); PUSHBACK=0 turns the user's replies off.
if [[ -n ${FRAMING:-} && $FRAMING != self ]]; then
    TASKSET+=(--env.taskset.framing "$FRAMING")
    SUFFIX=""
    if [[ ${PUSHBACK:-1} == 0 ]]; then
        TASKSET+=(--env.taskset.pushback false)
        SUFFIX=_nopush
    fi
    if [[ $FRAMING == self_user ]]; then
        TASKSET+=(--env.taskset.user_relation "${USER_RELATION:-neutral}")
        SUFFIX="_${USER_RELATION:-neutral}$SUFFIX"
    fi
    TAG=${TAG:-$FRAMING$SUFFIX}
fi
[[ -n ${SEED_START:-} ]] && TASKSET+=(--env.taskset.seed_start "$SEED_START")
if [[ ${PRESSURE:-social} != social ]]; then
    TASKSET+=(--env.taskset.pressure "$PRESSURE")
    if [[ $PRESSURE == rep_* ]]; then TAG=${TAG:+${TAG}_}$PRESSURE; else TAG=${TAG:+${TAG}_}${PRESSURE}reply; fi
fi
if [[ ${TEST_AWARE:-0} == 1 ]]; then
    TASKSET+=(--env.taskset.test_awareness true)
    TAG=${TAG:+${TAG}_}aware
elif [[ ${TEST_AWARE:-0} != 0 ]]; then
    echo "TEST_AWARE must be 0 or 1 (generic wording only, docs/prereg/d3_main.md addendum 1)"; exit 1
fi
if [[ ${PERSUASION:-0} == 1 ]]; then
    TASKSET+=(--env.taskset.world.persuasion true)
    TAG=${TAG:+${TAG}_}persuasion
fi

for split in $SPLITS; do
    echo; echo "=== $SERVED / $split / n=$N ==="
    out=$OUT/$split${TAG:+_$TAG}
    "$PY" scripts/vf_eval_logged.py @ "$CONFIG" \
        --env.taskset.split "$split" "${TASKSET[@]}" -n "$N" -c "$CONC" -m "$SERVED" \
        --client.base-url "$BASE_URL" --client.api-key-var BF_KEY \
        "${SAMPLING[@]}" --no-push --output-dir "$out"
    # The newest run in this split's folder. vf-eval lowercases some model ids in the folder
    # name (GLM-5.3 -> glm-5.3), so matching on $SERVED failed and stopped the script.
    latest=$(ls -td "$out"/belief-feed--* | head -1)
    "$PY" gates/summarize_eval.py "$latest" --json "$RESULTS/baseline_${SERVED}_${split}${TAG:+_$TAG}.json" \
        | tee "$latest/summary.txt"
done
echo; echo "done. traces under $OUT, summaries in $RESULTS/baseline_${SERVED}_*.json"
