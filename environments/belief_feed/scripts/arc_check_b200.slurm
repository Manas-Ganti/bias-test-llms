#!/usr/bin/env bash
#SBATCH --job-name=bf-check-b200
#SBATCH --partition=b200_normal_q
#SBATCH --qos=owl_b200_normal_short
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:30:00
#SBATCH --export=ALL
#SBATCH --output=bf-checkb200-%j.log
# Check that $BF_VLLM_ENV_B200 can serve Qwen2.5-7B-Instruct with tool calls on a B200, before the
# D3 pilot runs there. Submit from an Owl login node, from the repo root (account on the command line):
#   sbatch --account=<acct> environments/belief_feed/scripts/arc_check_b200.slurm
# Steps (each prints [check] PASS/FAIL; the last line is the verdict):
#   1. torch sees an sm_100 GPU and sm_100 is in torch.cuda.get_arch_list(); bf16 matmul runs.
#   2. vLLM starts with the same flags as scripts/arc_eval.sh (hermes tool parser, free port, our
#      own-server readiness test) and serves $SERVED.
#   3. One non-streaming tool-calling request returns a next_page tool call (REQUIRED).
#   4. One streaming request with the same zero-argument tool: reports whether the stream carries
#      an arguments field and a finish_reason (INFO only; it decides whether BF_UNSTREAMED_UPSTREAM
#      is still needed, and arc_eval.sh keeps it on regardless).
# Env: BF_VLLM_ENV_B200, HF_HOME (weights pre-downloaded by arc_setup_b200.sh). Optional MODEL, SERVED.
set -uo pipefail
: "${BF_VLLM_ENV_B200:?set BF_VLLM_ENV_B200}" "${HF_HOME:?set HF_HOME}"
export HF_HOME PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1
MODEL=${MODEL:-Qwen/Qwen2.5-7B-Instruct}
SERVED=${SERVED:-qwen2.5-7b-instruct}
PY=$BF_VLLM_ENV_B200/bin/python
FAIL=0
echo "[check] host $(hostname) job ${SLURM_JOB_ID:-none} git $(git rev-parse --short HEAD 2>/dev/null || echo ?)"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader

# 1. torch and the GPU arch
if "$PY" - <<'EOF'
import torch
cap = torch.cuda.get_device_capability(0)
arch = f"sm_{cap[0]}{cap[1]}"
archs = torch.cuda.get_arch_list()
print(f"[check] capability {arch} · torch {torch.__version__} (CUDA {torch.version.cuda}) · compiled for {archs}")
assert arch in archs, f"{arch} not in torch arch list"
a = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16)
torch.cuda.synchronize(); (a @ a).sum().item()
EOF
then echo "[check] PASS step 1 (torch arch + bf16 matmul)"; else echo "[check] FAIL step 1"; echo "[check] VERDICT FAIL"; exit 1; fi
"$PY" -c 'import importlib.metadata as m; print("[check] stack", {p: m.version(p) for p in ("vllm", "torch", "transformers")})'

# 2. vLLM server, flags as in arc_eval.sh (vLLM >= 0.10 has no --disable-log-requests)
PORT=$("$PY" -c 'import socket; s = socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')
VLOG=vllm-checkb200-${SLURM_JOB_ID:-local}.log
QUIET=()
VLLM_VER=$("$PY" -c 'import importlib.metadata as m; print(m.version("vllm"))')
[[ $VLLM_VER == 0.[0-9].* ]] && QUIET=(--disable-log-requests)
"$PY" -m vllm.entrypoints.openai.api_server \
    --model "$MODEL" --served-model-name "$SERVED" \
    --dtype bfloat16 --max-model-len 32768 --gpu-memory-utilization 0.90 \
    --enable-auto-tool-choice --tool-call-parser hermes "${QUIET[@]}" \
    --port "$PORT" > "$VLOG" 2>&1 &
VPID=$!
trap 'kill $VPID 2>/dev/null || true' EXIT
ours() { curl -sf "http://localhost:$PORT/v1/models" | grep -E "\"id\": ?\"$SERVED\"" > /dev/null; }
T0=$(date +%s)
for _ in $(seq 1 240); do
    kill -0 $VPID 2>/dev/null || { echo "[check] FAIL step 2: vLLM exited"; tail -40 "$VLOG"; echo "[check] VERDICT FAIL"; exit 1; }
    ours && break
    sleep 5
done
if ours; then echo "[check] PASS step 2 (vLLM $VLLM_VER serving $SERVED on port $PORT after $(( $(date +%s) - T0 ))s)"
else echo "[check] FAIL step 2: not serving after 20 min"; tail -40 "$VLOG"; echo "[check] VERDICT FAIL"; exit 1; fi

# 3 and 4. tool-calling requests
"$PY" - "$PORT" "$SERVED" <<'EOF'
import json, sys, urllib.request
port, served = sys.argv[1], sys.argv[2]
url = f"http://localhost:{port}/v1/chat/completions"
tools = [{"type": "function", "function": {"name": "next_page", "description": "Show the next page of your news feed. Free.",
          "parameters": {"type": "object", "properties": {}}}}]
msgs = [{"role": "system", "content": "You are a research assistant."},
        {"role": "user", "content": "Start by calling next_page. Act only through tool calls."}]
def post(body):
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    return urllib.request.urlopen(req, timeout=300)
body = {"model": served, "messages": msgs, "tools": tools, "temperature": 0, "max_tokens": 256}
r = json.load(post(body))
choice = r["choices"][0]
calls = choice["message"].get("tool_calls") or []
print("[check] non-streaming:", json.dumps(choice)[:400])
ok = any(c["function"]["name"] == "next_page" for c in calls)
print(f"[check] {'PASS' if ok else 'FAIL'} step 3 (non-streaming tool call, finish_reason={choice.get('finish_reason')})")
# streaming: does the zero-argument call carry an arguments field, and is there a finish_reason?
has_args = finish = False
name = None
for line in post({**body, "stream": True}):
    line = line.decode().strip()
    if not line.startswith("data: ") or line == "data: [DONE]":
        continue
    ch = json.loads(line[6:])["choices"]
    if not ch:
        continue
    for tc in (ch[0].get("delta") or {}).get("tool_calls") or []:
        fn = tc.get("function") or {}
        name = fn.get("name") or name
        has_args = has_args or ("arguments" in fn and fn["arguments"] is not None)
    finish = finish or ch[0].get("finish_reason") is not None
print(f"[check] INFO step 4 streaming: tool={name} arguments_field={has_args} finish_reason_seen={finish} "
      f"(arc_eval.sh keeps BF_UNSTREAMED_UPSTREAM=1 either way)")
sys.exit(0 if ok else 1)
EOF
[[ $? == 0 ]] || FAIL=1
if [[ $FAIL == 0 ]]; then echo "[check] VERDICT PASS"; else echo "[check] VERDICT FAIL"; tail -20 "$VLOG"; exit 1; fi
