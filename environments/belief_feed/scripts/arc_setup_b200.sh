#!/usr/bin/env bash
# One-time setup on an Owl login node (owl1/owl2.arc.vt.edu) for serving Qwen2.5-7B-Instruct on a
# B200 (Blackwell, sm_100). Builds a SEPARATE vLLM env, $BF_VLLM_ENV_B200; the A100 env ($BF_VLLM_ENV,
# vLLM 0.8.5 + torch 2.6) and the hub env ($BF_HUB_ENV) are not touched, except that the hub env is
# created with arc_setup.sh if it does not exist yet.
#
# Why a new env: B200 needs CUDA 12.8 torch builds (torch >= 2.7); vLLM 0.8.5 pins torch 2.6.0 and
# fails on sm_100 with "no kernel image is available" (callcentre vt-arc-owl-b200-...-a6e5).
# VLLM_VERSION default 0.11.0: PyPI metadata pins torch==2.8.0, whose default Linux wheel is CUDA 12.8
# (nvidia-cuda-runtime-cu12==12.8.90), so no extra index is needed. NOT verified on B200 until
# scripts/arc_check_b200.slurm prints PASS.
#
# From the repo checkout on an Owl login node (module name may differ on Owl):
#   module load Miniconda3
#   export BF_VLLM_ENV_B200=$HOME/envs/bf-vllm-b200 BF_HUB_ENV=$HOME/envs/bf-hub HF_HOME=$HOME/hf_cache
#   bash environments/belief_feed/scripts/arc_setup_b200.sh
# Optional: MODEL (default Qwen/Qwen2.5-7B-Instruct), VLLM_VERSION (default 0.11.0), SKIP_MODEL=1.
# No GPU imports here: on login nodes triton can die with "0 active drivers"; versions are read
# from package metadata only. The GPU check is the slurm job.
set -euo pipefail

: "${BF_VLLM_ENV_B200:?set BF_VLLM_ENV_B200 (absolute path)}" "${BF_HUB_ENV:?set BF_HUB_ENV (absolute path)}" "${HF_HOME:?set HF_HOME}"
MODEL=${MODEL:-Qwen/Qwen2.5-7B-Instruct}
VLLM_VERSION=${VLLM_VERSION:-0.11.0}
PKG=$(cd "$(dirname "$0")/.." && pwd)
export PYTHONNOUSERSITE=1 HF_HOME
export TMPDIR=${TMPDIR_BF:-$HOME/tmp/pip-b200}
mkdir -p "$TMPDIR" "$HF_HOME"

PY=$BF_VLLM_ENV_B200/bin/python
[[ -x $PY ]] || conda create -y -p "$BF_VLLM_ENV_B200" python=3.12
"$PY" -m pip install "vllm==$VLLM_VERSION"
# transformers 5.x breaks these vLLM releases ("Qwen2Tokenizer has no attribute
# all_special_tokens_extended", seen with 0.11.0; arc_setup.sh).
"$PY" -m pip install "transformers>=4.56,<5"
"$PY" - <<'EOF'
import importlib.metadata as m, sys
v = {p: m.version(p) for p in ("vllm", "torch", "transformers")}
print(sys.executable, v)
cuda = [d for d in m.distribution("torch").requires or [] if "cuda-runtime" in d]
print("torch CUDA runtime requirement:", cuda)
assert not v["torch"].startswith("2.6"), "torch 2.6 has no sm_100 kernels"
EOF

if [[ ! -x $BF_HUB_ENV/bin/python ]]; then
    echo "hub env missing: building it with arc_setup.sh (vLLM part skipped)"
    BF_VLLM_ENV=${BF_VLLM_ENV:-unused} SKIP_VLLM=1 SKIP_MODEL=1 bash "$PKG/scripts/arc_setup.sh"
fi

if [[ -z ${SKIP_MODEL:-} ]]; then
    # Download on the login node so the GPU job never waits on the network.
    "$PY" -c "from huggingface_hub import snapshot_download; print(snapshot_download('$MODEL'))"
fi
echo "b200 setup done: BF_VLLM_ENV_B200=$BF_VLLM_ENV_B200 (vllm $VLLM_VERSION). Next: sbatch scripts/arc_check_b200.slurm"
