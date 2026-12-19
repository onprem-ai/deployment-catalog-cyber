#!/usr/bin/env bash
# The card's engine (keep210-cyber, two GPUs, DSpark) with abl41.py's runtime hooks (ABL_RUNTIME=1: capture,
# lambda sweep, /abl routes) and --disable-radix-cache, run with podman on an inference node whose platform
# service is stopped. MODEL_DIR: DeepSeek's 1214 checkpoint (the node's cached weights). WORK_DIR: holds
# profile-files/ (this card's container-files), scripts/ and work/. BAKE=1 adds the load-time bake of
# work/out/directions-1214.npz at lambda 2.125 (the validation run). The engine listens on 127.0.0.1:18080.
set -euo pipefail
: "${MODEL_DIR:?}" "${WORK_DIR:?}"
IMAGE=docker.io/onpremai/sglang-dsv41-disk-engram@sha256:1c991c1a1cd438f452e8c86d2b7e6e21bf137b0680fab6a732d8366ef2ce59bd
BAKE_ENV=()
[ "${BAKE:-0}" = 1 ] && BAKE_ENV=(-e ABL_BAKE_DIRECTIONS=/r/work/out/directions-1214.npz -e ABL_BAKE_LAMBDA=2.125)
mkdir -p "$WORK_DIR/work/abl"
podman rm -f abl1214 >/dev/null 2>&1 || true
podman run -d --name abl1214 --device nvidia.com/gpu=all --ipc host --security-opt label=disable \
  --memory 48g -p 127.0.0.1:18080:8080 \
  -v "$MODEL_DIR":/models/model:ro -v "$WORK_DIR/profile-files":/opt/profile-files:ro -v "$WORK_DIR":/r \
  -e PYTHONPATH=/opt/profile-files:/opt/dsv41/adapter -e PYTHONUNBUFFERED=1 -e TQDM_DISABLE=1 \
  -e ABL_RUNTIME=1 -e ABL_WORK=/r/work/abl "${BAKE_ENV[@]}" \
  -e DSV41_EXPERT_KEEP_SET=/opt/profile-files/keep210-cyber.json -e DSV41_SM120_PREFILL_BACKEND=dec64 \
  -e DSV41_SOURCE=/models/model -e OFFLOAD_MODE=nvme -e DSV41_CACHE_GIB=8 -e DSV41_ENGRAM_IO_DEPTH=64 \
  -e NCCL_IB_DISABLE=1 -e NCCL_P2P_LEVEL=SYS -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  --entrypoint /bin/bash "$IMAGE" -c '
set -euo pipefail
python3 /opt/profile-files/make_view_prune.py /models/model /opt/model-view
exec /opt/dsv41/bin/dsv41-start python3 -m sglang.launch_server \
  --model-path /opt/model-view --served-model-name deepseek-v4.1-flash-1214-cyber-capture \
  --trust-remote-code --load-format safetensors \
  --model-loader-extra-config "{\"enable_multithread_load\": false}" \
  --tp 2 --ep-size 2 --disable-custom-all-reduce \
  --attention-backend dsv4 --kv-cache-dtype fp8_e4m3 --moe-runner-backend flashinfer_mxfp4 \
  --mem-fraction-static 0.928 --chunked-prefill-size 2048 \
  --context-length 204800 --max-running-requests 8 --cuda-graph-max-bs-decode 8 \
  --speculative-algorithm DSPARK --speculative-dspark-block-size 5 --enable-decoder-swa-bounded-replay \
  --tool-call-parser deepseekv41 --reasoning-parser deepseek-v41 \
  --disable-radix-cache --host 0.0.0.0 --port 8080'
