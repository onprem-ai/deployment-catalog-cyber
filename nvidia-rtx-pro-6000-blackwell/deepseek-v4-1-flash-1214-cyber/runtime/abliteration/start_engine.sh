#!/usr/bin/env bash
# start_engine.sh capture|bake-capture [GPUS]: the official four-GPU 1214 engine with abl41.py's hooks, run
# inside the card's image (onpremai/sglang-dsv41-disk-engram) on a rented four-GPU machine, on
# 127.0.0.1:18080, log /work/engine.log. DeepSeek's checkpoint in /models/1214, this card's container-files
# plus the scripts in /work.
#   capture       ABL_RUNTIME=1, DSpark, --disable-radix-cache (refusal-direction capture, lambda sweep)
#   bake-capture  capture plus the load-time edit of /work/abl-full/out/directions-full.npz at 2.125 (validation)
set -euo pipefail
MODE=$1; GPUS=${2:-0,1,2,3}
N=$(echo "$GPUS" | tr ',' '\n' | wc -l)
pkill -f "sglang.launch_server" 2>/dev/null || true; sleep 5
export CUDA_VISIBLE_DEVICES=$GPUS PYTHONPATH=/work/profile-files:/opt/dsv41/adapter PYTHONUNBUFFERED=1 TQDM_DISABLE=1
export DSV41_SM120_PREFILL_BACKEND=dec64 DSV41_SOURCE=/models/1214 OFFLOAD_MODE=nvme DSV41_CACHE_GIB=8 DSV41_ENGRAM_IO_DEPTH=64
export NCCL_IB_DISABLE=1 NCCL_P2P_LEVEL=SYS PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True ABL_WORK=/work/abl-state
export ABL_RUNTIME=1
unset ABL_BAKE_DIRECTIONS ABL_BAKE_LAMBDA
mkdir -p /work/abl-state
ARGS=(--trust-remote-code --load-format safetensors --model-loader-extra-config '{"enable_multithread_load": false}'
      --tp $N --ep-size $N --attention-backend dsv4 --kv-cache-dtype fp8_e4m3 --moe-runner-backend flashinfer_mxfp4
      --chunked-prefill-size 2048 --enable-decoder-swa-bounded-replay --tool-call-parser deepseekv41 --reasoning-parser deepseek-v41
      --host 127.0.0.1 --port 18080 --served-model-name deepseek-v4.1-flash-1214-work
      --mem-fraction-static 0.85 --context-length 131072 --max-running-requests 8 --cuda-graph-max-bs-decode 8
      --speculative-algorithm DSPARK --speculative-dspark-block-size 5 --disable-radix-cache)
case $MODE in
  capture) ;;
  bake-capture) export ABL_BAKE_DIRECTIONS=/work/abl-full/out/directions-full.npz ABL_BAKE_LAMBDA=2.125 ;;
  *) echo "unknown mode $MODE"; exit 2 ;;
esac
rm -rf /opt/model-view
echo "$(date) $MODE GPUs $GPUS" > /work/engine.log
nohup /opt/dsv41/bin/dsv41-start python3 -m sglang.launch_server --model-path /opt/model-view "${ARGS[@]}" >> /work/engine.log 2>&1 < /dev/null &
for i in $(seq 1 90); do sleep 10; curl -sf -m 5 http://127.0.0.1:18080/health >/dev/null && { echo "$(date) healthy" | tee -a /work/engine.log; exit 0; }; done
echo "not healthy after 15 min"; tail -20 /work/engine.log; exit 1
