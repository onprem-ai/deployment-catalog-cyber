#!/usr/bin/env bash
# run_engine.sh MODE: Nano on GPU 0 only, 127.0.0.1:18090. runtime = hooks, eager, no prefix cache; official = the card unchanged
set -euo pipefail
MODE=${1:?mode}; B=$HOME/nano-cyber; N=nano-abl
I=onpremai/vllm-mistral5@sha256:1cbae49d26fa655397b3d090e351a1b4d69da60e6eed7dcbb202dbaa3a4ba977
used=$(nvidia-smi -i 0 --query-gpu=memory.used --format=csv,noheader,nounits)
docker rm -f $N >/dev/null 2>&1 && sleep 5 || true
[ "$(docker ps -q --filter name=^$N$)" = "" ] && used=$(nvidia-smi -i 0 --query-gpu=memory.used --format=csv,noheader,nounits)
[ "$used" -lt 1000 ] || { echo "GPU 0 is in use by somebody else ($used MiB), not starting"; exit 3; }
mkdir -p $B/work; env=(); extra=(--enable-prefix-caching --api-server-count 4)
if [ "$MODE" = runtime ]; then
  docker run --rm --network none -v $B/work:/w:z --entrypoint bash $I -c 'rm -rf /w/rank0; echo "{\"lambda\": 0.0}" > /w/control.json'
  env=(-e ABL_RUNTIME=1 -e ABL_WORK=/tmp/abl -e PYTHONPATH=/opt/pf); extra=(--no-enable-prefix-caching --enforce-eager)
fi
if [ "$MODE" = overlay ]; then env=(-e ABL_OVERLAY=/overlay/abliterated-wo.safetensors -e PYTHONPATH=/opt/pf -v $B/drv/overlay:/overlay:ro,z); fi
docker run -d --name $N --gpus '"device=0"' --ipc host --memory 20g -p 127.0.0.1:18090:8080 -e HF_HUB_OFFLINE=1 "${env[@]}" \
  -v $B/weights/nano:/models/model:ro,z -v $B/pf:/opt/pf:ro,z -v $B/work:/tmp/abl:z --entrypoint vllm $I serve /models/model \
  --served-model-name mistral-5-nano --host 0.0.0.0 --port 8080 --tokenizer-mode mistral --config-format mistral --load-format mistral \
  --gpu-memory-utilization 0.9205 --max-model-len 1048576 --kv-cache-dtype fp8_ds_mla --tool-call-parser mistral --reasoning-parser mistral \
  --enable-auto-tool-choice --max-num-seqs 128 --kernel-config.linear_backend_per_quant '{"mxfp8": "b12x"}' \
  --speculative-config '{"method":"mtp","num_speculative_tokens":2,"draft_lm_head_quantization":"nvfp4"}' "${extra[@]}"
