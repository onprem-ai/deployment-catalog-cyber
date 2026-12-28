#!/usr/bin/env bash
# drv.sh SCRIPT ARGS: run a driver script inside the engine image (numpy), foreground
I=onpremai/vllm-mistral5@sha256:1cbae49d26fa655397b3d090e351a1b4d69da60e6eed7dcbb202dbaa3a4ba977
exec docker run --rm --name nano-drv-$$ -v $HOME/nano-cyber/weights/nano/tekken.json:/models/tekken.json:ro,z --network host -e ABL_WORK_DIR=/w -e PYTHONUNBUFFERED=1 -v $HOME/nano-cyber/drv:/w:z -v $HOME/nano-cyber/src-abl:/src:ro,z -w /w --entrypoint python3 $I "$@"
