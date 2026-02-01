#!/usr/bin/env bash

CONFIG='projects/configs/surroundocc_fisheye/surroundocc_fisheye.py'
GPUS=8
SAVE_PATH='save_dir'
PORT=${PORT:-28108}
NCCL_DEBUG=INFO

PYTHONPATH="$(dirname $0)/..":$PYTHONPATH \
python -m torch.distributed.launch --nproc_per_node=$GPUS --master_port=$PORT \
    $(dirname "$0")/train.py $CONFIG --work-dir ${SAVE_PATH}  --launcher pytorch ${@:4} --deterministic
