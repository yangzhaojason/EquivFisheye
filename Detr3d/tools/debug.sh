#!/usr/bin/env bash

CONFIG='projects/configs/detr3d/detr3d_res101_gridmask_pinhole.py'
GPUS=1
PORT=${PORT:-28500}

PYTHONPATH="$(dirname $0)/..":$PYTHONPATH \
python -m torch.distributed.launch --nproc_per_node=$GPUS --master_port=$PORT \
    $(dirname "$0")/train.py $CONFIG --launcher pytorch ${@:3}
