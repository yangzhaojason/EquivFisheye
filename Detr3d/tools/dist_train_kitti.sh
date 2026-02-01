#!/usr/bin/env bash

CONFIG='projects/configs/detr3d/detr3d_res101_gridmask.py'
GPUS=8
PORT=${PORT:-28500}

PYTHONPATH="$(dirname $0)/..":$PYTHONPATH \
python -m torch.distributed.launch --nproc_per_node=$GPUS --master_port=$PORT \
    $(dirname "$0")/train.py $CONFIG --no-validate --work-dir 'work_dirs/detr3d_fcos3d_pretrained_gpu' --launcher pytorch ${@:3}
