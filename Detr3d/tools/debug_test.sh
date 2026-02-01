#!/usr/bin/env bash

CONFIG='projects/configs/detr3d/detr3d_res101_gridmask.py'
CHECKPOINT='work_dirs/detr3d_fcos3d_pretrained/epoch_24.pth'
GPUS=8
PORT=${PORT:-29501}

PYTHONPATH="$(dirname $0)/..":$PYTHONPATH \
python -m torch.distributed.launch --nproc_per_node=$GPUS --master_port=$PORT \
    $(dirname "$0")/test.py $CONFIG $CHECKPOINT --launcher pytorch ${@:4} --eval=bbox
