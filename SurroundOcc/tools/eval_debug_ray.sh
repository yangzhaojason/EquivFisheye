#!/usr/bin/env bash

CONFIG='/data2/pxl/scnn-occ/SurroundOcc/projects/configs/surroundocc/surroundocc.py'
CHECKPOINT='/home/yz/kk_surroundocc/work_dirs/surroundocc/epoch_24.pth'
GPUS=8
PORT=${PORT:-29282}

# CUDA_VISIBLE_DEVICES='0,1,2,3' \ 
PYTHONPATH="$(dirname $0)/..":$PYTHONPATH \
python -m torch.distributed.launch --nproc_per_node=$GPUS --master_port=$PORT \
    $(dirname "$0")/test.py $CONFIG $CHECKPOINT --launcher pytorch ${@:4} --deterministic --eval bbox
