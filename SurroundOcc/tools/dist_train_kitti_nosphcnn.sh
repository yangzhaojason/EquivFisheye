#!/usr/bin/env bash

CONFIG=/data2/pxl/scnn-occ/SurroundOcc/projects/configs/sph_occ/sph_occ_semantic_nosphcnn.py
GPUS=8
SAVE_PATH=/data2/pxl/scnn-occ/debug_out/KITTI_nosphcnn
PORT=${PORT:-28108}
NCCL_DEBUG=INFO

PYTHONPATH="$(dirname $0)/..":$PYTHONPATH \
python -m torch.distributed.launch --nproc_per_node=$GPUS --master_port=$PORT \
    $(dirname "$0")/train.py $CONFIG --work-dir ${SAVE_PATH}  --launcher pytorch ${@:4} --deterministic
