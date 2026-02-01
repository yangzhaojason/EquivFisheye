#!/usr/bin/env bash

CONFIG=/data2/pxl/scnn-occ/SurroundOcc/projects/configs/sph_occ/sph_occ_semantic.py
GPUS=$2
SAVE_PATH=/data2/pxl/scnn-occ/debug_out/KITTI_debug
PORT=${PORT:-28108}
NCCL_DEBUG=INFO

CUDA_VISIBLE_DEVICES='4,5,6,7' PYTHONPATH="$(dirname $0)/..":$PYTHONPATH \
python  $(dirname "$0")/train.py $CONFIG --work-dir ${SAVE_PATH} --deterministic
