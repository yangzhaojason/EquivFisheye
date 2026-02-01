#!/usr/bin/env bash

CONFIG='/data2/pxl/scnn-occ/SurroundOcc/projects/configs/sph_occ/sph_occ_inference_nosphcnn.py'
CHECKPOINT='/data2/pxl/scnn-occ/debug_out/KITTI_nosphcnn/epoch_24.pth'
GPUS=8
PORT=${PORT:-29282}

PYTHONPATH="$(dirname $0)/..":$PYTHONPATH \
python -m torch.distributed.launch --nproc_per_node=$GPUS --master_port=$PORT \
    $(dirname "$0")/test.py $CONFIG $CHECKPOINT --launcher pytorch ${@:4} --is_vis --deterministic --eval bbox
