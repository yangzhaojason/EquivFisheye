#!/usr/bin/env bash

CONFIG='/data2/pxl/scnn-occ/SurroundOcc/projects/configs/sph_occ/sph_occ_semantic_nosphcnn.py'
CHECKPOINT='/data2/pxl/scnn-occ/debug_out/KITTI_nosphcnn/epoch_24.pth'
GPUS=4
PORT=${PORT:-29282}

CUDA_VISIBLE_DEVICES='0,1,2,3' PYTHONPATH="$(dirname $0)/..":$PYTHONPATH \
python -m torch.distributed.launch --nproc_per_node=$GPUS --master_port=$PORT \
    $(dirname "$0")/test.py $CONFIG $CHECKPOINT --launcher pytorch ${@:4} --deterministic --eval bbox
