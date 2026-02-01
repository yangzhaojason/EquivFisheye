#!/bin/bash
DATASET='train'
IMAGE_DIR='data/pano_resized'
OCC_DIR='data/occ_296_361'
META='metadata.txt'
DEBUG="pdb"

if [ "$1" = "${DEBUG}" ]
then
    python  -m pdb ./pkl_gen_train.py --img ${IMAGE_DIR} --occ ${OCC_DIR} --dataset ${DATASET} --meta "$(cat ${META})"
else 
    python  ./pkl_gen_train.py --img ${IMAGE_DIR} --occ ${OCC_DIR} --dataset ${DATASET} --meta "$(cat ${META})"
fi