#!/bin/bash
# Training script for TinyViM-B on Cityscapes using 2x A100 GPUs
# Optimized for maximum performance

set -e

CONFIG="configs/sem_fpn/fpn_tinyvim_b_cityscapes_80k_2xa100.py"
WORK_DIR="work_dirs/fpn_tinyvim_b_cityscapes_80k_2xa100"
GPUS=2

echo "=========================================="
echo "Training TinyViM-B on Cityscapes"
echo "Config: ${CONFIG}"
echo "Work directory: ${WORK_DIR}"
echo "GPUs: ${GPUS}"
echo "=========================================="

# Set CUDA devices (adjust if needed)
export CUDA_VISIBLE_DEVICES=0,1

# Enable A100 optimizations
export NCCL_P2P_DISABLE=0
export NCCL_IB_DISABLE=0

# Train
bash tools/dist_train.sh ${CONFIG} ${GPUS} --work-dir ${WORK_DIR}

echo "=========================================="
echo "Training completed!"
echo "Best checkpoint saved at: ${WORK_DIR}/best_mIoU_iter_*.pth"
echo "=========================================="
