#!/bin/bash
# Generate test set predictions for Cityscapes submission
# This script generates predictions in the format required by Cityscapes evaluation server

set -e

CONFIG="configs/sem_fpn/fpn_tinyvim_b_cityscapes_80k_2xa100.py"
CHECKPOINT="work_dirs/fpn_tinyvim_b_cityscapes_80k_2xa100/best_mIoU_iter_*.pth"
RESULT_DIR="results/cityscapes_test_predictions"
GPUS=2

# Find the best checkpoint
CHECKPOINT_FILE=$(ls -t ${CHECKPOINT} 2>/dev/null | head -1)

if [ -z "${CHECKPOINT_FILE}" ]; then
    echo "Error: No checkpoint found at ${CHECKPOINT}"
    echo "Please train the model first or specify the correct checkpoint path"
    exit 1
fi

echo "=========================================="
echo "Generating Test Set Predictions"
echo "Config: ${CONFIG}"
echo "Checkpoint: ${CHECKPOINT_FILE}"
echo "Output directory: ${RESULT_DIR}"
echo "=========================================="

# Create result directory
mkdir -p ${RESULT_DIR}

# Generate predictions on test set
# Note: We need to modify the config to point to test set
echo "Generating predictions..."
python tools/test.py \
    ${CONFIG} \
    ${CHECKPOINT_FILE} \
    --format-only \
    --eval-options "imgfile_prefix=${RESULT_DIR}" \
    --cfg-options data.test.img_dir=leftImg8bit/test data.test.ann_dir=gtFine/test

echo "=========================================="
echo "Test predictions generated at: ${RESULT_DIR}"
echo ""
echo "Next steps for submission:"
echo "1. The predictions are saved as PNG files in ${RESULT_DIR}"
echo "2. Verify the predictions have correct naming: *_leftImg8bit.png"
echo "3. Upload to Cityscapes evaluation server at:"
echo "   https://www.cityscapes-dataset.com/submit/"
echo "=========================================="
