# Complete Guide: Training TinyViM on Cityscapes (2x A100 GPUs)

This guide walks you through the complete process of training TinyViM-B on Cityscapes dataset using 2 A100 GPUs and generating test predictions for submission.

## Prerequisites

- 2x NVIDIA A100 GPUs (40GB or 80GB)
- CUDA 11.7+
- PyTorch 2.0.0+
- MMSegmentation 0.30.0
- Cityscapes dataset downloaded

## Step-by-Step Workflow

### Step 1: Environment Setup

```bash
# Navigate to segmentation directory
cd /Users/winprn/Documents/KLTN/TinyViM/segmentation

# Verify dependencies
python -c "import torch; print(f'PyTorch: {torch.__version__}')"
python -c "import mmcv; print(f'MMCV: {mmcv.__version__}')"
python -c "import mmseg; print(f'MMSeg: {mmseg.__version__}')"

# Check GPU availability
python -c "import torch; print(f'GPUs available: {torch.cuda.device_count()}')"
python -c "import torch; print(f'GPU 0: {torch.cuda.get_device_name(0)}')"
python -c "import torch; print(f'GPU 1: {torch.cuda.get_device_name(1)}')"
```

**Expected output:**
```
PyTorch: 2.0.0
MMCV: 1.x.x
MMSeg: 0.30.0
GPUs available: 2
GPU 0: NVIDIA A100-SXM4-40GB (or 80GB)
GPU 1: NVIDIA A100-SXM4-40GB (or 80GB)
```

### Step 2: Dataset Preparation

#### 2.1 Verify Dataset Structure

```bash
# Check if dataset exists
ls -la data/cityscapes/

# Expected structure:
# data/cityscapes/
# ├── leftImg8bit/
# │   ├── train/
# │   ├── val/
# │   └── test/
# └── gtFine/
#     ├── train/
#     ├── val/
#     └── test/
```

#### 2.2 Count Images

```bash
# Count train images
find data/cityscapes/leftImg8bit/train -name "*.png" | wc -l
# Expected: 2975

# Count val images
find data/cityscapes/leftImg8bit/val -name "*.png" | wc -l
# Expected: 500

# Count test images
find data/cityscapes/leftImg8bit/test -name "*.png" | wc -l
# Expected: 1525
```

#### 2.3 Convert Annotations

This step converts polygon annotations to pixel-wise label images in TrainIds format:

```bash
python tools/convert_datasets/cityscapes.py \
    data/cityscapes \
    --gt-dir gtFine \
    --nproc 8
```

**What this does:**
- Converts `*_gtFine_polygons.json` → `*_gtFine_labelTrainIds.png`
- Creates `train.txt`, `val.txt`, `test.txt` split files
- Uses 8 parallel processes for faster conversion

**Expected output:**
```
Processing gtFine annotations...
[>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>] 2975/2975, 100.0 task/s
[>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>] 500/500, 100.0 task/s
[>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>] 1525/1525, 100.0 task/s
Created train.txt with 2975 images
Created val.txt with 500 images
Created test.txt with 1525 images
```

#### 2.4 Verify Conversion

```bash
# Check train labels exist
find data/cityscapes/gtFine/train -name "*_labelTrainIds.png" | wc -l
# Expected: 2975

# Check val labels exist
find data/cityscapes/gtFine/val -name "*_labelTrainIds.png" | wc -l
# Expected: 500

# Verify split files created
ls -lh data/cityscapes/*.txt
# Expected: train.txt, val.txt, test.txt

# Check a specific example
ls data/cityscapes/gtFine/train/aachen/aachen_000000_000019_gtFine_labelTrainIds.png
```

**If conversion fails**, install cityscapesscripts:
```bash
pip install cityscapesscripts
```

### Step 3: Verify Pretrained Checkpoint

```bash
# Check if pretrained checkpoint exists
ls -lh pretrain/TinyViM_B_300e.pth

# Verify checkpoint can be loaded
python -c "
import torch
ckpt = torch.load('pretrain/TinyViM_B_300e.pth', map_location='cpu')
print(f'Checkpoint keys: {list(ckpt.keys())}')
if 'model' in ckpt:
    print(f'Model parameters: {len(ckpt[\"model\"])}')
"
```

**If checkpoint doesn't exist:**
- Download from official TinyViM repository
- Or train from scratch by removing `init_cfg` from config

### Step 4: Configuration Check

```bash
# Verify config files exist
ls -lh configs/_base_/datasets/cityscapes.py
ls -lh configs/sem_fpn/fpn_tinyvim_b_cityscapes_80k_2xa100.py

# Print config to verify it's correct
python tools/print_config.py configs/sem_fpn/fpn_tinyvim_b_cityscapes_80k_2xa100.py

# Check key parameters
python -c "
import sys
sys.path.insert(0, 'configs/sem_fpn')
from mmcv import Config

cfg = Config.fromfile('configs/sem_fpn/fpn_tinyvim_b_cityscapes_80k_2xa100.py')
print(f'Batch size per GPU: {cfg.data.samples_per_gpu}')
print(f'Workers per GPU: {cfg.data.workers_per_gpu}')
print(f'Learning rate: {cfg.optimizer.lr}')
print(f'Max iterations: {cfg.runner.max_iters}')
print(f'Num classes: {cfg.model.decode_head.num_classes}')
print(f'Mixed precision: {\"fp16\" in cfg}')
"
```

**Expected output:**
```
Batch size per GPU: 2
Workers per GPU: 4
Learning rate: 0.0001
Max iterations: 80000
Num classes: 19
Mixed precision: True
```

### Step 5: Smoke Test (Optional but Recommended)

Test everything works before full training:

```bash
# Quick 10-iteration test
python tools/train.py \
    configs/sem_fpn/fpn_tinyvim_b_cityscapes_80k_2xa100.py \
    --work-dir temp_test \
    --cfg-options runner.max_iters=10

# If successful, clean up
rm -rf temp_test
```

**What to look for:**
- ✓ Config loads without errors
- ✓ Dataset loads successfully
- ✓ Model initializes and loads pretrained weights
- ✓ Forward pass completes
- ✓ Loss is computed (should be ~2.5-3.0 initially)
- ✓ Backward pass and optimization work

**If errors occur, see Troubleshooting section below.**

### Step 6: Start Training

#### Option A: Using Convenience Script (Recommended)

```bash
# Make sure you're in segmentation directory
cd /Users/winprn/Documents/KLTN/TinyViM/segmentation

# Run training script
bash train_cityscapes_2xa100.sh
```

#### Option B: Direct Command

```bash
# Set environment variables for optimal A100 performance
export CUDA_VISIBLE_DEVICES=0,1
export NCCL_P2P_DISABLE=0
export NCCL_IB_DISABLE=0

# Train
bash tools/dist_train.sh \
    configs/sem_fpn/fpn_tinyvim_b_cityscapes_80k_2xa100.py \
    2 \
    --work-dir work_dirs/fpn_tinyvim_b_cityscapes_80k_2xa100
```

**Training Progress:**

You should see output like:
```
2024-xx-xx 10:00:00,000 - mmseg - INFO - Loaded 2975 images from data/cityscapes
2024-xx-xx 10:00:05,000 - mmseg - INFO - Start running, max_iters: 80000
2024-xx-xx 10:00:10,000 - mmseg - INFO - Iter [50/80000] lr: 1.000e-04, loss: 2.450
2024-xx-xx 10:00:15,000 - mmseg - INFO - Iter [100/80000] lr: 1.000e-04, loss: 2.123
...
```

**Key metrics to monitor:**
- **Loss**: Should decrease from ~2.5 to ~0.4-0.5
- **Learning rate**: Starts at 0.0001, decreases with polynomial decay
- **Memory usage**: Should be ~15-20GB per GPU with batch_size=2
- **Iteration time**: ~0.4-0.6 seconds per iteration on A100

**Validation checkpoints:**
- Every 4000 iterations, validation mIoU is computed
- Best model is automatically saved

**Expected training time on 2x A100:**
- **Total iterations**: 80,000
- **Effective batch size**: 4 (2 GPUs × 2 samples)
- **Estimated time**: 10-15 hours
- **Dataset epochs**: ~107 epochs (80k × 4 / 2975 ≈ 107)

### Step 7: Monitor Training

#### Real-time Monitoring

```bash
# Watch log file
tail -f work_dirs/fpn_tinyvim_b_cityscapes_80k_2xa100/*.log

# Check GPU utilization
watch -n 1 nvidia-smi
```

#### Check Checkpoints

```bash
# List saved checkpoints
ls -lht work_dirs/fpn_tinyvim_b_cityscapes_80k_2xa100/*.pth

# Expected files:
# - iter_8000.pth
# - iter_16000.pth
# - iter_24000.pth
# - ...
# - iter_80000.pth
# - latest.pth (symlink)
# - best_mIoU_iter_XXXXX.pth (best model)
```

#### Parse Training Logs

```bash
# Analyze training logs
python tools/analyze_logs.py plot_curve \
    work_dirs/fpn_tinyvim_b_cityscapes_80k_2xa100/*.log.json \
    --keys loss \
    --out loss_curve.png

# Check validation mIoU progression
grep "mIoU" work_dirs/fpn_tinyvim_b_cityscapes_80k_2xa100/*.log
```

### Step 8: Evaluate on Validation Set

After training completes, evaluate the best model:

```bash
# Find best checkpoint
BEST_CKPT=$(ls -t work_dirs/fpn_tinyvim_b_cityscapes_80k_2xa100/best_mIoU_*.pth | head -1)
echo "Best checkpoint: ${BEST_CKPT}"

# Evaluate on validation set
bash tools/dist_test.sh \
    configs/sem_fpn/fpn_tinyvim_b_cityscapes_80k_2xa100.py \
    ${BEST_CKPT} \
    2 \
    --eval mIoU
```

**Expected output:**
```
+--------+-------+-------+
| Class  | IoU   | Acc   |
+--------+-------+-------+
| road   | 98.1  | 98.9  |
| sidewalk| 84.2 | 91.3  |
| building| 92.5 | 96.1  |
...
+--------+-------+-------+
Summary:
+-------+-------+-------+
|  aAcc |  mIoU |  mAcc |
+-------+-------+-------+
| 96.2  | 78.5  | 86.1  |
+-------+-------+-------+
```

**Target mIoU: 78-80%**

#### Optional: Multi-Scale Testing (Better Performance)

```bash
# Multi-scale + flip testing (improves mIoU by 1-2%)
python tools/test.py \
    configs/sem_fpn/fpn_tinyvim_b_cityscapes_80k_2xa100.py \
    ${BEST_CKPT} \
    --eval mIoU \
    --aug-test

# Note: This takes 6-8x longer (60-90 minutes)
```

### Step 9: Generate Test Set Predictions

Generate predictions for Cityscapes test set submission:

#### Option A: Using Convenience Script (Recommended)

```bash
bash generate_test_predictions.sh
```

#### Option B: Manual Command

```bash
# Find best checkpoint
BEST_CKPT=$(ls -t work_dirs/fpn_tinyvim_b_cityscapes_80k_2xa100/best_mIoU_*.pth | head -1)

# Generate predictions
python tools/test.py \
    configs/sem_fpn/fpn_tinyvim_b_cityscapes_80k_2xa100.py \
    ${BEST_CKPT} \
    --format-only \
    --eval-options "imgfile_prefix=results/cityscapes_test_predictions" \
    --cfg-options \
        data.test.img_dir=leftImg8bit/test \
        data.test.ann_dir=gtFine/test
```

**What this does:**
- Runs inference on all 1,525 test images
- Generates predictions in Cityscapes format
- Saves results to `results/cityscapes_test_predictions/`

**Expected output:**
```
Processing test images...
[>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>] 1525/1525
Results saved to: results/cityscapes_test_predictions/
```

### Step 10: Prepare Submission

#### Verify Predictions

```bash
# Check number of predictions
find results/cityscapes_test_predictions -name "*.png" | wc -l
# Expected: 1525

# Verify naming format (should end with _leftImg8bit.png or similar)
ls results/cityscapes_test_predictions/ | head -5
```

**Expected format:**
```
berlin_000000_000019_leftImg8bit.png
berlin_000001_000019_leftImg8bit.png
...
```

#### Create Submission Package

```bash
# Create zip file for submission
cd results
zip -r cityscapes_test_predictions.zip cityscapes_test_predictions/
cd ..

# Verify zip file
unzip -l results/cityscapes_test_predictions.zip | head -20
```

#### Submit to Cityscapes Server

1. Go to: https://www.cityscapes-dataset.com/submit/
2. Log in with your Cityscapes account
3. Select "Semantic Labeling" task
4. Upload `cityscapes_test_predictions.zip`
5. Add method description (e.g., "TinyViM-B with FPN")
6. Submit and wait for results

**Submission requirements:**
- Predictions must be in PNG format
- Each prediction must match test image dimensions (1024×2048)
- Pixel values must be in trainId format (0-18 for valid classes, 255 for void)
- File naming must match Cityscapes convention

### Step 11: Visualize Predictions (Optional)

```bash
# Visualize predictions on validation set
python tools/test.py \
    configs/sem_fpn/fpn_tinyvim_b_cityscapes_80k_2xa100.py \
    ${BEST_CKPT} \
    --show-dir results/vis_cityscapes_val \
    --opacity 0.5 \
    --cfg-options \
        data.test.img_dir=leftImg8bit/val \
        data.test.ann_dir=gtFine/val

# View results
open results/vis_cityscapes_val/  # On macOS
# or
xdg-open results/vis_cityscapes_val/  # On Linux
```

---

## Performance Optimization for 2x A100

### Achieved Optimizations

The provided config (`fpn_tinyvim_b_cityscapes_80k_2xa100.py`) includes:

✅ **Increased batch size**: 2 samples per GPU (vs 1 for generic setup)
✅ **Mixed precision training**: FP16 for 40-50% speedup on A100
✅ **Optimal learning rate**: 0.0001 scaled for batch size of 4
✅ **Increased data workers**: 4 workers per GPU for faster data loading
✅ **NCCL optimization**: Enabled P2P communication between GPUs

### Expected Performance

| Metric | Value |
|--------|-------|
| Training time | 10-15 hours |
| Iteration time | 0.4-0.6 sec/iter |
| GPU memory usage | 15-20 GB per GPU |
| Validation mIoU | 78-80% |
| Final loss | ~0.4-0.5 |

### Further Optimization (Optional)

If you want even faster training, you can increase batch size:

```python
# In fpn_tinyvim_b_cityscapes_80k_2xa100.py
data = dict(
    samples_per_gpu=4,  # Increase from 2 to 4
    workers_per_gpu=4,
)

# Scale learning rate accordingly
optimizer = dict(type='AdamW', lr=0.0002, weight_decay=0.0001)  # 2x LR for 2x batch size
```

**Note**: Batch size of 4 per GPU uses ~30-35 GB memory, still fits on A100.

---

## Troubleshooting

### Issue: Out of Memory (OOM)

**Symptoms:**
```
RuntimeError: CUDA out of memory
```

**Solutions:**
1. Reduce batch size to 1:
   ```python
   data = dict(samples_per_gpu=1, ...)
   ```

2. Reduce crop size:
   ```python
   # In configs/_base_/datasets/cityscapes.py
   crop_size = (384, 768)  # Instead of (512, 1024)
   ```

3. Disable mixed precision:
   ```python
   # Comment out in config
   # fp16 = dict(loss_scale='dynamic')
   ```

### Issue: NaN Loss

**Symptoms:**
```
Iter [1234/80000] loss: nan
```

**Solutions:**
1. Lower learning rate:
   ```python
   optimizer = dict(type='AdamW', lr=0.00005, weight_decay=0.0001)
   ```

2. Check pretrained checkpoint is compatible:
   ```bash
   python -c "
   import torch
   ckpt = torch.load('pretrain/TinyViM_B_300e.pth')
   print(ckpt.keys())
   "
   ```

3. Verify data labels are valid (0-18, 255):
   ```bash
   python -c "
   import numpy as np
   from PIL import Image
   img = Image.open('data/cityscapes/gtFine/train/aachen/aachen_000000_000019_gtFine_labelTrainIds.png')
   arr = np.array(img)
   print(f'Unique values: {np.unique(arr)}')
   print(f'Min: {arr.min()}, Max: {arr.max()}')
   "
   ```

### Issue: Slow Training

**Symptoms:**
- Iteration time > 1 second
- GPU utilization < 80%

**Solutions:**
1. Increase data workers:
   ```python
   data = dict(workers_per_gpu=8, ...)  # Increase from 4
   ```

2. Check CPU bottleneck:
   ```bash
   htop  # Check if CPUs are maxed out
   ```

3. Use faster data loading:
   ```bash
   # Install faster image loader
   pip install pillow-simd
   ```

### Issue: Low Validation mIoU

**Symptoms:**
- mIoU < 70% after 40k iterations

**Checklist:**
- [ ] Annotations converted correctly (`*_labelTrainIds.png` exists)
- [ ] Pretrained checkpoint loaded (check log for "load checkpoint from...")
- [ ] Learning rate not too high/low
- [ ] `reduce_zero_label=True` in dataset config
- [ ] Training long enough (80k iterations)

**Solutions:**
1. Verify data:
   ```bash
   python tools/browse_dataset.py \
       configs/sem_fpn/fpn_tinyvim_b_cityscapes_80k_2xa100.py
   ```

2. Try longer training:
   ```python
   runner = dict(type='IterBasedRunner', max_iters=160000)  # Double iterations
   ```

3. Use multi-scale testing:
   ```bash
   python tools/test.py ... --aug-test
   ```

### Issue: Can't Find Checkpoint

**Symptoms:**
```
Error: No checkpoint found at work_dirs/.../best_mIoU_*.pth
```

**Solution:**
```bash
# List all checkpoints
ls -lh work_dirs/fpn_tinyvim_b_cityscapes_80k_2xa100/*.pth

# Use latest checkpoint instead
CKPT="work_dirs/fpn_tinyvim_b_cityscapes_80k_2xa100/latest.pth"
```

---

## Expected Results Summary

### Training Metrics

| Iteration | Loss | Val mIoU | Time Elapsed |
|-----------|------|----------|--------------|
| 4,000     | 1.2  | ~65%     | ~1 hour      |
| 8,000     | 0.9  | ~68%     | ~2 hours     |
| 16,000    | 0.7  | ~72%     | ~4 hours     |
| 32,000    | 0.5  | ~76%     | ~8 hours     |
| 40,000    | 0.5  | ~77%     | ~10 hours    |
| 80,000    | 0.4  | **78-80%** | **12-15 hours** |

### Per-Class IoU (Expected)

| Class       | IoU (%) |
|-------------|---------|
| road        | 98.0    |
| sidewalk    | 84.0    |
| building    | 92.0    |
| wall        | 55.0    |
| fence       | 62.0    |
| pole        | 63.0    |
| traffic light | 70.0  |
| traffic sign | 78.0   |
| vegetation  | 92.0    |
| terrain     | 72.0    |
| sky         | 94.0    |
| person      | 82.0    |
| rider       | 63.0    |
| car         | 94.0    |
| truck       | 78.0    |
| bus         | 86.0    |
| train       | 79.0    |
| motorcycle  | 65.0    |
| bicycle     | 76.0    |

---

## Quick Reference Commands

```bash
# 1. Convert annotations
python tools/convert_datasets/cityscapes.py data/cityscapes --gt-dir gtFine --nproc 8

# 2. Train
bash train_cityscapes_2xa100.sh

# 3. Evaluate
bash tools/dist_test.sh configs/sem_fpn/fpn_tinyvim_b_cityscapes_80k_2xa100.py \
    work_dirs/fpn_tinyvim_b_cityscapes_80k_2xa100/best_mIoU_*.pth 2 --eval mIoU

# 4. Generate test predictions
bash generate_test_predictions.sh

# 5. Create submission zip
cd results && zip -r cityscapes_test_predictions.zip cityscapes_test_predictions/ && cd ..
```

---

## Files Created

This guide uses the following files:

1. **Config files:**
   - `configs/_base_/datasets/cityscapes.py` - Dataset configuration
   - `configs/sem_fpn/fpn_tinyvim_b_cityscapes_80k_2xa100.py` - Optimized model config

2. **Scripts:**
   - `train_cityscapes_2xa100.sh` - Training script
   - `generate_test_predictions.sh` - Test prediction script

3. **Output directories:**
   - `work_dirs/fpn_tinyvim_b_cityscapes_80k_2xa100/` - Checkpoints and logs
   - `results/cityscapes_test_predictions/` - Test predictions

---

## Support

If you encounter issues not covered here:

1. Check MMSegmentation docs: https://mmsegmentation.readthedocs.io/
2. Check Cityscapes dataset docs: https://www.cityscapes-dataset.com/
3. Review training logs carefully for error messages
4. Verify all prerequisite steps completed successfully

Good luck with your training! 🚀
