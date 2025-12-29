_base_ = [
    '../_base_/models/fpn_r50.py',
    '../_base_/datasets/cityscapes.py',
    '../_base_/default_runtime.py',
    '../_base_/schedules/schedule_80k.py'
]
# model settings
model = dict(
    type='EncoderDecoder',
    backbone=dict(
        type='TinyViM_B',
        style='pytorch',
        fork_feat=True,
        init_cfg=dict(
            type='Pretrained',
            checkpoint='pretrain/TinyViM_B_300e.pth',
        ),
    ),
    neck=dict(in_channels=[48, 96, 192, 384]),
    decode_head=dict(num_classes=19))

# Optimized for 2x A100 GPUs (40GB/80GB)
# Increase batch size to take advantage of A100 memory
data = dict(
    samples_per_gpu=2,  # 2 samples per GPU = effective batch size of 4
    workers_per_gpu=4,  # Increase workers for faster data loading
)

# optimizer - scale LR for effective batch size of 4
# Base LR: 0.0001 for batch_size=16
# Scaled LR: 0.0001 * (4/16) = 0.000025, but we use 0.0001 for better convergence with smaller BS
optimizer = dict(type='AdamW', lr=0.0001, weight_decay=0.0001)
optimizer_config = dict()

# learning policy
lr_config = dict(policy='poly', power=0.9, min_lr=1e-6, by_epoch=False)

# runtime settings
runner = dict(type='IterBasedRunner', max_iters=80000)
checkpoint_config = dict(by_epoch=False, interval=8000, max_keep_ckpts=3)
evaluation = dict(interval=4000, metric='mIoU', save_best='mIoU')

# Mixed precision training for faster training on A100
fp16 = dict(loss_scale='dynamic')

# Additional logging
log_config = dict(
    interval=50,
    hooks=[
        dict(type='TextLoggerHook', by_epoch=False),
    ])
