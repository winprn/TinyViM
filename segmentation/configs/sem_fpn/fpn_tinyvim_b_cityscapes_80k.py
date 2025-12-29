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

# optimizer
optimizer = dict(type='AdamW', lr=0.00005, weight_decay=0.0001)
optimizer_config = dict()
# learning policy
lr_config = dict(policy='poly', power=0.9, min_lr=1e-6, by_epoch=False)
# runtime settings
runner = dict(type='IterBasedRunner', max_iters=80000)
checkpoint_config = dict(by_epoch=False, interval=8000)
evaluation = dict(interval=4000, metric='mIoU', save_best='mIoU')
