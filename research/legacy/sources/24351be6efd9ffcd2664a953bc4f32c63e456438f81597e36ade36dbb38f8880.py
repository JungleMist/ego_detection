auto_scale_lr = dict(base_batch_size=32, enable=False)
backend_args = None
class_head_path = 'model.roi_head.bbox_head.num_classes'
custom_hooks = [
    dict(
        num_last_epochs=5,
        switch_pipeline=[
            dict(backend_args=None, type='LoadImageFromFile'),
            dict(type='LoadAnnotations', with_bbox=True),
            dict(keep_ratio=True, scale=(
                960,
                960,
            ), type='Resize'),
            dict(
                pad_val=dict(img=(
                    114,
                    114,
                    114,
                )),
                size=(
                    960,
                    960,
                ),
                type='Pad'),
            dict(
                border_val=(
                    114,
                    114,
                    114,
                ),
                max_rotate_degree=5.0,
                max_shear_degree=2.0,
                max_translate_ratio=0.1,
                output_size=(
                    960,
                    960,
                ),
                scaling_ratio_range=(
                    0.5,
                    1.5,
                ),
                type='YOLO26RandomAffine'),
            dict(hgain=0.015, sgain=0.7, type='YOLO26HSVRandomAug', vgain=0.4),
            dict(direction='horizontal', prob=0.5, type='RandomFlip'),
            dict(
                cutout_shape=[
                    (
                        48,
                        48,
                    ),
                    (
                        72,
                        72,
                    ),
                    (
                        96,
                        96,
                    ),
                ],
                fill_in=(
                    114,
                    114,
                    114,
                ),
                n_holes=(
                    0,
                    1,
                ),
                type='CutOut'),
            dict(
                keep_empty=False,
                min_gt_bbox_wh=(
                    2,
                    2,
                ),
                type='FilterAnnotations'),
            dict(type='PackDetInputs'),
        ],
        type='CloseMosaicHook'),
    dict(
        check_finite=True,
        min_delta=1e-06,
        monitor='coco/bbox_mAP',
        patience=5,
        rule='greater',
        strict=True,
        type='EarlyStoppingHook'),
]
custom_imports = dict(
    allow_failed_imports=False, imports=[
        'ego_detection.mm_augmentation',
    ])
data_root = '../data/'
dataset_type = 'CocoDataset'
default_hooks = dict(
    checkpoint=dict(
        interval=1,
        max_keep_ckpts=3,
        rule='greater',
        save_best='coco/bbox_mAP',
        save_last=True,
        type='CheckpointHook'),
    logger=dict(interval=50, type='LoggerHook'),
    param_scheduler=dict(type='ParamSchedulerHook'),
    sampler_seed=dict(type='DistSamplerSeedHook'),
    timer=dict(type='IterTimerHook'),
    visualization=dict(type='DetVisualizationHook'))
default_scope = 'mmdet'
effective_batch_size = 64
env_cfg = dict(
    cudnn_benchmark=False,
    dist_cfg=dict(backend='nccl'),
    mp_cfg=dict(mp_start_method='fork', opencv_num_threads=0))
experiment_img_scale = (
    960,
    960,
)
experiment_load_pipeline = [
    dict(backend_args=None, type='LoadImageFromFile'),
    dict(type='LoadAnnotations', with_bbox=True),
    dict(keep_ratio=True, scale=(
        960,
        960,
    ), type='Resize'),
    dict(pad_val=dict(img=(
        114,
        114,
        114,
    )), size=(
        960,
        960,
    ), type='Pad'),
]
experiment_single_image_pipeline = [
    dict(
        border_val=(
            114,
            114,
            114,
        ),
        max_rotate_degree=5.0,
        max_shear_degree=2.0,
        max_translate_ratio=0.1,
        output_size=(
            960,
            960,
        ),
        scaling_ratio_range=(
            0.5,
            1.5,
        ),
        type='YOLO26RandomAffine'),
    dict(hgain=0.015, sgain=0.7, type='YOLO26HSVRandomAug', vgain=0.4),
    dict(direction='horizontal', prob=0.5, type='RandomFlip'),
    dict(
        cutout_shape=[
            (
                48,
                48,
            ),
            (
                72,
                72,
            ),
            (
                96,
                96,
            ),
        ],
        fill_in=(
            114,
            114,
            114,
        ),
        n_holes=(
            0,
            1,
        ),
        type='CutOut'),
    dict(keep_empty=False, min_gt_bbox_wh=(
        2,
        2,
    ), type='FilterAnnotations'),
    dict(type='PackDetInputs'),
]
final_train_pipeline = [
    dict(backend_args=None, type='LoadImageFromFile'),
    dict(type='LoadAnnotations', with_bbox=True),
    dict(keep_ratio=True, scale=(
        960,
        960,
    ), type='Resize'),
    dict(pad_val=dict(img=(
        114,
        114,
        114,
    )), size=(
        960,
        960,
    ), type='Pad'),
    dict(
        border_val=(
            114,
            114,
            114,
        ),
        max_rotate_degree=5.0,
        max_shear_degree=2.0,
        max_translate_ratio=0.1,
        output_size=(
            960,
            960,
        ),
        scaling_ratio_range=(
            0.5,
            1.5,
        ),
        type='YOLO26RandomAffine'),
    dict(hgain=0.015, sgain=0.7, type='YOLO26HSVRandomAug', vgain=0.4),
    dict(direction='horizontal', prob=0.5, type='RandomFlip'),
    dict(
        cutout_shape=[
            (
                48,
                48,
            ),
            (
                72,
                72,
            ),
            (
                96,
                96,
            ),
        ],
        fill_in=(
            114,
            114,
            114,
        ),
        n_holes=(
            0,
            1,
        ),
        type='CutOut'),
    dict(keep_empty=False, min_gt_bbox_wh=(
        2,
        2,
    ), type='FilterAnnotations'),
    dict(type='PackDetInputs'),
]
launcher = 'none'
load_from = 'outputs/20261020/faster_rcnn_r50_fpn_giou_adamw_80e_960p_accum64_es5_aug/20261020112651/checkpoints/best.pth'
log_level = 'INFO'
log_processor = dict(by_epoch=True, type='LogProcessor', window_size=50)
max_epochs = 80
metainfo = dict(
    classes=[
        'pillow',
        'box',
        'book',
        'bottle',
        'chair',
        'mug',
        'door',
        'shelf',
        'plate',
        'sofa',
    ],
    palette=[
        (
            220,
            20,
            60,
        ),
        (
            119,
            11,
            32,
        ),
        (
            0,
            0,
            142,
        ),
        (
            0,
            0,
            230,
        ),
        (
            106,
            0,
            228,
        ),
        (
            0,
            60,
            100,
        ),
        (
            0,
            80,
            100,
        ),
        (
            0,
            0,
            70,
        ),
        (
            0,
            0,
            192,
        ),
        (
            250,
            170,
            30,
        ),
    ])
model = dict(
    backbone=dict(
        depth=50,
        frozen_stages=1,
        init_cfg=dict(checkpoint='torchvision://resnet50', type='Pretrained'),
        norm_cfg=dict(requires_grad=False, type='BN'),
        norm_eval=True,
        num_stages=4,
        out_indices=(
            0,
            1,
            2,
            3,
        ),
        style='pytorch',
        type='ResNet'),
    data_preprocessor=dict(
        bgr_to_rgb=True,
        mean=[
            123.675,
            116.28,
            103.53,
        ],
        pad_size_divisor=32,
        std=[
            58.395,
            57.12,
            57.375,
        ],
        type='DetDataPreprocessor'),
    neck=dict(
        in_channels=[
            256,
            512,
            1024,
            2048,
        ],
        num_outs=5,
        out_channels=256,
        type='FPN'),
    roi_head=dict(
        bbox_head=dict(
            bbox_coder=dict(
                target_means=[
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                ],
                target_stds=[
                    0.1,
                    0.1,
                    0.2,
                    0.2,
                ],
                type='DeltaXYWHBBoxCoder'),
            fc_out_channels=1024,
            in_channels=256,
            loss_bbox=dict(loss_weight=10.0, type='GIoULoss'),
            loss_cls=dict(
                loss_weight=1.0, type='CrossEntropyLoss', use_sigmoid=False),
            num_classes=10,
            reg_class_agnostic=False,
            reg_decoded_bbox=True,
            roi_feat_size=7,
            type='Shared2FCBBoxHead'),
        bbox_roi_extractor=dict(
            featmap_strides=[
                4,
                8,
                16,
                32,
            ],
            out_channels=256,
            roi_layer=dict(output_size=7, sampling_ratio=0, type='RoIAlign'),
            type='SingleRoIExtractor'),
        type='StandardRoIHead'),
    rpn_head=dict(
        anchor_generator=dict(
            ratios=[
                0.5,
                1.0,
                2.0,
            ],
            scales=[
                8,
            ],
            strides=[
                4,
                8,
                16,
                32,
                64,
            ],
            type='AnchorGenerator'),
        bbox_coder=dict(
            target_means=[
                0.0,
                0.0,
                0.0,
                0.0,
            ],
            target_stds=[
                1.0,
                1.0,
                1.0,
                1.0,
            ],
            type='DeltaXYWHBBoxCoder'),
        feat_channels=256,
        in_channels=256,
        loss_bbox=dict(loss_weight=1.0, type='L1Loss'),
        loss_cls=dict(
            loss_weight=1.0, type='CrossEntropyLoss', use_sigmoid=True),
        type='RPNHead'),
    test_cfg=dict(
        rcnn=dict(
            max_per_img=100,
            nms=dict(iou_threshold=0.5, type='nms'),
            score_thr=0.05),
        rpn=dict(
            max_per_img=1000,
            min_bbox_size=0,
            nms=dict(iou_threshold=0.7, type='nms'),
            nms_pre=1000)),
    train_cfg=dict(
        rcnn=dict(
            assigner=dict(
                ignore_iof_thr=-1,
                match_low_quality=False,
                min_pos_iou=0.5,
                neg_iou_thr=0.5,
                pos_iou_thr=0.5,
                type='MaxIoUAssigner'),
            debug=False,
            pos_weight=-1,
            sampler=dict(
                add_gt_as_proposals=True,
                neg_pos_ub=-1,
                num=512,
                pos_fraction=0.25,
                type='RandomSampler')),
        rpn=dict(
            allowed_border=-1,
            assigner=dict(
                ignore_iof_thr=-1,
                match_low_quality=True,
                min_pos_iou=0.3,
                neg_iou_thr=0.3,
                pos_iou_thr=0.7,
                type='MaxIoUAssigner'),
            debug=False,
            pos_weight=-1,
            sampler=dict(
                add_gt_as_proposals=False,
                neg_pos_ub=-1,
                num=256,
                pos_fraction=0.5,
                type='RandomSampler')),
        rpn_proposal=dict(
            max_per_img=1000,
            min_bbox_size=0,
            nms=dict(iou_threshold=0.7, type='nms'),
            nms_pre=2000)),
    type='FasterRCNN')
optim_wrapper = dict(
    accumulative_counts=2,
    clip_grad=dict(max_norm=0.1, norm_type=2),
    optimizer=dict(
        betas=(
            0.9,
            0.999,
        ), lr=0.0004, type='AdamW', weight_decay=0.0001),
    paramwise_cfg=dict(custom_keys=dict(backbone=dict(lr_mult=0.1))),
    type='OptimWrapper')
param_scheduler = [
    dict(
        begin=0,
        by_epoch=True,
        end=80,
        gamma=0.1,
        milestones=[
            64,
        ],
        type='MultiStepLR'),
]
randomness = dict(deterministic=True, diff_rank_seed=False, seed=3407)
resolved_auto_scale_lr = dict(
    base_batch_size=32, effective_batch_size=64, factor=2.0)
resume = False
test_cfg = dict(type='TestLoop')
test_dataloader = dict(
    batch_size=1,
    dataset=dict(
        ann_file='val.json',
        backend_args=None,
        data_prefix=dict(img='images/'),
        data_root='/home/sujunhang/ego_detection/resource/data/',
        metainfo=dict(
            classes=(
                'pillow',
                'box',
                'book',
                'bottle',
                'chair',
                'mug',
                'door',
                'shelf',
                'plate',
                'sofa',
            ),
            palette=[
                (
                    220,
                    20,
                    60,
                ),
                (
                    119,
                    11,
                    32,
                ),
                (
                    0,
                    0,
                    142,
                ),
                (
                    0,
                    0,
                    230,
                ),
                (
                    106,
                    0,
                    228,
                ),
                (
                    0,
                    60,
                    100,
                ),
                (
                    0,
                    80,
                    100,
                ),
                (
                    0,
                    0,
                    70,
                ),
                (
                    0,
                    0,
                    192,
                ),
                (
                    250,
                    170,
                    30,
                ),
            ]),
        pipeline=[
            dict(backend_args=None, type='LoadImageFromFile'),
            dict(type='LoadAnnotations', with_bbox=True),
            dict(keep_ratio=True, scale=(
                960,
                960,
            ), type='Resize'),
            dict(
                pad_val=dict(img=(
                    114,
                    114,
                    114,
                )),
                size=(
                    960,
                    960,
                ),
                type='Pad'),
            dict(
                meta_keys=(
                    'img_id',
                    'img_path',
                    'ori_shape',
                    'img_shape',
                    'scale_factor',
                ),
                type='PackDetInputs'),
        ],
        test_mode=True,
        type='CocoDataset'),
    drop_last=False,
    num_workers=2,
    persistent_workers=True,
    sampler=dict(shuffle=False, type='DefaultSampler'))
test_evaluator = dict(
    ann_file='/home/sujunhang/ego_detection/resource/data/val.json',
    format_only=True,
    metric='bbox',
    outfile_prefix=
    '/home/sujunhang/ego_detection/outputs/20261020/faster_rcnn_r50_fpn_giou_adamw_80e_960p_accum64_es5_aug/20261020112651/audits/20261020181232_best_checkpoint/predictions/val',
    type='CocoMetric')
test_pipeline = [
    dict(backend_args=None, type='LoadImageFromFile'),
    dict(keep_ratio=True, scale=(
        960,
        960,
    ), type='Resize'),
    dict(pad_val=dict(img=(
        114,
        114,
        114,
    )), size=(
        960,
        960,
    ), type='Pad'),
    dict(
        meta_keys=(
            'img_id',
            'img_path',
            'ori_shape',
            'img_shape',
            'scale_factor',
        ),
        type='PackDetInputs'),
]
train_cfg = dict(max_epochs=80, type='EpochBasedTrainLoop', val_interval=1)
train_dataloader = dict(
    batch_sampler=dict(type='AspectRatioBatchSampler'),
    batch_size=4,
    dataset=dict(
        ann_file=
        '/home/sujunhang/ego_detection/outputs/20261020/faster_rcnn_r50_fpn_giou_adamw_80e_960p_accum64_es5_aug/20261020112651/derived_data/train.json',
        backend_args=None,
        data_prefix=dict(img='images/'),
        data_root='/home/sujunhang/ego_detection/resource/data/',
        filter_cfg=dict(filter_empty_gt=False, min_size=32),
        metainfo=dict(
            classes=(
                'pillow',
                'box',
                'book',
                'bottle',
                'chair',
                'mug',
                'door',
                'shelf',
                'plate',
                'sofa',
            ),
            palette=[
                (
                    220,
                    20,
                    60,
                ),
                (
                    119,
                    11,
                    32,
                ),
                (
                    0,
                    0,
                    142,
                ),
                (
                    0,
                    0,
                    230,
                ),
                (
                    106,
                    0,
                    228,
                ),
                (
                    0,
                    60,
                    100,
                ),
                (
                    0,
                    80,
                    100,
                ),
                (
                    0,
                    0,
                    70,
                ),
                (
                    0,
                    0,
                    192,
                ),
                (
                    250,
                    170,
                    30,
                ),
            ]),
        pipeline=[
            dict(backend_args=None, type='LoadImageFromFile'),
            dict(type='LoadAnnotations', with_bbox=True),
            dict(keep_ratio=True, scale=(
                960,
                960,
            ), type='Resize'),
            dict(
                pad_val=dict(img=(
                    114,
                    114,
                    114,
                )),
                size=(
                    960,
                    960,
                ),
                type='Pad'),
            dict(
                img_scale=(
                    960,
                    960,
                ),
                max_cached_images=20,
                pad_val=114.0,
                prob=1.0,
                random_pop=True,
                type='CachedMosaic'),
            dict(
                border_val=(
                    114,
                    114,
                    114,
                ),
                max_rotate_degree=5.0,
                max_shear_degree=2.0,
                max_translate_ratio=0.1,
                output_size=(
                    960,
                    960,
                ),
                scaling_ratio_range=(
                    0.5,
                    1.5,
                ),
                type='YOLO26RandomAffine'),
            dict(hgain=0.015, sgain=0.7, type='YOLO26HSVRandomAug', vgain=0.4),
            dict(direction='horizontal', prob=0.5, type='RandomFlip'),
            dict(
                cutout_shape=[
                    (
                        48,
                        48,
                    ),
                    (
                        72,
                        72,
                    ),
                    (
                        96,
                        96,
                    ),
                ],
                fill_in=(
                    114,
                    114,
                    114,
                ),
                n_holes=(
                    0,
                    1,
                ),
                type='CutOut'),
            dict(
                keep_empty=False,
                min_gt_bbox_wh=(
                    2,
                    2,
                ),
                type='FilterAnnotations'),
            dict(type='PackDetInputs'),
        ],
        type='CocoDataset'),
    num_workers=2,
    persistent_workers=True,
    sampler=dict(shuffle=True, type='DefaultSampler'))
train_pipeline = [
    dict(backend_args=None, type='LoadImageFromFile'),
    dict(type='LoadAnnotations', with_bbox=True),
    dict(keep_ratio=True, scale=(
        960,
        960,
    ), type='Resize'),
    dict(pad_val=dict(img=(
        114,
        114,
        114,
    )), size=(
        960,
        960,
    ), type='Pad'),
    dict(
        img_scale=(
            960,
            960,
        ),
        max_cached_images=20,
        pad_val=114.0,
        prob=1.0,
        random_pop=True,
        type='CachedMosaic'),
    dict(
        border_val=(
            114,
            114,
            114,
        ),
        max_rotate_degree=5.0,
        max_shear_degree=2.0,
        max_translate_ratio=0.1,
        output_size=(
            960,
            960,
        ),
        scaling_ratio_range=(
            0.5,
            1.5,
        ),
        type='YOLO26RandomAffine'),
    dict(hgain=0.015, sgain=0.7, type='YOLO26HSVRandomAug', vgain=0.4),
    dict(direction='horizontal', prob=0.5, type='RandomFlip'),
    dict(
        cutout_shape=[
            (
                48,
                48,
            ),
            (
                72,
                72,
            ),
            (
                96,
                96,
            ),
        ],
        fill_in=(
            114,
            114,
            114,
        ),
        n_holes=(
            0,
            1,
        ),
        type='CutOut'),
    dict(keep_empty=False, min_gt_bbox_wh=(
        2,
        2,
    ), type='FilterAnnotations'),
    dict(type='PackDetInputs'),
]
val_cfg = dict(type='ValLoop')
val_dataloader = dict(
    batch_size=1,
    dataset=dict(
        ann_file='val.json',
        backend_args=None,
        data_prefix=dict(img='images/'),
        data_root='/home/sujunhang/ego_detection/resource/data/',
        metainfo=dict(
            classes=(
                'pillow',
                'box',
                'book',
                'bottle',
                'chair',
                'mug',
                'door',
                'shelf',
                'plate',
                'sofa',
            ),
            palette=[
                (
                    220,
                    20,
                    60,
                ),
                (
                    119,
                    11,
                    32,
                ),
                (
                    0,
                    0,
                    142,
                ),
                (
                    0,
                    0,
                    230,
                ),
                (
                    106,
                    0,
                    228,
                ),
                (
                    0,
                    60,
                    100,
                ),
                (
                    0,
                    80,
                    100,
                ),
                (
                    0,
                    0,
                    70,
                ),
                (
                    0,
                    0,
                    192,
                ),
                (
                    250,
                    170,
                    30,
                ),
            ]),
        pipeline=[
            dict(backend_args=None, type='LoadImageFromFile'),
            dict(type='LoadAnnotations', with_bbox=True),
            dict(keep_ratio=True, scale=(
                960,
                960,
            ), type='Resize'),
            dict(
                pad_val=dict(img=(
                    114,
                    114,
                    114,
                )),
                size=(
                    960,
                    960,
                ),
                type='Pad'),
            dict(
                meta_keys=(
                    'img_id',
                    'img_path',
                    'ori_shape',
                    'img_shape',
                    'scale_factor',
                ),
                type='PackDetInputs'),
        ],
        test_mode=True,
        type='CocoDataset'),
    drop_last=False,
    num_workers=2,
    persistent_workers=True,
    sampler=dict(shuffle=False, type='DefaultSampler'))
val_evaluator = dict(
    ann_file='/home/sujunhang/ego_detection/resource/data/val.json',
    backend_args=None,
    format_only=False,
    metric='bbox',
    type='CocoMetric')
val_pipeline = [
    dict(backend_args=None, type='LoadImageFromFile'),
    dict(type='LoadAnnotations', with_bbox=True),
    dict(keep_ratio=True, scale=(
        960,
        960,
    ), type='Resize'),
    dict(pad_val=dict(img=(
        114,
        114,
        114,
    )), size=(
        960,
        960,
    ), type='Pad'),
    dict(
        meta_keys=(
            'img_id',
            'img_path',
            'ori_shape',
            'img_shape',
            'scale_factor',
        ),
        type='PackDetInputs'),
]
vis_backends = [
    dict(type='LocalVisBackend'),
]
visualizer = dict(
    name='visualizer',
    type='DetLocalVisualizer',
    vis_backends=[
        dict(type='LocalVisBackend'),
    ])
work_dir = '/home/sujunhang/ego_detection/outputs/20261020/faster_rcnn_r50_fpn_giou_adamw_80e_960p_accum64_es5_aug/20261020112651/audits/20261020181232_best_checkpoint'
yolo26_final_train_pipeline = [
    dict(backend_args=None, type='LoadImageFromFile'),
    dict(type='LoadAnnotations', with_bbox=True),
    dict(keep_ratio=True, scale=(
        640,
        640,
    ), type='Resize'),
    dict(pad_val=dict(img=(
        114,
        114,
        114,
    )), size=(
        640,
        640,
    ), type='Pad'),
    dict(
        border_val=(
            114,
            114,
            114,
        ),
        max_rotate_degree=0.0,
        max_shear_degree=0.0,
        max_translate_ratio=0.1,
        output_size=(
            640,
            640,
        ),
        scaling_ratio_range=(
            0.5,
            1.5,
        ),
        type='YOLO26RandomAffine'),
    dict(hgain=0.015, sgain=0.7, type='YOLO26HSVRandomAug', vgain=0.4),
    dict(direction='horizontal', prob=0.5, type='RandomFlip'),
    dict(keep_empty=False, min_gt_bbox_wh=(
        2,
        2,
    ), type='FilterAnnotations'),
    dict(type='PackDetInputs'),
]
yolo26_img_scale = (
    640,
    640,
)
yolo26_load_pipeline = [
    dict(backend_args=None, type='LoadImageFromFile'),
    dict(type='LoadAnnotations', with_bbox=True),
    dict(keep_ratio=True, scale=(
        640,
        640,
    ), type='Resize'),
    dict(pad_val=dict(img=(
        114,
        114,
        114,
    )), size=(
        640,
        640,
    ), type='Pad'),
]
yolo26_single_image_pipeline = [
    dict(
        border_val=(
            114,
            114,
            114,
        ),
        max_rotate_degree=0.0,
        max_shear_degree=0.0,
        max_translate_ratio=0.1,
        output_size=(
            640,
            640,
        ),
        scaling_ratio_range=(
            0.5,
            1.5,
        ),
        type='YOLO26RandomAffine'),
    dict(hgain=0.015, sgain=0.7, type='YOLO26HSVRandomAug', vgain=0.4),
    dict(direction='horizontal', prob=0.5, type='RandomFlip'),
    dict(keep_empty=False, min_gt_bbox_wh=(
        2,
        2,
    ), type='FilterAnnotations'),
    dict(type='PackDetInputs'),
]
yolo26_train_pipeline = [
    dict(backend_args=None, type='LoadImageFromFile'),
    dict(type='LoadAnnotations', with_bbox=True),
    dict(keep_ratio=True, scale=(
        640,
        640,
    ), type='Resize'),
    dict(pad_val=dict(img=(
        114,
        114,
        114,
    )), size=(
        640,
        640,
    ), type='Pad'),
    dict(
        img_scale=(
            640,
            640,
        ),
        max_cached_images=20,
        pad_val=114.0,
        prob=1.0,
        random_pop=True,
        type='CachedMosaic'),
    dict(
        border_val=(
            114,
            114,
            114,
        ),
        max_rotate_degree=0.0,
        max_shear_degree=0.0,
        max_translate_ratio=0.1,
        output_size=(
            640,
            640,
        ),
        scaling_ratio_range=(
            0.5,
            1.5,
        ),
        type='YOLO26RandomAffine'),
    dict(hgain=0.015, sgain=0.7, type='YOLO26HSVRandomAug', vgain=0.4),
    dict(direction='horizontal', prob=0.5, type='RandomFlip'),
    dict(keep_empty=False, min_gt_bbox_wh=(
        2,
        2,
    ), type='FilterAnnotations'),
    dict(type='PackDetInputs'),
]
