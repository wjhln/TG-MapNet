_base_ = [
    './nusc_newsplit_480_60x30_24e.py'
]

model = dict(
    traj_prior_cfg=dict(
        in_channels=4,
        hidden_channels=64,
        out_channels=256,
    ),
)

train_pipeline = [
    dict(
        type='VectorizeMap',
        coords_dim=2,
        roi_size=(60, 30),
        sample_num=20,
        normalize=True,
        permute=True,
    ),
    dict(
        type='RasterizeTrajectoryPrior',
        roi_size=(60, 30),
        bev_h=50,
        bev_w=100,
    ),
    dict(type='LoadMultiViewImagesFromFiles', to_float32=True),
    dict(type='PhotoMetricDistortionMultiViewImage'),
    dict(type='ResizeMultiViewImages',
         size=(480, 800),
         change_intrinsics=True,
         ),
    dict(type='Normalize3D',
         mean=[103.530, 116.280, 123.675],
         std=[1.0, 1.0, 1.0],
         to_rgb=False),
    dict(type='PadMultiViewImages', size_divisor=32),
    dict(type='FormatBundleMap'),
    dict(type='Collect3D', keys=['img', 'vectors', 'trajectory_prior'], meta_keys=(
        'token', 'ego2img', 'sample_idx', 'ego2global_translation',
        'ego2global_rotation', 'img_shape', 'scene_name'))
]

test_pipeline = [
    dict(
        type='RasterizeTrajectoryPrior',
        roi_size=(60, 30),
        bev_h=50,
        bev_w=100,
    ),
    dict(type='LoadMultiViewImagesFromFiles', to_float32=True),
    dict(type='ResizeMultiViewImages',
         size=(480, 800),
         change_intrinsics=True,
         ),
    dict(type='Normalize3D',
         mean=[103.530, 116.280, 123.675],
         std=[1.0, 1.0, 1.0],
         to_rgb=False),
    dict(type='PadMultiViewImages', size_divisor=32),
    dict(type='FormatBundleMap'),
    dict(type='Collect3D', keys=['img', 'trajectory_prior'], meta_keys=(
        'token', 'ego2img', 'sample_idx', 'ego2global_translation',
        'ego2global_rotation', 'img_shape', 'scene_name'))
]

eval_config = dict(
    type='NuscDataset',
    data_root='./datasets/nuScenes',
    ann_file='./datasets/nuScenes/nuscenes_map_infos_val_newsplit.pkl',
    meta=dict(
        use_lidar=False,
        use_camera=True,
        use_radar=False,
        use_map=False,
        use_external=False,
        output_format='vector'),
    roi_size=(60, 30),
    cat2id={
        'ped_crossing': 0,
        'divider': 1,
        'boundary': 2,
    },
    pipeline=[
        dict(
            type='VectorizeMap',
            coords_dim=2,
            simplify=True,
            normalize=False,
            roi_size=(60, 30)
        ),
        dict(
            type='RasterizeTrajectoryPrior',
            roi_size=(60, 30),
            bev_h=50,
            bev_w=100,
        ),
        dict(type='FormatBundleMap'),
        dict(type='Collect3D', keys=['vectors', 'trajectory_prior'], meta_keys=['token'])
    ],
    interval=1,
)

data = dict(
    train=dict(pipeline=train_pipeline),
    val=dict(pipeline=test_pipeline, eval_config=eval_config),
    test=dict(pipeline=test_pipeline, eval_config=eval_config),
)
