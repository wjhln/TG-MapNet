import mmcv
import numpy as np
from os import path as osp
from pyquaternion import Quaternion
import argparse
from nusc_split import TRAIN_SCENES, VAL_SCENES

nus_categories = ('car', 'truck', 'trailer', 'bus', 'construction_vehicle',
                  'bicycle', 'motorcycle', 'pedestrian', 'traffic_cone',
                  'barrier')

nus_attributes = ('cycle.with_rider', 'cycle.without_rider',
                  'pedestrian.moving', 'pedestrian.standing',
                  'pedestrian.sitting_lying_down', 'vehicle.moving',
                  'vehicle.parked', 'vehicle.stopped', 'None')

FAIL_SCENES = ['scene-0499', 'scene-0502', 'scene-0515', 'scene-0517']
TRACKING_CATEGORY_PREFIXES = (
    'vehicle.car',
    'vehicle.truck',
    'vehicle.trailer',
    'vehicle.bus',
    'vehicle.construction',
    'vehicle.bicycle',
    'vehicle.motorcycle',
    'human.pedestrian',
)

def parse_args():
    parser = argparse.ArgumentParser(description='Data converter arg parser')
    parser.add_argument(
        '--data-root',
        type=str,
        help='specify the root path of dataset')
    parser.add_argument(
        '--newsplit',
        action='store_true')
    parser.add_argument(
        '-v','--version',
        choices=['v1.0-mini', 'v1.0-trainval', 'v1.0-test'],
        default='v1.0-trainval')
    parser.add_argument(
        '--history-steps',
        type=int,
        default=6,
        help='number of keyframe annotations to trace per current agent; '
             'nuScenes keyframe annotations are 2Hz and we use 6 steps (~3s) by default')
    
    args = parser.parse_args()
    return args

def collect_agent_histories(nusc, sample, history_steps=6):
    """Collect per-actor history trajectories from current frame backward.

    The returned points are ordered from current frame to older history frames.
    Only annotations present in the current frame are traced, which avoids using
    future information and matches online mapping usage.
    nuScenes provides keyframe annotations at 2Hz, so the default 6-step window
    corresponds to about 3 seconds of history.
    """

    agent_histories = []

    for ann_token in sample['anns']:
        ann = nusc.get('sample_annotation', ann_token)
        category_name = ann['category_name']
        if not any(category_name.startswith(prefix) for prefix in TRACKING_CATEGORY_PREFIXES):
            continue

        points_global = []
        timestamps = []
        ann_tokens = []
        step = 0
        curr_ann = ann
        while curr_ann is not None and step < history_steps:
            curr_sample = nusc.get('sample', curr_ann['sample_token'])
            translation = curr_ann['translation']
            points_global.append([translation[0], translation[1]])
            timestamps.append(curr_sample['timestamp'])
            ann_tokens.append(curr_ann['token'])

            prev_token = curr_ann['prev']
            if prev_token == '':
                curr_ann = None
            else:
                curr_ann = nusc.get('sample_annotation', prev_token)
            step += 1

        if len(points_global) < 2:
            continue

        agent_histories.append(
            dict(
                instance_token=ann['instance_token'],
                category_name=category_name,
                points_global=points_global,
                timestamps=timestamps,
                ann_tokens=ann_tokens,
            ))

    return agent_histories


def collect_ego_history(nusc, sample, history_steps=6):
    """Collect ego history from current sample backward along the sample chain.

    The returned points are ordered from current frame to older history frames.
    """

    points_global = []
    timestamps = []
    sample_tokens = []
    step = 0
    curr_sample = sample

    while curr_sample is not None and step < history_steps:
        lidar_token = curr_sample['data']['LIDAR_TOP']
        sd_rec = nusc.get('sample_data', lidar_token)
        pose_record = nusc.get('ego_pose', sd_rec['ego_pose_token'])
        translation = pose_record['translation']

        points_global.append([translation[0], translation[1]])
        timestamps.append(curr_sample['timestamp'])
        sample_tokens.append(curr_sample['token'])

        prev_token = curr_sample['prev']
        if prev_token == '':
            curr_sample = None
        else:
            curr_sample = nusc.get('sample', prev_token)
        step += 1

    return dict(
        points_global=points_global,
        timestamps=timestamps,
        sample_tokens=sample_tokens,
    )

def create_nuscenes_infos_map(root_path,
                            dest_path=None,
                            info_prefix='nuscenes',
                            version='v1.0-trainval',
                            new_split=False,
                            history_steps=6):
    """Create info file for map learning task on nuscene dataset.

    Given the raw data, generate its related info file in pkl format.

    Args:
        root_path (str): Path of the data root.
        info_prefix (str): Prefix of the info file to be generated.
        version (str): Version of the data.
            Default: 'v1.0-trainval'
        history_steps (int): Number of current-to-past keyframe annotations to
            keep per agent. Default is 6 (~3 seconds at 2Hz).
    """
    from nuscenes.nuscenes import NuScenes
    nusc = NuScenes(version=version, dataroot=root_path, verbose=True)
    from nuscenes.utils import splits
    assert version in ['v1.0-trainval', 'v1.0-test', 'v1.0-mini']
    if version == 'v1.0-trainval':
        train_scenes = splits.train
        val_scenes = splits.val
    elif version == 'v1.0-test':
        train_scenes = splits.test
        val_scenes = []
    else:
        train_scenes = splits.mini_train
        val_scenes = splits.mini_val
    
    if new_split:
        train_scenes = TRAIN_SCENES
        val_scenes = VAL_SCENES

    test = 'test' in version
    if test:
        print('test scene: {}'.format(len(train_scenes)))
    else:
        print('train scene: {}, val scene: {}'.format(
            len(train_scenes), len(val_scenes)))
    
    train_samples, val_samples, test_samples = [], [], []
    
    train_sample_idx = 0
    val_sample_idx = 0
    for sample in mmcv.track_iter_progress(nusc.sample):
        lidar_token = sample['data']['LIDAR_TOP']
        sd_rec = nusc.get('sample_data', sample['data']['LIDAR_TOP'])
        cs_record = nusc.get('calibrated_sensor',
                             sd_rec['calibrated_sensor_token'])
        pose_record = nusc.get('ego_pose', sd_rec['ego_pose_token'])
        lidar_path, boxes, _ = nusc.get_sample_data(lidar_token)

        mmcv.check_file_exist(lidar_path)
        scene_record = nusc.get('scene', sample['scene_token'])
        log_record = nusc.get('log', scene_record['log_token'])
        location = log_record['location']
        scene_name = scene_record['name']
        if scene_name in FAIL_SCENES: continue
        info = {
            'lidar_path': lidar_path,
            'token': sample['token'],
            'cams': {},
            
            'lidar2ego_translation': cs_record['translation'],
            'lidar2ego_rotation': cs_record['rotation'],
            'e2g_translation': pose_record['translation'],
            'e2g_rotation': pose_record['rotation'],
            'timestamp': sample['timestamp'],
            'location': location,
            'scene_name': scene_name,
            'agent_histories': collect_agent_histories(
                nusc, sample, history_steps=history_steps),
            'ego_history': collect_ego_history(
                nusc, sample, history_steps=history_steps),
        }

        # obtain 6 image's information per frame
        camera_types = [
            'CAM_FRONT',
            'CAM_FRONT_RIGHT',
            'CAM_FRONT_LEFT',
            'CAM_BACK',
            'CAM_BACK_LEFT',
            'CAM_BACK_RIGHT',
        ]
        for cam in camera_types:
            cam_token = sample['data'][cam]
            sd_rec = nusc.get('sample_data', cam_token)
            cs_record = nusc.get('calibrated_sensor', sd_rec['calibrated_sensor_token'])

            cam2ego_rotation = Quaternion(cs_record['rotation']).rotation_matrix
            cam2ego_translation = np.array(cs_record['translation'])

            ego2cam_rotation = cam2ego_rotation.T
            ego2cam_translation = ego2cam_rotation.dot(-cam2ego_translation)

            transform_matrix = np.eye(4) #ego2cam
            transform_matrix[:3, :3] = ego2cam_rotation
            transform_matrix[:3, 3] = ego2cam_translation

            cam_info = dict(
                extrinsics=transform_matrix, # ego2cam
                intrinsics=cs_record['camera_intrinsic'],
                img_fpath=str(nusc.get_sample_data_path(sd_rec['token']))
            )
            info['cams'][cam] = cam_info
        
        if scene_name in train_scenes:
            info.update({
                'sample_idx': train_sample_idx,
                'prev': train_sample_idx - 1,
                'next': train_sample_idx + 1,
            })
            if sample['prev'] == '':
                info['prev'] = -1
            if sample['next'] == '':
                info['next'] = -1
            train_samples.append(info)
            train_sample_idx += 1
        elif scene_name in val_scenes:
            info.update({
                'sample_idx': val_sample_idx,
                'prev': val_sample_idx - 1,
                'next': val_sample_idx + 1,
            })
            if sample['prev'] == '':
                info['prev'] = -1
            if sample['next'] == '':
                info['next'] = -1
            val_sample_idx += 1
            val_samples.append(info)
        else:
            test_samples.append(info)
    
    if dest_path is None:
        dest_path = root_path
    
    if test:
        info_path = osp.join(dest_path, f'{info_prefix}_map_infos_test.pkl')
        print(f'saving test set to {info_path}')
        mmcv.dump(test_samples, info_path)

    else:
        # for training set
        if new_split:
            info_path = osp.join(dest_path, f'{info_prefix}_map_infos_train_newsplit.pkl')
        else:
            info_path = osp.join(dest_path, f'{info_prefix}_map_infos_train.pkl')
        print(f'saving training set to {info_path}')
        mmcv.dump(train_samples, info_path)

        # for val set
        if new_split:
            info_path = osp.join(dest_path, f'{info_prefix}_map_infos_val_newsplit.pkl')
        else:
            info_path = osp.join(dest_path, f'{info_prefix}_map_infos_val.pkl')
        print(f'saving validation set to {info_path}')
        mmcv.dump(val_samples, info_path)


if __name__ == '__main__':
    args = parse_args()

    create_nuscenes_infos_map(
        root_path=args.data_root,
        version=args.version,
        new_split=args.newsplit,
        history_steps=args.history_steps)
