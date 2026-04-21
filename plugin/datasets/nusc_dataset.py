from.base_dataset import BaseMapDataset
from .map_utils.nuscmap_extractor import NuscMapExtractor
from mmdet.datasets import DATASETS
import numpy as np
from .visualize.renderer import Renderer
import mmcv
from time import time
from pyquaternion import Quaternion
import math

@DATASETS.register_module()
class NuscDataset(BaseMapDataset):
    """NuScenes map dataset class.

    Args:
        ann_file (str): annotation file path
        cat2id (dict): category to class id
        roi_size (tuple): bev range
        eval_config (Config): evaluation config
        meta (dict): meta information
        pipeline (Config): data processing pipeline config
        interval (int): annotation load interval
        work_dir (str): path to work dir
        test_mode (bool): whether in test mode
    """
    
    def __init__(self, data_root, **kwargs):
        super().__init__(**kwargs)
        self.map_extractor = NuscMapExtractor(data_root, self.roi_size)
        self.renderer = Renderer(self.cat2id, self.roi_size, 'nusc')
    
    def load_annotations(self, ann_file):
        """Load annotations from ann_file.

        Args:
            ann_file (str): Path of the annotation file.

        Returns:
            list[dict]: List of annotations.
        """
        
        start_time = time()
        ann = mmcv.load(ann_file)
        samples = ann[::self.interval]
        
        print(f'collected {len(samples)} samples in {(time() - start_time):.2f}s')
        self.samples = samples

    def _global_points_to_ego(self, points_global, ego2global_translation, ego2global_rotation):
        """Transform global xy points into the current ego frame."""

        points_global = np.asarray(points_global, dtype=np.float32)
        if len(points_global) == 0:
            return points_global

        translation = np.asarray(ego2global_translation, dtype=np.float32)
        rotation = Quaternion(ego2global_rotation).rotation_matrix.astype(np.float32)
        points_global_3d = np.concatenate(
            [points_global, np.zeros((len(points_global), 1), dtype=np.float32)],
            axis=-1)
        points_ego_3d = (rotation.T @ (points_global_3d - translation).T).T
        return points_ego_3d[:, :2]

    def _is_point_in_roi(self, point_ego):
        x, y = point_ego
        half_x = self.roi_size[0] / 2
        half_y = self.roi_size[1] / 2
        return (-half_x <= x <= half_x) and (-half_y <= y <= half_y)

    def _build_vehicle_histories_ego(self, sample):
        """Prepare ego-frame vehicle histories for downstream rasterization/visualization."""

        vehicle_histories_ego = []
        for history in sample.get('agent_histories', []):
            if not history['category_name'].startswith('vehicle.'):
                continue

            points_ego = self._global_points_to_ego(
                history['points_global'],
                sample['e2g_translation'],
                sample['e2g_rotation'])
            if len(points_ego) < 2:
                continue
            if not self._is_point_in_roi(points_ego[0]):
                continue

            vehicle_histories_ego.append(dict(
                instance_token=history['instance_token'],
                category_name=history['category_name'],
                points_ego=points_ego.tolist(),
                timestamps=history.get('timestamps', []),
                ann_tokens=history.get('ann_tokens', []),
            ))

        return vehicle_histories_ego

    def _build_ego_history_ego(self, sample):
        """Prepare ego vehicle history in the current ego frame."""

        ego_history = sample.get('ego_history', dict(points_global=[], timestamps=[], sample_tokens=[]))
        points_ego = self._global_points_to_ego(
            ego_history.get('points_global', []),
            sample['e2g_translation'],
            sample['e2g_rotation'])
        return dict(
            points_ego=points_ego.tolist(),
            timestamps=ego_history.get('timestamps', []),
            sample_tokens=ego_history.get('sample_tokens', []),
        )

    def get_sample(self, idx):
        """Get data sample. For each sample, map extractor will be applied to extract 
        map elements. 

        Args:
            idx (int): data index

        Returns:
            result (dict): dict of input
        """

        sample = self.samples[idx]
        location = sample['location']
        
        map_geoms = self.map_extractor.get_map_geom(location, sample['e2g_translation'], 
                sample['e2g_rotation'])

        map_label2geom = {}
        for k, v in map_geoms.items():
            if k in self.cat2id.keys():
                map_label2geom[self.cat2id[k]] = v
        
        ego2img_rts = []
        for c in sample['cams'].values():
            extrinsic, intrinsic = np.array(
                c['extrinsics']), np.array(c['intrinsics'])
            ego2cam_rt = extrinsic
            viewpad = np.eye(4)
            viewpad[:intrinsic.shape[0], :intrinsic.shape[1]] = intrinsic
            ego2cam_rt = (viewpad @ ego2cam_rt)
            ego2img_rts.append(ego2cam_rt)

        # if sample['sample_idx'] == 0:
        #     is_first_frame = True
        # else:
        #     is_first_frame = self.flag[sample['sample_idx']] > self.flag[sample['sample_idx'] - 1]
        vehicle_histories_ego = self._build_vehicle_histories_ego(sample)
        ego_history_ego = self._build_ego_history_ego(sample)
        input_dict = {
            'location': location,
            'token': sample['token'],
            'img_filenames': [c['img_fpath'] for c in sample['cams'].values()],
            # intrinsics are 3x3 Ks
            'cam_intrinsics': [c['intrinsics'] for c in sample['cams'].values()],
            # extrinsics are 4x4 tranform matrix, **ego2cam**
            'cam_extrinsics': [c['extrinsics'] for c in sample['cams'].values()],
            'ego2img': ego2img_rts,
            'map_geoms': map_label2geom, # {0: List[ped_crossing(LineString)], 1: ...}
            'ego2global_translation': sample['e2g_translation'], 
            'ego2global_rotation': Quaternion(sample['e2g_rotation']).rotation_matrix.tolist(),
            'agent_histories': sample.get('agent_histories', []),
            'ego_history': sample.get('ego_history', dict(points_global=[], timestamps=[], sample_tokens=[])),
            'vehicle_histories_ego': vehicle_histories_ego,
            'ego_history_ego': ego_history_ego,
            # 'is_first_frame': is_first_frame, # deprecated
            'sample_idx': sample['sample_idx'],
            'scene_name': sample['scene_name']
            # 'group_idx': self.flag[sample['sample_idx']]
        }

        return input_dict
