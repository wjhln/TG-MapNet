import argparse
import os

import cv2
import mmcv
import numpy as np
from mmcv import Config
from mmdet3d.datasets import build_dataset

from visualize import import_plugin


def parse_args():
    parser = argparse.ArgumentParser(description='Visualize rasterized trajectory priors')
    parser.add_argument(
        '--config',
        default='plugin/configs/nusc_newsplit_480_60x30_24e.py',
        help='config file path')
    parser.add_argument('--idx', type=int, default=0, help='sample index')
    parser.add_argument(
        '--out-dir',
        default='demo/trajectory_prior',
        help='directory to save visualization results')
    return parser.parse_args()


def to_heatmap(channel):
    channel = np.asarray(channel, dtype=np.float32)
    min_val = channel.min()
    max_val = channel.max()
    if max_val > min_val:
        channel = (channel - min_val) / (max_val - min_val)
    channel = np.uint8(channel * 255)
    return cv2.applyColorMap(channel, cv2.COLORMAP_JET)


def main():
    args = parse_args()
    cfg = Config.fromfile(args.config)
    import_plugin(cfg)

    dataset_cfg = cfg.eval_config.copy()
    dataset_cfg['pipeline'] = [
        dict(
            type='RasterizeTrajectoryPrior',
            roi_size=cfg.roi_size,
            bev_h=cfg.bev_h,
            bev_w=cfg.bev_w,
        ),
        dict(type='FormatBundleMap', process_img=False),
    ]

    dataset = build_dataset(dataset_cfg)
    data = dataset[args.idx]
    trajectory_prior = data['trajectory_prior'].data.numpy()

    os.makedirs(args.out_dir, exist_ok=True)
    vehicle_img = to_heatmap(trajectory_prior[0])
    vehicle_dir_x_img = to_heatmap(trajectory_prior[1])
    vehicle_dir_y_img = to_heatmap(trajectory_prior[2])
    ego_img = to_heatmap(trajectory_prior[3])

    vehicle_path = os.path.join(args.out_dir, f'{args.idx:03d}_vehicle_occ.jpg')
    vehicle_dir_x_path = os.path.join(args.out_dir, f'{args.idx:03d}_vehicle_dir_x.jpg')
    vehicle_dir_y_path = os.path.join(args.out_dir, f'{args.idx:03d}_vehicle_dir_y.jpg')
    ego_path = os.path.join(args.out_dir, f'{args.idx:03d}_ego_occ.jpg')
    mmcv.imwrite(vehicle_img, vehicle_path)
    mmcv.imwrite(vehicle_dir_x_img, vehicle_dir_x_path)
    mmcv.imwrite(vehicle_dir_y_img, vehicle_dir_y_path)
    mmcv.imwrite(ego_img, ego_path)
    print(f'saved to {vehicle_path}')
    print(f'saved to {vehicle_dir_x_path}')
    print(f'saved to {vehicle_dir_y_path}')
    print(f'saved to {ego_path}')


if __name__ == '__main__':
    main()
