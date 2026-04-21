import argparse
import os

import cv2
import mmcv
from mmcv import Config
from mmdet3d.datasets import build_dataset

from visualize import import_plugin


def parse_args():
    parser = argparse.ArgumentParser(
        description='Visualize agent trajectories for all samples grouped by scene')
    parser.add_argument(
        '--config',
        default='plugin/configs/nusc_newsplit_480_60x30_24e.py',
        help='config file path')
    parser.add_argument(
        '--out-dir',
        default='demo/agent_trajectory_vis',
        help='directory to save visualization results')
    parser.add_argument(
        '--fps',
        type=int,
        default=2,
        help='fps for per-scene mp4 export')
    return parser.parse_args()


def write_scene_video(frame_paths, out_path, fps):
    valid_paths = [p for p in frame_paths if os.path.exists(p)]
    if not valid_paths:
        return

    first_frame = cv2.imread(valid_paths[0])
    if first_frame is None:
        return

    height, width = first_frame.shape[:2]
    writer = cv2.VideoWriter(
        out_path,
        cv2.VideoWriter_fourcc(*'mp4v'),
        fps,
        (width, height))

    for frame_path in valid_paths:
        frame = cv2.imread(frame_path)
        if frame is None:
            continue
        if frame.shape[:2] != (height, width):
            frame = cv2.resize(frame, (width, height))
        writer.write(frame)

    writer.release()


def main():
    args = parse_args()
    cfg = Config.fromfile(args.config)
    import_plugin(cfg)
    dataset = build_dataset(cfg.eval_config)

    scene_name2idx = {}
    for idx, sample in enumerate(dataset.samples):
        scene_name2idx.setdefault(sample['scene_name'], []).append(idx)

    for scene_name in sorted(scene_name2idx.keys()):
        scene_dir = os.path.join(args.out_dir, scene_name)
        os.makedirs(scene_dir, exist_ok=True)
        start_idx = scene_name2idx[scene_name][0]
        frame_paths = []

        for idx in mmcv.track_iter_progress(scene_name2idx[scene_name]):
            frame_name = f'{idx - start_idx + 1:03d}'
            out_path = os.path.join(scene_dir, f'{frame_name}.jpg')
            dataset.show_gt(idx, out_path)
            frame_paths.append(out_path)

        video_path = os.path.join(scene_dir, f'{scene_name}.mp4')
        write_scene_video(frame_paths, video_path, args.fps)


if __name__ == '__main__':
    main()
