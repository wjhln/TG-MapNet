import numpy as np

from mmdet.datasets.builder import PIPELINES


@PIPELINES.register_module(force=True)
class RasterizeTrajectoryPrior(object):
    """Rasterize ego-frame vehicle/ego trajectories into BEV occupancy priors.

    Output channel order:
    - channel 0: vehicle occupancy
    - channel 1: vehicle direction x
    - channel 2: vehicle direction y
    - channel 3: ego occupancy
    """

    def __init__(self, roi_size, bev_h, bev_w, interp_points=50, clip_value=1.0):
        self.roi_size = roi_size
        self.bev_h = bev_h
        self.bev_w = bev_w
        self.interp_points = interp_points
        self.clip_value = clip_value

    def _point_to_grid(self, point):
        x, y = point
        half_x = self.roi_size[0] / 2
        half_y = self.roi_size[1] / 2
        if not (-half_x <= x <= half_x and -half_y <= y <= half_y):
            return None

        col = (x + half_x) / self.roi_size[0] * (self.bev_w - 1)
        row = (half_y - y) / self.roi_size[1] * (self.bev_h - 1)
        col = int(np.clip(np.round(col), 0, self.bev_w - 1))
        row = int(np.clip(np.round(row), 0, self.bev_h - 1))
        return row, col

    def _draw_polyline(self, canvas, points_ego):
        points_ego = np.asarray(points_ego, dtype=np.float32)
        if len(points_ego) < 2:
            return

        for idx in range(len(points_ego) - 1):
            p0 = points_ego[idx]
            p1 = points_ego[idx + 1]
            ts = np.linspace(0.0, 1.0, self.interp_points, endpoint=True)
            interp = (1.0 - ts[:, None]) * p0[None, :] + ts[:, None] * p1[None, :]
            for point in interp:
                grid = self._point_to_grid(point)
                if grid is None:
                    continue
                row, col = grid
                canvas[row, col] = min(self.clip_value, canvas[row, col] + 1.0)

    def _draw_direction(self, dir_x, dir_y, counts, points_ego):
        points_ego = np.asarray(points_ego, dtype=np.float32)
        if len(points_ego) < 2:
            return

        for idx in range(len(points_ego) - 1):
            p0 = points_ego[idx]
            p1 = points_ego[idx + 1]
            vec = p1 - p0
            norm = np.linalg.norm(vec)
            if norm < 1e-6:
                continue
            unit_vec = vec / norm
            ts = np.linspace(0.0, 1.0, self.interp_points, endpoint=True)
            interp = (1.0 - ts[:, None]) * p0[None, :] + ts[:, None] * p1[None, :]
            for point in interp:
                grid = self._point_to_grid(point)
                if grid is None:
                    continue
                row, col = grid
                dir_x[row, col] += unit_vec[0]
                dir_y[row, col] += unit_vec[1]
                counts[row, col] += 1.0

    def __call__(self, results):
        vehicle_occ = np.zeros((self.bev_h, self.bev_w), dtype=np.float32)
        vehicle_dir_x = np.zeros((self.bev_h, self.bev_w), dtype=np.float32)
        vehicle_dir_y = np.zeros((self.bev_h, self.bev_w), dtype=np.float32)
        vehicle_dir_count = np.zeros((self.bev_h, self.bev_w), dtype=np.float32)
        ego_occ = np.zeros((self.bev_h, self.bev_w), dtype=np.float32)

        for history in results.get('vehicle_histories_ego', []):
            self._draw_polyline(vehicle_occ, history['points_ego'])
            self._draw_direction(
                vehicle_dir_x,
                vehicle_dir_y,
                vehicle_dir_count,
                history['points_ego'])

        ego_history = results.get('ego_history_ego', dict(points_ego=[]))
        self._draw_polyline(ego_occ, ego_history.get('points_ego', []))

        valid = vehicle_dir_count > 0
        vehicle_dir_x[valid] = vehicle_dir_x[valid] / vehicle_dir_count[valid]
        vehicle_dir_y[valid] = vehicle_dir_y[valid] / vehicle_dir_count[valid]

        results['trajectory_prior'] = np.stack(
            [vehicle_occ, vehicle_dir_x, vehicle_dir_y, ego_occ],
            axis=0)
        return results
