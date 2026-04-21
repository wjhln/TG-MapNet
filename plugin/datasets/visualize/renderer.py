import os.path as osp
import os
import numpy as np
import copy
import cv2
import matplotlib.pyplot as plt
from PIL import Image

def remove_nan_values(uv):
    is_u_valid = np.logical_not(np.isnan(uv[:, 0]))
    is_v_valid = np.logical_not(np.isnan(uv[:, 1]))
    is_uv_valid = np.logical_and(is_u_valid, is_v_valid)

    uv_valid = uv[is_uv_valid]
    return uv_valid

def points_ego2img(pts_ego, extrinsics, intrinsics):
    pts_ego_4d = np.concatenate([pts_ego, np.ones([len(pts_ego), 1])], axis=-1)
    pts_cam_4d = extrinsics @ pts_ego_4d.T
    
    uv = (intrinsics @ pts_cam_4d[:3, :]).T
    uv = remove_nan_values(uv)
    depth = uv[:, 2]
    uv = uv[:, :2] / uv[:, 2].reshape(-1, 1)

    return uv, depth


def draw_visible_polyline_cv2(line, valid_pts_bool, image, color, thickness_px):
    """Draw a polyline onto an image using given line segments.

    Args:
        line: Array of shape (K, 2) representing the coordinates of line.
        valid_pts_bool: Array of shape (K,) representing which polyline coordinates are valid for rendering.
            For example, if the coordinate is occluded, a user might specify that it is invalid.
            Line segments touching an invalid vertex will not be rendered.
        image: Array of shape (H, W, 3), representing a 3-channel BGR image
        color: Tuple of shape (3,) with a BGR format color
        thickness_px: thickness (in pixels) to use when rendering the polyline.
    """
    line = np.round(line).astype(int)  # type: ignore
    for i in range(len(line) - 1):

        if (not valid_pts_bool[i]) or (not valid_pts_bool[i + 1]):
            continue

        x1 = line[i][0]
        y1 = line[i][1]
        x2 = line[i + 1][0]
        y2 = line[i + 1][1]

        # Use anti-aliasing (AA) for curves
        image = cv2.line(image, pt1=(x1, y1), pt2=(x2, y2), color=color, thickness=thickness_px, lineType=cv2.LINE_AA)


COLOR_MAPS_BGR = {
    # bgr colors
    'divider': (0, 0, 255),
    'boundary': (0, 255, 0),
    'ped_crossing': (255, 0, 0),
    'centerline': (51, 183, 255),
    'drivable_area': (171, 255, 255)
}

COLOR_MAPS_PLT = {
    'divider': 'r',
    'boundary': 'g',
    'ped_crossing': 'b',
    'centerline': 'orange',
    'drivable_area': 'y',
}
AGENT_HISTORY_COLOR = 'k'
AGENT_CURRENT_POINT_COLOR = 'cyan'
AGENT_TYPE_COLOR_MAP = {
    'vehicle': 'k',
    'human': 'magenta',
    'movable_object': 'gray',
}
EGO_HISTORY_COLOR = 'gold'
EGO_CURRENT_POINT_COLOR = 'red'
CAM_NAMES_AV2 = ['ring_front_center', 'ring_front_right', 'ring_front_left',
    'ring_rear_right', 'ring_rear_left', 'ring_side_right', 'ring_side_left']

CAM_NAMES_NUSC = ['CAM_FRONT', 'CAM_FRONT_RIGHT', 'CAM_FRONT_LEFT',
    'CAM_BACK', 'CAM_BACK_LEFT', 'CAM_BACK_RIGHT',]

class Renderer(object):
    """Render map elements on image views.

    Args:
        cat2id (dict): category to class id
        roi_size (tuple): bev range
        dataset (str): 'av2' or 'nusc'
    """

    def __init__(self, cat2id, roi_size, dataset='av2'):
        self.roi_size = roi_size
        self.cat2id = cat2id
        self.id2cat = {v: k for k, v in cat2id.items()}
        if dataset == 'av2':
            self.cam_names = CAM_NAMES_AV2
        else:
            self.cam_names = CAM_NAMES_NUSC

    def _render_bev_vectors_image(self, vectors, agent_histories=None, ego_history=None, draw_scores=False):
        """Render BEV vectors and optional agent histories to an image array."""

        if agent_histories is None:
            agent_histories = []
        if ego_history is None:
            ego_history = dict(points_ego=[])
        car_img = Image.open('resources/car.png')
        fig = plt.figure(figsize=(self.roi_size[0], self.roi_size[1]))
        plt.xlim(-self.roi_size[0] / 2, self.roi_size[0] / 2)
        plt.ylim(-self.roi_size[1] / 2, self.roi_size[1] / 2)
        plt.axis('off')
        plt.imshow(car_img, extent=[-2.5, 2.5, -2.0, 2.0])

        for label, vector_list in vectors.items():
            cat = self.id2cat[label]
            color = COLOR_MAPS_PLT[cat]
            for vector in vector_list:
                if draw_scores:
                    vector, score, prop = vector
                if isinstance(vector, list):
                    vector = np.array(vector)
                    from shapely.geometry import LineString
                    vector = np.array(LineString(vector).simplify(0.2).coords)
                pts = vector[:, :2]
                x = np.array([pt[0] for pt in pts])
                y = np.array([pt[1] for pt in pts])
                # plt.quiver(x[:-1], y[:-1], x[1:] - x[:-1], y[1:] - y[:-1], angles='xy', color=color,
                #     scale_units='xy', scale=1)
                # for i in range(len(x)):
                plt.plot(x, y, 'o-', color=color, linewidth=20, markersize=50)
                if draw_scores:
                    if prop:
                        p = 'p'
                    else:
                        p = ''
                    score = round(score, 2)
                    mid_idx = len(x) // 2
                    plt.text(x[mid_idx], y[mid_idx], str(score)+p, fontsize=100, color=color)

        for history in agent_histories:
            pts = np.asarray(history['points_ego'], dtype=np.float32)
            if len(pts) < 2:
                continue
            category_name = history['category_name']
            category_prefix = category_name.split('.')[0]
            color = AGENT_TYPE_COLOR_MAP.get(category_prefix, AGENT_HISTORY_COLOR)

            plt.plot(
                pts[:, 0],
                pts[:, 1],
                'o-',
                color=color,
                linewidth=14,
                markersize=34,
                linestyle='--',
                alpha=0.7)
            plt.scatter(
                pts[0, 0],
                pts[0, 1],
                c=AGENT_CURRENT_POINT_COLOR,
                s=220,
                zorder=5)
            plt.text(
                pts[0, 0] + 0.6,
                pts[0, 1] + 0.4,
                category_name,
                fontsize=28,
                color=color,
                bbox=dict(facecolor='white', alpha=0.65, edgecolor='none', pad=2),
                zorder=6)

        ego_pts = np.asarray(ego_history.get('points_ego', []), dtype=np.float32)
        if len(ego_pts) >= 2:
            plt.plot(
                ego_pts[:, 0],
                ego_pts[:, 1],
                'o-',
                color=EGO_HISTORY_COLOR,
                linewidth=16,
                markersize=40,
                linestyle='--',
                alpha=0.85,
                zorder=4)
            plt.scatter(
                ego_pts[0, 0],
                ego_pts[0, 1],
                c=EGO_CURRENT_POINT_COLOR,
                s=260,
                zorder=7)
            plt.text(
                ego_pts[0, 0] + 0.6,
                ego_pts[0, 1] - 0.8,
                'ego',
                fontsize=30,
                color=EGO_HISTORY_COLOR,
                bbox=dict(facecolor='white', alpha=0.75, edgecolor='none', pad=2),
                zorder=8)

        fig.canvas.draw()
        w, h = fig.canvas.get_width_height()
        bev_rgb = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8).reshape(h, w, 3)
        plt.close(fig)
        return cv2.cvtColor(bev_rgb, cv2.COLOR_RGB2BGR)

    def _crop_white_border(self, img_bgr, white_threshold=250):
        """Crop near-white outer border from an image."""

        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        mask = gray < white_threshold
        if not np.any(mask):
            return img_bgr

        ys, xs = np.where(mask)
        y0, y1 = ys.min(), ys.max() + 1
        x0, x1 = xs.min(), xs.max() + 1
        return img_bgr[y0:y1, x0:x1]

    def _render_camera_mosaic(self, imgs):
        """Render 6 camera views into a 2x3 labeled mosaic."""

        assert len(imgs) == len(self.cam_names)
        tile_h, tile_w = 270, 480
        tiles = []
        for img, cam_name in zip(imgs, self.cam_names):
            tile = cv2.resize(copy.deepcopy(img), (tile_w, tile_h))
            cv2.putText(
                tile,
                cam_name,
                (16, 36),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                (255, 255, 255),
                3,
                cv2.LINE_AA)
            cv2.putText(
                tile,
                cam_name,
                (16, 36),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                (0, 0, 0),
                1,
                cv2.LINE_AA)
            tiles.append(tile)

        top_row = np.concatenate(tiles[:3], axis=1)
        bottom_row = np.concatenate(tiles[3:], axis=1)
        return np.concatenate([top_row, bottom_row], axis=0)

    def render_gt_composite(self, vectors, agent_histories, ego_history, imgs, out_dir):
        """Render a single composite image: surround views on top, BEV on bottom."""

        os.makedirs(osp.dirname(out_dir), exist_ok=True)
        surround_img = self._render_camera_mosaic(imgs)
        bev_img = self._render_bev_vectors_image(
            vectors,
            agent_histories=agent_histories,
            ego_history=ego_history)
        bev_img = self._crop_white_border(bev_img)
        bev_h = int(bev_img.shape[0] * surround_img.shape[1] / bev_img.shape[1])
        bev_img = cv2.resize(bev_img, (surround_img.shape[1], bev_h))
        composite = np.concatenate([surround_img, bev_img], axis=0)
        cv2.imwrite(out_dir, composite)

    def render_bev_from_mask(self, semantic_mask, out_dir):
        '''Render bev segmentation from semantic_mask.
        
        Args:
            semantic_mask (array): semantic mask.
            out_dir (str): output directory
        '''

        c, h, w = semantic_mask.shape
        bev_img = np.ones((3, h, w), dtype=np.uint8) * 255
        if 'drivable_area' in self.cat2id:
            drivable_area_mask = semantic_mask[self.cat2id['drivable_area']]
            bev_img[:, drivable_area_mask == 1] = \
                    np.array(COLOR_MAPS_BGR['drivable_area']).reshape(3, 1)

        for label in range(c):
            cat = self.id2cat[label]
            if cat == 'drivable_area':
                continue
            mask = semantic_mask[label]
            valid = mask == 1
            bev_img[:, valid] = np.array(COLOR_MAPS_BGR[cat]).reshape(3, 1)
        
        bev_img_flipud = np.array([np.flipud(i) for i in bev_img], dtype=np.uint8)
        out_path = osp.join(out_dir, 'semantic_map.jpg')
        cv2.imwrite(out_path, bev_img_flipud.transpose((1, 2, 0)))
        
