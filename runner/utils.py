import io
import sys
sys.path.append('')

import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection


class AverageMeter:
    """Running mean for scalar losses."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0.0
        self.sum = 0.0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n

    @property
    def avg(self):
        return self.sum / max(self.count, 1)


# --------------------------------------------------------------------------- #
# BEV rendering
# --------------------------------------------------------------------------- #

_MAP_COLORS = ['cornflowerblue', 'royalblue', 'slategrey']
_CLASS_NAMES = [
    'car', 'truck', 'construction_vehicle', 'bus', 'trailer', 'barrier',
    'motorcycle', 'bicycle', 'pedestrian', 'traffic_cone',
]
_IGNORE_CLASSES = {'barrier', 'bicycle', 'traffic_cone'}


def _fig_to_array(fig):
    """Convert a matplotlib figure to an HxWx3 uint8 numpy array."""
    buf = io.BytesIO()
    fig.savefig(buf, format='png', bbox_inches='tight', dpi=100)
    buf.seek(0)
    import PIL.Image
    img = np.array(PIL.Image.open(buf).convert('RGB'))
    buf.close()
    plt.close(fig)
    return img


def bev_render(result, conf_th=0.4, map_conf_th=0.6):
    """Render BEV predictions from a single forward_test result dict.

    Args:
        result:      One item from the list returned by model.forward_test.
                     Expected keys under 'pts_bbox': boxes_3d, scores_3d,
                     labels_3d, trajs_3d, map_scores_3d, map_labels_3d,
                     map_pts_3d, ego_fut_preds, ego_fut_cmd.
        conf_th:     Agent box confidence threshold.
        map_conf_th: Map element confidence threshold.

    Returns:
        np.ndarray: HxWx3 RGB image of the BEV scene.
    """
    pts_bbox = result.get('pts_bbox', result)

    fig, ax = plt.subplots(1, 1, figsize=(4, 4))
    ax.set_xlim(-30, 30)
    ax.set_ylim(-30, 30)
    ax.set_aspect('equal')
    ax.axis('off')

    # --- map predictions -------------------------------------------------- #
    map_scores = _to_numpy(pts_bbox.get('map_scores_3d'))
    map_labels = _to_numpy(pts_bbox.get('map_labels_3d'))
    map_pts = _to_numpy(pts_bbox.get('map_pts_3d'))  # [N, num_pts, 2]

    if map_scores is not None and len(map_scores) > 0:
        for i in range(len(map_scores)):
            if map_scores[i] < map_conf_th:
                continue
            label = int(map_labels[i])
            color = _MAP_COLORS[label] if label < len(_MAP_COLORS) else 'grey'
            pts = map_pts[i]  # [num_pts, 2] or [num_pts*2]
            if pts.ndim == 1:
                pts = pts.reshape(-1, 2)
            ax.plot(pts[:, 0], pts[:, 1], color=color, linewidth=1, alpha=0.8, zorder=-1)
            ax.scatter(pts[:, 0], pts[:, 1], color=color, s=1, alpha=0.8, zorder=-1)

    # --- agent boxes and trajectories ------------------------------------- #
    boxes = pts_bbox.get('boxes_3d')
    scores = _to_numpy(pts_bbox.get('scores_3d'))
    labels = _to_numpy(pts_bbox.get('labels_3d'))
    trajs = _to_numpy(pts_bbox.get('trajs_3d'))  # [N, fut_mode, fut_ts, 2]

    if boxes is not None and scores is not None and len(scores) > 0:
        centers = _to_numpy(boxes.gravity_center)  # [N, 3]
        # BEV corners: [N, 8, 3] → take bottom 4 corners
        try:
            bev_corners = _to_numpy(boxes.corners)[:, [0, 3, 7, 4], :2]
        except Exception:
            bev_corners = None

        for i in range(len(scores)):
            if scores[i] < conf_th:
                continue
            name = _CLASS_NAMES[labels[i]] if labels[i] < len(_CLASS_NAMES) else 'unknown'
            if name in _IGNORE_CLASSES:
                continue
            cx, cy = float(centers[i, 0]), float(centers[i, 1])
            if abs(cx) > 15 or abs(cy) > 30:
                continue

            # box outline
            if bev_corners is not None:
                c4 = bev_corners[i]  # [4, 2]
                c4_closed = np.vstack([c4, c4[0]])
                ax.plot(c4_closed[:, 0], c4_closed[:, 1], color='tomato', linewidth=1)

            # trajectories (draw all modes)
            if trajs is not None:
                traj_i = trajs[i]  # [fut_mode, fut_ts, 2] or [fut_mode, fut_ts*2] or [fut_mode*fut_ts*2]
                if traj_i.ndim == 1:
                    traj_i = traj_i.reshape(-1, 6, 2)  # [fut_mode, fut_ts, 2]
                elif traj_i.ndim == 2:
                    if traj_i.shape[-1] == 2:
                        traj_i = traj_i[np.newaxis]      # [1, fut_ts, 2]
                    else:
                        traj_i = traj_i.reshape(traj_i.shape[0], -1, 2)  # [fut_mode, fut_ts, 2]
                for mode_traj in traj_i:
                    # mode_traj: [fut_ts, 2] per-step offsets
                    pts_abs = np.vstack([[cx, cy], mode_traj.cumsum(0) + np.array([cx, cy])])
                    segs = np.stack([pts_abs[:-1], pts_abs[1:]], axis=1)
                    lc = LineCollection(segs, cmap='autumn', linewidths=1, alpha=0.6)
                    lc.set_array(np.linspace(0, 1, len(segs)))
                    ax.add_collection(lc)

    # --- ego car ---------------------------------------------------------- #
    ego_w, ego_l = 1.8, 4.0
    for xs, ys in [
        ([-ego_w/2, -ego_w/2], [-ego_l/2,  ego_l/2]),
        ([-ego_w/2,  ego_w/2], [ ego_l/2,  ego_l/2]),
        ([ ego_w/2,  ego_w/2], [ ego_l/2, -ego_l/2]),
        ([ ego_w/2, -ego_w/2], [-ego_l/2, -ego_l/2]),
        ([0, 0],               [0,         ego_l/2]),
    ]:
        ax.plot(xs, ys, color='mediumseagreen', linewidth=1)

    # --- ego plan --------------------------------------------------------- #
    ego_fut_preds = _to_numpy(pts_bbox.get('ego_fut_preds'))  # [num_modes, fut_ts, 2]
    ego_fut_cmd = _to_numpy(pts_bbox.get('ego_fut_cmd'))

    if ego_fut_preds is not None and ego_fut_cmd is not None:
        # Robustly find the command index from whatever shape ego_fut_cmd has
        cmd_flat = ego_fut_cmd.reshape(-1)
        if len(cmd_flat) >= 3:
            cmd_idx = int(np.argmax(cmd_flat[-3:]))
        else:
            cmd_idx = 0

        if cmd_idx < len(ego_fut_preds):
            plan = ego_fut_preds[cmd_idx]  # [fut_ts, 2] per-step offsets
            plan_abs = np.vstack([[0.0, 0.0], plan.cumsum(0)])
            plan_segs = np.stack([plan_abs[:-1], plan_abs[1:]], axis=1)
            if len(plan_segs) > 0:
                y = np.sin(np.linspace(np.pi / 2, 3 * np.pi / 2, len(plan_segs) + 1))
                try:
                    from projects.mmdet3d_plugin.core.bbox.structures.nuscenes_box import color_map
                    colors = color_map(y[:-1], 'winter')
                except Exception:
                    colors = plt.cm.winter(np.linspace(0, 1, len(plan_segs)))
                lc = LineCollection(plan_segs, colors=colors, linewidths=2, linestyles='solid')
                ax.add_collection(lc)

    fig.tight_layout(pad=0)
    img = _fig_to_array(fig)
    return img


def _to_numpy(x):
    """Convert tensor/array/None to numpy array, or return None."""
    if x is None:
        return None
    if hasattr(x, 'numpy'):
        return x.numpy()
    if hasattr(x, 'tensor'):
        return x.tensor.numpy()
    return np.array(x)


# --------------------------------------------------------------------------- #
# BEV + camera composite
# --------------------------------------------------------------------------- #

_CAMS_FRONT = ['CAM_FRONT_LEFT', 'CAM_FRONT', 'CAM_FRONT_RIGHT']
_CAMS_BACK  = ['CAM_BACK_LEFT',  'CAM_BACK',  'CAM_BACK_RIGHT']


def cam_composite(bev_img, cam_imgs, cam_w=640, cam_h=360):
    """Compose BEV predictions with 6 surrounding camera images.

    Layout (top→bottom):
        [ CAM_FRONT_LEFT | CAM_FRONT | CAM_FRONT_RIGHT ]
        [          BEV (centered)                      ]
        [ CAM_BACK_LEFT  | CAM_BACK  | CAM_BACK_RIGHT  ]

    Args:
        bev_img:   H×W×3 uint8 numpy array from bev_render().
        cam_imgs:  dict {cam_name: H×W×3 uint8 numpy array} with all 6 cameras.
        cam_w:     Width to resize each camera image to.
        cam_h:     Height to resize each camera image to.

    Returns:
        np.ndarray: composite H×W×3 uint8 image.
    """
    canvas_w = cam_w * 3
    bev_size = cam_h * 2  # square BEV panel height = two cam rows

    def _resize(img):
        return cv2.resize(img, (cam_w, cam_h), interpolation=cv2.INTER_AREA)

    def _row(cams):
        strips = []
        for c in cams:
            if c in cam_imgs and cam_imgs[c] is not None:
                strips.append(_resize(cam_imgs[c]))
            else:
                strips.append(np.zeros((cam_h, cam_w, 3), dtype=np.uint8))
        return np.concatenate(strips, axis=1)  # (cam_h, canvas_w, 3)

    front_row = _row(_CAMS_FRONT)
    back_row  = _row(_CAMS_BACK)

    bev_resized = cv2.resize(bev_img, (bev_size, bev_size), interpolation=cv2.INTER_AREA)
    bev_row = np.zeros((bev_size, canvas_w, 3), dtype=np.uint8)
    pad = (canvas_w - bev_size) // 2
    bev_row[:, pad:pad + bev_size] = bev_resized

    return np.concatenate([front_row, bev_row, back_row], axis=0)


# --------------------------------------------------------------------------- #
# TensorBoard helpers
# --------------------------------------------------------------------------- #

def log_step(writer, losses, lr, step):
    """Write per-step training scalars to TensorBoard.

    Args:
        writer: SummaryWriter instance.
        losses: dict of {name: scalar} loss values.
        lr:     Current learning rate.
        step:   Global training step.
    """
    for k, v in losses.items():
        writer.add_scalar(f'train/{k}', float(v), step)
    writer.add_scalar('train/lr', lr, step)


def log_val(writer, metrics, bev_images, epoch):
    """Write end-of-epoch validation scalars and BEV image grid to TensorBoard.

    Args:
        writer:     SummaryWriter instance.
        metrics:    dict of {name: scalar} planning metrics.
        bev_images: list of np.ndarray (HxWx3 uint8) BEV images, or empty.
        epoch:      Current epoch number.
    """
    for k, v in metrics.items():
        # Map internal key names to cleaner TensorBoard tag names
        tag = _metric_to_tag(k)
        writer.add_scalar(tag, float(v), epoch)

    if bev_images:
        # Stack into a grid: [N, C, H, W] float in [0,1]
        imgs = np.stack(bev_images, axis=0)  # [N, H, W, 3]
        imgs_t = imgs.transpose(0, 3, 1, 2).astype(np.float32) / 255.0
        import torch
        writer.add_images('val/bev_vis', torch.from_numpy(imgs_t), epoch)


def _metric_to_tag(key):
    """Map plan_L2_Xs / plan_obj_col_Xs keys to val/L2_Xs / val/Col_Xs."""
    if key.startswith('plan_L2_'):
        suffix = key[len('plan_L2_'):]
        return f'val/L2_{suffix}'
    if key.startswith('plan_obj_col_'):
        suffix = key[len('plan_obj_col_'):]
        return f'val/Col_{suffix}'
    return f'val/{key}'
