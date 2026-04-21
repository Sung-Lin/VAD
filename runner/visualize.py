"""
runner/visualize.py — Render BEV (optionally + 6 cameras) from a results .pkl.

Usage:
    # BEV only (default)
    python runner/visualize.py \
        --results work_dirs/vad_base/results_nusc.pkl \
        --save-dir work_dirs/vad_base/vis

    # BEV + 6 surrounding cameras (requires sample_token in pkl, see runner/test.py)
    python runner/visualize.py \
        --results       work_dirs/vad_base/results_nusc.pkl \
        --save-dir      work_dirs/vad_base/vis_cam \
        --cameras \
        --nuscenes-root data/nuscenes

    # Also stitch into an mp4
    python runner/visualize.py --results ... --save-dir ... --cameras --video
"""

import argparse
import os
import pickle
import sys
sys.path.append('')

import PIL.Image
if not hasattr(PIL.Image, 'ANTIALIAS'):
    PIL.Image.ANTIALIAS = PIL.Image.LANCZOS

import cv2
import mmcv
import numpy as np
from tqdm import tqdm

from runner.utils import bev_render, cam_composite


# NuScenes camera order: front 3 on top, back 3 on bottom
_CAMS_FRONT = ['CAM_FRONT_LEFT', 'CAM_FRONT', 'CAM_FRONT_RIGHT']
_CAMS_BACK  = ['CAM_BACK_LEFT',  'CAM_BACK',  'CAM_BACK_RIGHT']
_ALL_CAMS   = _CAMS_FRONT + _CAMS_BACK


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--results', required=True, help='Path to results .pkl')
    p.add_argument('--save-dir', required=True, help='Directory to save images')
    p.add_argument('--video', action='store_true', help='Also write an mp4 video')
    p.add_argument('--fps', type=int, default=10, help='Video FPS (default 10)')
    p.add_argument('--max-samples', type=int, default=None,
                   help='Limit number of samples rendered (default: all)')
    p.add_argument('--cameras', action='store_true',
                   help='Composite BEV with 6 surrounding camera images')
    p.add_argument('--nuscenes-root', default='data/nuscenes',
                   help='nuScenes dataroot (only used with --cameras)')
    return p.parse_args()


def _load_nusc(dataroot):
    from nuscenes.nuscenes import NuScenes
    print(f'Loading NuScenes from {dataroot} ...', flush=True)
    return NuScenes(version='v1.0-trainval', dataroot=dataroot, verbose=False)


def _load_cam_imgs(nusc, sample_token):
    """Return dict {cam_name: H×W×3 uint8 numpy array} for all 6 cameras."""
    sample = nusc.get('sample', sample_token)
    imgs = {}
    for cam in _ALL_CAMS:
        sd_token = sample['data'][cam]
        sd_record = nusc.get('sample_data', sd_token)
        img_path = os.path.join(nusc.dataroot, sd_record['filename'])
        img = cv2.imread(img_path)
        if img is not None:
            imgs[cam] = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        else:
            imgs[cam] = None
    return imgs


def main():
    args = parse_args()
    os.makedirs(args.save_dir, exist_ok=True)

    with open(args.results, 'rb') as f:
        results = pickle.load(f)

    if isinstance(results, dict):
        _render_from_formatted_pkl(results, args)
        return

    if args.max_samples is not None:
        results = results[:args.max_samples]

    nusc = None
    if args.cameras:
        has_tokens = any('sample_token' in r for r in results[:5])
        if not has_tokens:
            print('Warning: results .pkl has no sample_token field. '
                  'Re-run runner/test.py to regenerate the pkl with tokens. '
                  'Falling back to BEV-only mode.')
            args.cameras = False
        else:
            nusc = _load_nusc(args.nuscenes_root)

    mode = 'BEV+cameras' if args.cameras else 'BEV-only'
    print(f'Rendering {len(results)} samples [{mode}] to {args.save_dir}')

    video_writer = None

    for i, res in enumerate(tqdm(results, desc='Rendering')):
        try:
            bev_img = bev_render(res)
        except Exception as e:
            print(f'Warning: bev_render failed for sample {i}: {e}')
            continue

        if args.cameras and nusc is not None:
            sample_token = res.get('sample_token')
            if sample_token:
                try:
                    cam_imgs = _load_cam_imgs(nusc, sample_token)
                    frame = cam_composite(bev_img, cam_imgs)
                except Exception as e:
                    print(f'Warning: camera composite failed for sample {i}: {e}')
                    frame = bev_img
            else:
                frame = bev_img
        else:
            frame = bev_img

        out_path = os.path.join(args.save_dir, f'bev_{i:06d}.png')
        cv2.imwrite(out_path, cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))

        if args.video:
            h, w = frame.shape[:2]
            if video_writer is None:
                fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                video_path = os.path.join(args.save_dir, 'vis.mp4')
                video_writer = cv2.VideoWriter(video_path, fourcc, args.fps, (w, h))
            video_writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))

    if video_writer is not None:
        video_writer.release()
        print(f'Video saved to {os.path.join(args.save_dir, "vis.mp4")}')

    print(f'Done. {len(results)} images saved to {args.save_dir}')


def _render_from_formatted_pkl(results, args):
    """Render from the formatted pkl produced by tools/test.py (dict format)."""
    sys.path.insert(0, '')
    try:
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            'visualization', 'tools/analysis_tools/visualization.py')
        vis_mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(vis_mod)
    except Exception as e:
        print(f'Could not import visualization.py: {e}')
        print('The --results file appears to be a formatted pkl (dict). '
              'Pass a raw results list pkl or use tools/analysis_tools/visualization.py directly.')
        return

    from nuscenes.nuscenes import NuScenes
    vis_mod.nusc = NuScenes(version='v1.0-trainval', dataroot='./data/nuscenes', verbose=True)

    sample_tokens = list(results.get('results', {}).keys())
    if args.max_samples is not None:
        sample_tokens = sample_tokens[:args.max_samples]

    os.makedirs(args.save_dir, exist_ok=True)
    video_writer = None

    for i, token in enumerate(tqdm(sample_tokens, desc='Rendering')):
        try:
            vis_mod.render_sample_data(token, pred_data=results, out_path=args.save_dir)
        except Exception as e:
            print(f'Warning: render failed for token {token}: {e}')
            continue

        bev_path = os.path.join(args.save_dir, 'bev_pred.png')
        if not os.path.exists(bev_path):
            continue

        img = cv2.imread(bev_path)
        os.remove(bev_path)

        out_path = os.path.join(args.save_dir, f'bev_{i:06d}.png')
        cv2.imwrite(out_path, img)

        if args.video:
            h, w = img.shape[:2]
            if video_writer is None:
                fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                video_path = os.path.join(args.save_dir, 'vis.mp4')
                video_writer = cv2.VideoWriter(video_path, fourcc, args.fps, (w, h))
            video_writer.write(img)

    if video_writer is not None:
        video_writer.release()
        print(f'Video saved to {os.path.join(args.save_dir, "vis.mp4")}')


if __name__ == '__main__':
    main()
