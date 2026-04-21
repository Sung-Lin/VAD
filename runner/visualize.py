"""
runner/visualize.py — Render BEV predictions from a results .pkl to images/video.

Usage:
    python runner/visualize.py \
        --results work_dirs/vad_base/results_nusc.pkl \
        --save-dir work_dirs/vad_base/vis

    # Also stitch into an mp4:
    python runner/visualize.py \
        --results work_dirs/vad_base/results_nusc.pkl \
        --save-dir work_dirs/vad_base/vis \
        --video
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

from runner.utils import bev_render


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--results', required=True, help='Path to results .pkl')
    p.add_argument('--save-dir', required=True, help='Directory to save BEV PNGs')
    p.add_argument('--video', action='store_true', help='Also write an mp4 video')
    p.add_argument('--fps', type=int, default=10, help='Video FPS (default 10)')
    p.add_argument('--max-samples', type=int, default=None,
                   help='Limit number of samples rendered (default: all)')
    return p.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.save_dir, exist_ok=True)

    with open(args.results, 'rb') as f:
        results = pickle.load(f)

    if isinstance(results, dict):
        # Handle the format_results pkl from tools/test.py
        # Try to render from map_results / plan_results via the original
        # visualization.py path instead.
        _render_from_formatted_pkl(results, args)
        return

    # results is a list of raw simple_test outputs
    if args.max_samples is not None:
        results = results[:args.max_samples]

    print(f'Rendering {len(results)} samples to {args.save_dir}')

    video_writer = None
    if args.video:
        video_path = os.path.join(args.save_dir, 'vis.mp4')
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        video_writer = None  # lazily init after first frame

    for i, res in enumerate(tqdm(results, desc='Rendering')):
        try:
            img = bev_render(res)
        except Exception as e:
            print(f'Warning: bev_render failed for sample {i}: {e}')
            continue

        out_path = os.path.join(args.save_dir, f'bev_{i:06d}.png')
        cv2.imwrite(out_path, cv2.cvtColor(img, cv2.COLOR_RGB2BGR))

        if args.video:
            h, w = img.shape[:2]
            if video_writer is None:
                fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                video_path = os.path.join(args.save_dir, 'vis.mp4')
                video_writer = cv2.VideoWriter(video_path, fourcc, args.fps, (w, h))
            video_writer.write(cv2.cvtColor(img, cv2.COLOR_RGB2BGR))

    if video_writer is not None:
        video_writer.release()
        print(f'Video saved to {os.path.join(args.save_dir, "vis.mp4")}')

    print(f'Done. {len(results)} BEV images saved to {args.save_dir}')


def _render_from_formatted_pkl(results, args):
    """Render from the formatted pkl produced by tools/test.py.

    Falls back to the original tools/analysis_tools/visualization.py logic
    which handles the dict-with-results/map_results/plan_results structure.
    """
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
