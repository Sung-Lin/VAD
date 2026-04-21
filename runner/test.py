"""
runner/test.py — Single-GPU evaluation entry point for VAD.

Usage:
    CUDA_VISIBLE_DEVICES=0 python runner/test.py \
        --config runner/configs/vad_base.yaml \
        --ckpt   work_dirs/vad_base/epoch_12.pth

Multi-GPU eval is intentionally unsupported (inaccurate per CLAUDE.md).
"""

import argparse
import os
import pickle
import sys
sys.path.append('')

import PIL.Image
if not hasattr(PIL.Image, 'ANTIALIAS'):
    PIL.Image.ANTIALIAS = PIL.Image.LANCZOS

import torch
from torch.utils.tensorboard import SummaryWriter
from mmcv.parallel import scatter_kwargs

from easydict import EasyDict
import yaml

from runner.model import build_vad_model
from runner.dataset import build_dataloaders
from runner.utils import log_val, bev_render

import cv2
cv2.setNumThreads(1)
import warnings
warnings.filterwarnings('ignore')


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--config', required=True)
    p.add_argument('--ckpt', required=True)
    p.add_argument('--out', default=None, help='Optional path to save results .pkl')
    return p.parse_args()


def main():
    args = parse_args()

    # Enforce single-GPU only
    world_size = int(os.environ.get('WORLD_SIZE', 1))
    if world_size > 1:
        raise RuntimeError(
            'runner/test.py must run on a single GPU. '
            'Distributed eval produces inaccurate results. '
            'Use: CUDA_VISIBLE_DEVICES=<id> python runner/test.py ...'
        )

    with open(args.config) as f:
        cfg = EasyDict(yaml.safe_load(f))

    os.makedirs(cfg.log.work_dir, exist_ok=True)

    # ---- model ------------------------------------------------------------ #
    model = build_vad_model(cfg)
    model = model.cuda()

    ckpt = torch.load(args.ckpt, map_location='cpu')
    state = ckpt.get('model_state', ckpt.get('state_dict', ckpt))
    model.load_state_dict(state, strict=True)
    print(f'Loaded checkpoint: {args.ckpt}')

    model.eval()

    # Reset temporal state before eval
    if hasattr(model, 'prev_frame_info'):
        model.prev_frame_info = {
            'prev_bev': None,
            'scene_token': None,
            'prev_pos': 0,
            'prev_angle': 0,
        }

    # ---- data ------------------------------------------------------------- #
    _, val_loader = build_dataloaders(cfg, rank=0, world_size=1)
    val_dataset = val_loader.dataset

    # ---- eval loop -------------------------------------------------------- #
    all_results = []
    n_samples = len(val_dataset)
    print(f'Running eval on {n_samples} samples...', flush=True)

    with torch.no_grad():
        for i, data in enumerate(val_loader):
            _, data = scatter_kwargs((), data, target_gpus=[torch.cuda.current_device()])
            data = data[0]
            result = model(return_loss=False, rescale=True, **data)
            if isinstance(result, list):
                all_results.extend(result)
            else:
                all_results.append(result)

            if (i + 1) % 200 == 0:
                print(f'  {i+1}/{n_samples}', flush=True)

    print(f'Collected {len(all_results)} results.')

    # ---- nuScenes eval ---------------------------------------------------- #
    print('\nRunning nuScenes evaluation...')
    eval_kwargs = dict(metric='bbox')
    metrics = val_dataset.evaluate(all_results, **eval_kwargs)

    # ---- planning metrics ------------------------------------------------- #
    plan_metrics = _aggregate_plan_metrics(all_results)
    print('\n--- Planning metrics ---')
    for k, v in sorted(plan_metrics.items()):
        print(f'  {k}: {v:.4f}')

    # ---- TensorBoard ------------------------------------------------------ #
    writer = SummaryWriter(log_dir=cfg.log.work_dir)
    bev_imgs = []
    for res in all_results[:8]:
        try:
            bev_imgs.append(bev_render(res))
        except Exception:
            pass

    log_val(writer, plan_metrics, bev_imgs, epoch=0)

    if metrics:
        for k, v in metrics.items():
            writer.add_scalar(f'test/{k}', float(v), 0)

    writer.close()

    # Attach sample_token after evaluate() — format_results iterates result keys
    # and would treat 'sample_token' as a bbox format name if added earlier.
    for i, res in enumerate(all_results):
        if i < len(val_dataset.data_infos):
            res['sample_token'] = val_dataset.data_infos[i]['token']

    # ---- optional pkl dump ----------------------------------------------- #
    out_path = args.out or os.path.join(cfg.log.work_dir, 'results_nusc.pkl')
    with open(out_path, 'wb') as f:
        pickle.dump(all_results, f)
    print(f'Results saved to {out_path}')


def _aggregate_plan_metrics(results):
    keys = ['plan_L2_1s', 'plan_L2_2s', 'plan_L2_3s',
            'plan_obj_col_1s', 'plan_obj_col_2s', 'plan_obj_col_3s']
    sums = {k: 0.0 for k in keys}
    counts = {k: 0 for k in keys}
    for res in results:
        mets = res.get('metric_results', {})
        if not mets.get('fut_valid_flag', False):
            continue
        for k in keys:
            if k in mets:
                sums[k] += float(mets[k])
                counts[k] += 1
    return {k: sums[k] / max(counts[k], 1) for k in keys}



if __name__ == '__main__':
    main()
