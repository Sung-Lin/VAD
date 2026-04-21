"""
runner/train.py — Native PyTorch DDP training entry point for VAD.

Usage (single GPU):
    CUDA_VISIBLE_DEVICES=0 python runner/train.py --config runner/configs/vad_base.yaml

Usage (multi GPU, e.g. 4):
    CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --nproc_per_node=4 runner/train.py \
        --config runner/configs/vad_base.yaml
"""

import argparse
import copy
import os
import signal
import sys
import time
sys.path.append('')

import PIL.Image
if not hasattr(PIL.Image, 'ANTIALIAS'):
    PIL.Image.ANTIALIAS = PIL.Image.LANCZOS

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.tensorboard import SummaryWriter
from mmcv.parallel import scatter_kwargs

from easydict import EasyDict
import yaml

from runner.model import build_vad_model
from runner.dataset import build_dataloaders
from runner.utils import AverageMeter, log_step, log_val, bev_render

import cv2
cv2.setNumThreads(1)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--config', required=True, help='Path to runner YAML config')
    return p.parse_args()


# --------------------------------------------------------------------------- #
# DDP helpers
# --------------------------------------------------------------------------- #

def setup_distributed():
    """Initialise process group when running under torchrun / dist.launch."""
    rank = int(os.environ.get('RANK', 0))
    local_rank = int(os.environ.get('LOCAL_RANK', 0))
    world_size = int(os.environ.get('WORLD_SIZE', 1))

    if world_size > 1:
        dist.init_process_group(backend='nccl')

    torch.cuda.set_device(local_rank)
    return rank, local_rank, world_size


def cleanup_distributed(world_size):
    if world_size > 1 and dist.is_initialized():
        dist.destroy_process_group()


def is_main(rank):
    return rank == 0


# --------------------------------------------------------------------------- #
# Checkpoint helpers
# --------------------------------------------------------------------------- #

def save_checkpoint(path, epoch, model, optimizer, cfg):
    """Atomic checkpoint save: write to .tmp then rename."""
    state = {
        'epoch': epoch,
        'model_state': model.module.state_dict() if hasattr(model, 'module') else model.state_dict(),
        'optimizer_state': optimizer.state_dict(),
        'cfg': cfg,
    }
    tmp = path + '.tmp'
    torch.save(state, tmp)
    os.replace(tmp, path)


def load_checkpoint(path, model, optimizer):
    """Restore model + optimizer state. Returns the saved epoch number."""
    ckpt = torch.load(path, map_location='cpu')
    target = model.module if hasattr(model, 'module') else model
    target.load_state_dict(ckpt['model_state'])
    optimizer.load_state_dict(ckpt['optimizer_state'])
    return ckpt['epoch']


# --------------------------------------------------------------------------- #
# Training logic
# --------------------------------------------------------------------------- #

def train_epoch(model, loader, optimizer, scaler, cfg, writer, epoch, rank, world_size):
    """Run one training epoch. Returns dict of average losses."""
    model.train()
    meters = {}
    step_offset = epoch * len(loader)
    log_interval = cfg.log.log_interval

    for step, data in enumerate(loader):
        # Scatter DataContainers to GPU (unwraps DC objects, moves tensors)
        _, data = scatter_kwargs((), data, target_gpus=[torch.cuda.current_device()])
        data = data[0]

        optimizer.zero_grad()
        losses = model(return_loss=True, **data)

        # Sum all scalar losses
        loss_sum = sum(v for v in losses.values() if isinstance(v, torch.Tensor) and v.requires_grad)

        loss_sum.backward()
        torch.nn.utils.clip_grad_norm_(
            model.parameters() if not hasattr(model, 'module') else model.module.parameters(),
            cfg.train.grad_clip,
        )
        optimizer.step()

        # Track loss values
        for k, v in losses.items():
            val = v.item() if isinstance(v, torch.Tensor) else float(v)
            if k not in meters:
                meters[k] = AverageMeter()
            meters[k].update(val)

        global_step = step_offset + step
        if is_main(rank) and (step + 1) % log_interval == 0:
            lr = optimizer.param_groups[0]['lr']
            loss_strs = '  '.join(f'{k}={meters[k].val:.4f}' for k in sorted(meters))
            print(f'[epoch {epoch+1}  step {step+1}/{len(loader)}]  lr={lr:.2e}  {loss_strs}',
                  flush=True)
            log_step(writer, {k: meters[k].val for k in meters}, lr, global_step)

    return {k: m.avg for k, m in meters.items()}


@torch.no_grad()
def val_epoch(model, loader, cfg, writer, epoch, rank, n_bev_vis=4):
    """Run one val epoch. Returns dict of averaged planning metrics."""
    model.eval()
    # Reset temporal state before each val run
    _reset_temporal_state(model)

    all_results = []
    for data in loader:
        _, data = scatter_kwargs((), data, target_gpus=[torch.cuda.current_device()])
        data = data[0]
        result = model(return_loss=False, rescale=True, **data)
        if isinstance(result, list):
            all_results.extend(result)
        else:
            all_results.append(result)

    # Aggregate planning metrics
    metric_dict = _aggregate_metrics(all_results)

    # Collect BEV images from first n_bev_vis results
    bev_imgs = []
    for res in all_results[:n_bev_vis]:
        try:
            img = bev_render(res)
            bev_imgs.append(img)
        except Exception:
            pass

    if is_main(rank):
        _print_metrics(metric_dict, epoch)
        log_val(writer, metric_dict, bev_imgs, epoch)

    return metric_dict


def _aggregate_metrics(results):
    """Average plan_L2_* and plan_obj_col_* over all valid results."""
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


def _print_metrics(metrics, epoch):
    print(f'\n[val epoch {epoch+1}]')
    for k, v in sorted(metrics.items()):
        print(f'  {k}: {v:.4f}')
    print(flush=True)


def _reset_temporal_state(model):
    """Reset prev_frame_info on the underlying VAD module."""
    m = model.module if hasattr(model, 'module') else model
    if hasattr(m, 'prev_frame_info'):
        m.prev_frame_info = {
            'prev_bev': None,
            'scene_token': None,
            'prev_pos': 0,
            'prev_angle': 0,
        }



# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #

def main():
    args = parse_args()

    with open(args.config) as f:
        cfg = EasyDict(yaml.safe_load(f))

    rank, local_rank, world_size = setup_distributed()

    # ---- work dir --------------------------------------------------------- #
    if is_main(rank):
        os.makedirs(cfg.log.work_dir, exist_ok=True)

    # ---- model ------------------------------------------------------------ #
    model = build_vad_model(cfg)
    model = model.cuda()

    if world_size > 1:
        model = DDP(model, device_ids=[local_rank], find_unused_parameters=True)

    # ---- data ------------------------------------------------------------- #
    train_loader, val_loader = build_dataloaders(cfg, rank, world_size)

    # ---- optimiser -------------------------------------------------------- #
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.train.base_lr,
        weight_decay=cfg.train.weight_decay,
    )

    # ---- resume ----------------------------------------------------------- #
    start_epoch = 0
    if cfg.train.get('resume'):
        start_epoch = load_checkpoint(cfg.train.resume, model, optimizer)
        if is_main(rank):
            print(f'Resumed from {cfg.train.resume}, starting at epoch {start_epoch+1}')

    # ---- TensorBoard ------------------------------------------------------ #
    writer = None
    if is_main(rank):
        writer = SummaryWriter(log_dir=cfg.log.work_dir)

    # ---- signal handler for emergency checkpoint -------------------------- #
    def _emergency_save(signum, frame):
        if is_main(rank):
            path = os.path.join(cfg.log.work_dir, 'emergency_ckpt.pth')
            save_checkpoint(path, current_epoch, model, optimizer, cfg)
            print(f'\nEmergency checkpoint saved to {path}', flush=True)
        cleanup_distributed(world_size)
        sys.exit(0)

    current_epoch = start_epoch
    signal.signal(signal.SIGINT, _emergency_save)
    signal.signal(signal.SIGTERM, _emergency_save)

    # ---- training loop ---------------------------------------------------- #
    for epoch in range(start_epoch, cfg.train.epochs):
        current_epoch = epoch

        # Set epoch on distributed sampler so shuffling varies per epoch
        if world_size > 1 and hasattr(train_loader.sampler, 'set_epoch'):
            train_loader.sampler.set_epoch(epoch)

        # Notify model of current epoch (e.g. LR warmup in VAD_head)
        _m = model.module if hasattr(model, 'module') else model
        if hasattr(_m, 'set_epoch'):
            _m.set_epoch(epoch)

        t0 = time.time()
        avg_losses = train_epoch(model, train_loader, optimizer, None, cfg, writer, epoch, rank, world_size)
        elapsed = time.time() - t0

        if is_main(rank):
            loss_str = '  '.join(f'{k}={v:.4f}' for k, v in sorted(avg_losses.items()))
            print(f'[epoch {epoch+1}/{cfg.train.epochs}] {elapsed:.0f}s  avg_losses: {loss_str}', flush=True)

        # Validation
        if (epoch + 1) % cfg.train.val_interval == 0:
            val_epoch(model, val_loader, cfg, writer, epoch, rank)

        # Checkpoint (rank-0 only)
        if is_main(rank) and (epoch + 1) % cfg.train.checkpoint_interval == 0:
            path = os.path.join(cfg.log.work_dir, f'epoch_{epoch+1}.pth')
            save_checkpoint(path, epoch + 1, model, optimizer, cfg)
            print(f'Saved checkpoint: {path}', flush=True)

    if writer is not None:
        writer.close()

    cleanup_distributed(world_size)


if __name__ == '__main__':
    main()
