import sys
sys.path.append('')

import mmcv
from mmdet3d.datasets import build_dataset

from projects.mmdet3d_plugin.datasets.builder import build_dataloader


def build_dataloaders(cfg, rank, world_size):
    """Build train and val DataLoaders from runner YAML config.

    Overrides the mmcv config's data paths with values from the YAML so the
    single .py config stays unchanged on disk.

    Args:
        cfg:        EasyDict loaded from the runner YAML.
        rank:       Current process rank (0 for single-GPU).
        world_size: Total number of processes.

    Returns:
        (train_loader, val_loader)
        val_loader is always single-process (distributed eval is inaccurate).
    """
    mm_cfg = mmcv.Config.fromfile(cfg.model.config)

    data_root = cfg.data.root.rstrip('/') + '/'
    mm_cfg.data.train.data_root = data_root
    mm_cfg.data.train.ann_file = cfg.data.ann_train
    mm_cfg.data.val.data_root = data_root
    mm_cfg.data.val.ann_file = cfg.data.ann_val

    dist = world_size > 1

    # samples_per_gpu lives in data.val in the mmcv config (used by the mmcv
    # runner), but VADCustomNuScenesDataset.__init__ doesn't accept it.
    mm_cfg.data.val.pop('samples_per_gpu', None)

    train_dataset = build_dataset(mm_cfg.data.train)
    val_dataset = build_dataset(mm_cfg.data.val)

    train_loader = build_dataloader(
        train_dataset,
        samples_per_gpu=cfg.data.batch_size_per_gpu,
        workers_per_gpu=cfg.data.num_workers,
        dist=dist,
        shuffle=True,
    )

    val_loader = build_dataloader(
        val_dataset,
        samples_per_gpu=1,
        workers_per_gpu=cfg.data.num_workers,
        dist=False,
        shuffle=False,
    )

    return train_loader, val_loader
