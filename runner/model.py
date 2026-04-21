import os
import sys
import importlib
sys.path.append('')

import mmcv
from mmdet3d.models import build_model


def _import_plugin(mm_cfg):
    """Import the mmdet3d plugin package so custom modules register themselves."""
    if not getattr(mm_cfg, 'plugin', False):
        return
    plugin_dir = getattr(mm_cfg, 'plugin_dir', None)
    if plugin_dir is None:
        return
    _module_dir = os.path.dirname(plugin_dir)
    parts = _module_dir.split('/')
    module_path = parts[0]
    for part in parts[1:]:
        module_path = module_path + '.' + part
    importlib.import_module(module_path)


def build_vad_model(cfg):
    """Build VAD model from runner YAML config.

    Reads the mmcv .py config referenced by cfg.model.config, imports the
    plugin (to register custom modules), then builds and initialises the model.
    DDP wrapping is the caller's responsibility.

    Returns:
        nn.Module on CPU with weights initialised.
    """
    mm_cfg = mmcv.Config.fromfile(cfg.model.config)
    _import_plugin(mm_cfg)
    model = build_model(
        mm_cfg.model,
        train_cfg=mm_cfg.get('train_cfg'),
        test_cfg=mm_cfg.get('test_cfg'),
    )
    model.init_weights()
    return model
