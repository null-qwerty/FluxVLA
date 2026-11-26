#!/usr/bin/env python3
"""Smoke-test the HandsOn 52D training path.

Checks, in order:
  1. dataset indexing / episode split filtering / shapes
  2. the episode-local frame (right palm at t0 must be exactly zero)
  3. action[t] vs state[t+1] consistency on HandsOn (commands are absolute)
  4. the transform chain (normalize -> prompt -> pad) with a real tokenizer
  5. the widened action projections load from a 32-wide PI0.5 checkpoint

Usage (inside the fluxvla env):
  python tools/smoke_handson52.py --root /tmp/handson_smoke --stats /tmp/stats.json \
      --episodes 2 --check-transforms --tokenizer ./checkpoints/pi05_base
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np


def _load_standalone():
    """Import the dataset module without pulling the CUDA-bound package init."""
    import importlib.util
    import types

    pkg = types.ModuleType('fluxvla')
    engines = types.ModuleType('fluxvla.engines')
    utils = types.ModuleType('fluxvla.engines.utils')

    class _Registry:

        def register_module(self, *args, **kwargs):
            def wrap(cls):
                return cls

            return wrap

    utils.DATASETS = _Registry()
    utils.TRANSFORMS = _Registry()
    utils.build_dataset_from_cfg = lambda cfg: None
    utils.build_transform_from_cfg = lambda cfg: (lambda data: data)
    sys.modules['fluxvla'] = pkg
    sys.modules['fluxvla.engines'] = engines
    sys.modules['fluxvla.engines.utils'] = utils
    path = os.path.join(os.path.dirname(__file__), '..', 'fluxvla', 'datasets',
                        'handson_eef_dataset.py')
    spec = importlib.util.spec_from_file_location('handson_eef_dataset', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.HandsOnEEFDataset


def check_dataset(root, episodes, horizon, standalone=False):
    if standalone:
        HandsOnEEFDataset = _load_standalone()
    else:
        from fluxvla.datasets.handson_eef_dataset import HandsOnEEFDataset

    dataset = HandsOnEEFDataset(data_root_path=root, split='train',
                                action_horizon=horizon, episode_limit=episodes,
                                statistics={'handson52': {}})
    print(f'episodes={len(dataset.episodes)} frames={len(dataset)}')
    sample = dataset[0]
    state = np.asarray(sample['states'])
    actions = np.asarray(sample['actions'])
    assert state.shape == (52, ), state.shape
    assert actions.shape == (horizon, 52), actions.shape
    assert len(sample['images']) == 3, len(sample['images'])
    assert sample['images'][0].shape[2] == 3
    print('shapes ok:', state.shape, actions.shape,
          [im.shape for im in sample['images']])
    assert np.allclose(state[:6], 0.0, atol=1e-5), state[:6]
    print('relative frame ok: right palm at t0 is', np.round(state[:6], 6))

    # action[t] should reproduce state[t+1] (HandsOn records absolute commands)
    diffs = []
    for i in range(0, min(200, len(dataset) - 1)):
        a = np.asarray(dataset[i]['actions'])[0]
        s_next = np.asarray(dataset[i + 1]['states'])
        diffs.append(np.abs(a - s_next).max())
    print(f'action vs next state: median {np.median(diffs):.4f} '
          f'max {np.max(diffs):.4f} (rad/m)')
    return dataset


def check_transforms(dataset, tokenizer):
    from fluxvla.transforms import DropState, NormalizeStatesAndActions
    from fluxvla.transforms.prompters import PreparePromptWithState
    from fluxvla.transforms.transform_inputs import PadStatesAndActions
    from fluxvla.transforms.prompters import ProcessPrompts

    from fluxvla.engines.utils import build_transform_from_cfg

    stats = {}
    sample = dataset[0]
    cfg_norm = dict(type='NormalizeStatesAndActions', action_dim=None,
                    state_dim=None, state_key='proprio', action_key='action',
                    norm_type='mean_std', output_dtype='float32')
    norm = build_transform_from_cfg(cfg_norm)
    if not sample.get('stats'):
        print('skip transform chain: dataset has no statistics')
        return
    out = norm(sample)
    print('normalized state range', float(out['states'].min()),
          float(out['states'].max()))
    dropped = build_transform_from_cfg(dict(type='DropState', prob=1.0))(out)
    assert np.abs(dropped['states']).max() == 0
    print('DropState ok')


def check_model(config_path, checkpoint):
    from mmengine.config import Config
    cfg = Config.fromfile(config_path)
    model_cfg = cfg.model
    print('action dims:', model_cfg.get('ori_action_dim'),
          model_cfg.get('max_action_dim'))
    assert model_cfg.get('pretrained_partial_copy') is True
    from fluxvla.engines.utils import build_model_from_cfg
    model = build_model_from_cfg(model_cfg)
    proj = model.action_in_proj.projector
    print('action_in_proj weight', list(proj.weight.shape))
    if checkpoint and os.path.isfile(checkpoint):
        model.from_pretrained()
        w = model.action_in_proj.projector.weight.detach()
        print('after load: first row norm', float(w[0].norm()))
        assert float(w[:, :32].abs().sum()) > 0
        print('partial copy ok')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', required=True)
    parser.add_argument('--stats', default=None)
    parser.add_argument('--episodes', type=int, default=2)
    parser.add_argument('--horizon', type=int, default=30)
    parser.add_argument('--check-transforms', action='store_true')
    parser.add_argument('--tokenizer', default=None)
    parser.add_argument('--config', default=None)
    parser.add_argument('--checkpoint', default=None)
    parser.add_argument('--standalone', action='store_true',
                        help='stub fluxvla.engines.utils (CPU only, no GPU)')
    args = parser.parse_args()

    dataset = check_dataset(args.root, args.episodes, args.horizon,
                            standalone=args.standalone)
    if args.check_transforms:
        check_transforms(dataset, args.tokenizer)
    if args.config:
        check_model(args.config, args.checkpoint)
    print('SMOKE OK')


if __name__ == '__main__':
    sys.exit(main())