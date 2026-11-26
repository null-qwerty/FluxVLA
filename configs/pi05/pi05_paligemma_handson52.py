# Copyright 2026 Limx Dynamics
"""PI0.5 on HandsOn (ROKAE AR5 + Wuji hand) in the 52D EEF space.

One config serves every recipe in scripts/dlc_handson.sh; the environment
selects the data mixture and the schedule:

  HANDSON52_ROOT     HandsOn LeRobot v2.1 root (default /mnt/data/cpfs/datasets/dexterous_hand/handson)
  HANDSON52_STATS    52D statistics json (tools/handson52_stats.py)
  EGO52_ROOT         ego -> 52D dataset root written by
                     tools/convert_egodex_to_handson52.py (mixed runs only)
  EGO_MIX_WEIGHT     ego sampling probability (0.0 = baseline, no ego)
  MAX_STEPS          optimizer steps
  STATE_DROPOUT      probability of zeroing the normalised state
  PI05_CHECKPOINT    base checkpoint (default ./checkpoints/pi05_base)

Space (right26, left26):
  state  = [R xyz, R rotvec, R hand20, L xyz, L rotvec, L hand20]
  action = same layout, absolute palm + hand targets, 30 Hz
Both datasets are re-expressed in an episode-local frame (right palm at t0), so
the mixture is frame-consistent.  The HandsOn validation split is excluded.

NOTE (model side): PI0.5 ships 32-wide action projections, so switching to 52D
requires widening action_in_proj/action_out_proj (max_action_dim=64) and
initialising the new rows from the base checkpoint.  See
docs/handson_training.md; scripts/dlc_handson.sh checks for it.
"""
import os

import json

_base_ = './pi05_paligemma_robocasa_full_data_full_finetune.py'

_DATA_ROOT = os.environ.get('DATA_ROOT', '/mnt/data/cpfs/users/neri')
_HANDSON_ROOT = os.path.abspath(
    os.environ.get('HANDSON52_ROOT',
                   '/mnt/data/cpfs/datasets/dexterous_hand/handson'))
_HANDSON_STATS_PATH = os.environ.get(
    'HANDSON52_STATS', f'{_DATA_ROOT}/data/handson52/stats.json')
_EGO_ROOT = os.environ.get('EGO52_ROOT', f'{_DATA_ROOT}/data/egodex52')
# Mixture sampling probability for ego. 'natural' keeps both streams at the
# same number of epochs (probability proportional to frame count); a float is
# an explicit probability; 0 disables the ego stream.
_EGO_MIX = os.environ.get('EGO_MIX_WEIGHT', '0').strip()
# Train-split frame counts, used for the natural mixture only.
_HANDSON_FRAMES = int(os.environ.get('HANDSON_TRAIN_FRAMES', '5095027'))
_EGO_FRAMES = int(os.environ.get('EGO_FRAMES', '596195'))
if _EGO_MIX.lower() in ('natural', 'auto', 'proportional'):
    _EGO_WEIGHT = _EGO_FRAMES / float(_EGO_FRAMES + _HANDSON_FRAMES)
else:
    _EGO_WEIGHT = float(_EGO_MIX or '0')
_STATE_DROPOUT = float(os.environ.get('STATE_DROPOUT', '0'))
_MAX_STEPS = int(os.environ.get('MAX_STEPS', '100000'))
_CKPT_ROOT = os.environ.get('CKPT_ROOT', f'{_DATA_ROOT}/checkpoints')
_PI05_CHECKPOINT = os.environ.get('PI05_CHECKPOINT',
                                  f'{_CKPT_ROOT}/pi05_base/model.safetensors')
_PI05_TOKENIZER = os.environ.get('PI05_TOKENIZER', f'{_CKPT_ROOT}/pi05_base')

if not os.path.isfile(_HANDSON_STATS_PATH):
    raise FileNotFoundError(
        f'HandsOn 52D statistics not found: {_HANDSON_STATS_PATH}. Run '
        'tools/handson52_stats.py (train split only) or set HANDSON52_STATS.')
_STATS = {'handson52': json.load(open(_HANDSON_STATS_PATH))}

STATISTIC_NAME = 'handson52'
ACTION_DIM = 52
MODEL_ACTION_DIM = 64
CHUNK = 30
EXECUTE = 16

_TRANSFORMS = [
    dict(type='NormalizeStatesAndActions',
         action_dim=None,
         state_dim=None,
         state_key='proprio',
         action_key='action',
         norm_type='mean_std',
         output_dtype='float32'),
    # Must run after normalisation so zeros mean "unknown state".
    dict(type='DropState', prob=_STATE_DROPOUT),
    dict(type='PreparePromptWithState',
         lowercase_task_description=False,
         add_action_prefix=True),
    dict(type='ProcessPrompts',
         max_len=200,
         tokenizer=dict(type='PretrainedTokenizer',
                        model_path=_PI05_TOKENIZER)),
    dict(type='PadStatesAndActions', model_action_dim=MODEL_ACTION_DIM),
    # PI05 wants (B, 3*N, H, W): the three views are channel-stacked, with
    # img_masks (B, N). RandomCropImages / ColorJitterImages operate on a
    # single image, so they are omitted until a per-view variant exists.
    dict(type='ResizeImages', height=224, width=224),
    dict(type='SimpleNormalizeImages'),
]

_HANDSON_SOURCE = dict(
    _delete_=True,
    type='HandsOnEEFDataset',
    data_root_path=_HANDSON_ROOT,
    split='train',
    action_horizon=CHUNK,
    cameras=('front', 'wrist_left', 'wrist_right'),
    statistic_name=STATISTIC_NAME,
    statistics=_STATS,
    relative_frame=True,
    transforms=_TRANSFORMS,
)

if _EGO_WEIGHT > 0:
    _EGO_SOURCE = dict(
        _delete_=True,
        type='EgoEEFDataset',
        anno_json_path=f'{os.path.abspath(_EGO_ROOT)}/ego_eef52.jsonl',
        data_root_path=os.path.abspath(_EGO_ROOT),
        action_horizon=CHUNK,
        state_dim=ACTION_DIM,
        # EgoEEFDataset stores the dict it is given directly under 'stats'.
        statistics=_STATS[STATISTIC_NAME],
        # EgoDex has a single egocentric camera; pad to the 3 HandsOn views so
        # both sources produce the same prompt token layout.
        transforms=[dict(type='PadImages', num_views=3)] + _TRANSFORMS,
    )
    _DATASET = dict(
        type='EEFMixedDataset',
        datasets=[_EGO_SOURCE, _HANDSON_SOURCE],
        weights=[_EGO_WEIGHT, 1.0 - _EGO_WEIGHT],
        statistics=[_STATS, _STATS],
        # The base recipe is a ParquetDataset with 24 RoboCasa roots; clear it
        # so the merged config does not inherit those paths (the preflight
        # would otherwise validate them and the builder would receive them).
        data_root_path=None,
    )
else:
    _DATASET = _HANDSON_SOURCE

train_dataloader = dict(
    per_device_batch_size=8,
    per_device_num_workers=4,
    dataset=dict(
        type='DistributedBalancedRepeatingDataset',
        seed=42,
        reshuffle_each_epoch=True,
        name_mappings={
            'observation.state': ['proprio'],
            'action': ['action'],
        },
        statistic_keys=['observation.state', 'timestamp', 'action'],
        statistic_name=STATISTIC_NAME,
        dataset_statistics=_STATS,
        datasets=_DATASET,
    ))

model = dict(
    ori_action_dim=ACTION_DIM,
    max_action_dim=MODEL_ACTION_DIM,
    # Must equal max_action_dim: the loss tensor is 64-wide and the per-dim
    # action mask is zero-padded to 64, so a 52 here makes the widths disagree.
    loss_action_dim=MODEL_ACTION_DIM,
    pretrained_partial_copy=True,
    n_action_steps=EXECUTE,
    action_in_proj=dict(type='LinearProjector', in_dim=MODEL_ACTION_DIM,
                        out_dim=1024),
    action_out_proj=dict(type='LinearProjector', in_dim=1024,
                         out_dim=MODEL_ACTION_DIM),
    pretrained_name_or_path=_PI05_CHECKPOINT,
)

runner = dict(
    max_steps=_MAX_STEPS,
    seed=42,
    save_iter_interval=10000,
    max_keep_ckpts=10,
    lr_scheduler=dict(warmup_steps=5000, decay_steps=max(1000, _MAX_STEPS // 2)),
    metric=dict(run_dir='work_dirs/pi05_handson52'),
)

eval = dict(output_dir='work_dirs/pi05_handson52')