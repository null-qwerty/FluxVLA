#!/usr/bin/env python3
"""Compute 52D normalisation statistics for the HandsOn EEF training split.

Streams the *train* episodes only (meta/splits.json -> "train", i.e. the
validation episodes are excluded), applies the same episode-local frame change
as fluxvla.datasets.handson_eef_dataset, and writes a stats.json usable by
NormalizeStatesAndActions.

Usage:
  python tools/handson52_stats.py --root /mnt/data/cpfs/datasets/dexterous_hand/handson \
      --out /mnt/data/cpfs/users/neri/data/handson52/stats.json
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np


def rotvec_to_mat(rv):
    rv = np.asarray(rv, dtype=np.float64)
    theta = np.linalg.norm(rv, axis=-1, keepdims=True)
    axis = rv / np.maximum(theta, 1e-12)
    x, y, z = axis[..., 0], axis[..., 1], axis[..., 2]
    zeros = np.zeros_like(x)
    k = np.stack([np.stack([zeros, -z, y], -1),
                  np.stack([z, zeros, -x], -1),
                  np.stack([-y, x, zeros], -1)], -2)
    eye = np.broadcast_to(np.eye(3), k.shape)
    return (eye + np.sin(theta)[..., None] * k
            + (1.0 - np.cos(theta))[..., None] * (k @ k))


def mat_to_rotvec(mat):
    cos = np.clip((np.trace(mat, axis1=-2, axis2=-1) - 1.0) / 2.0, -1.0, 1.0)
    theta = np.arccos(cos)
    v = np.stack([mat[..., 2, 1] - mat[..., 1, 2],
                  mat[..., 0, 2] - mat[..., 2, 0],
                  mat[..., 1, 0] - mat[..., 0, 1]], -1)
    sin = np.sin(theta)
    scale = np.where(sin > 1e-6, theta / (2.0 * np.maximum(sin, 1e-12)),
                     np.where(theta < 1e-6, 0.5, 0.0))
    return v * scale[..., None]


def to_local(batch, origin):
    batch = np.asarray(batch, dtype=np.float64).copy()
    rot = rotvec_to_mat(origin[3:6])
    for off in (0, 26):
        batch[..., off:off + 3] = (batch[..., off:off + 3]
                                   - origin[:3]) @ rot
        mats = rotvec_to_mat(batch[..., off + 3:off + 6])
        batch[..., off + 3:off + 6] = mat_to_rotvec(
            np.swapaxes(rot, -1, -2) @ mats)
    return batch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--split', default='train')
    parser.add_argument('--max-episodes', type=int, default=0)
    parser.add_argument('--sample-per-episode', type=int, default=200,
                        help='frames sampled per episode for quantiles')
    args = parser.parse_args()

    root = os.path.abspath(args.root)
    meta = os.path.join(root, 'meta')
    info = json.load(open(os.path.join(meta, 'info.json')))
    splits = json.load(open(os.path.join(meta, 'splits.json')))
    keep = set(int(x) for x in splits[args.split])
    episodes = [json.loads(line) for line in open(
        os.path.join(meta, 'episodes.jsonl')) if line.strip()]
    episodes = [e for e in episodes if int(e['episode_index']) in keep]
    episodes.sort(key=lambda e: int(e['episode_index']))
    if args.max_episodes:
        episodes = episodes[:args.max_episodes]

    chunks = int(info.get('chunks_size', 1000))
    n = 52
    total = 0
    s1 = np.zeros(n)
    s2 = np.zeros(n)
    lo = np.full(n, np.inf)
    hi = np.full(n, -np.inf)
    state_s1, state_s2 = np.zeros(n), np.zeros(n)
    state_lo, state_hi = np.full(n, np.inf), np.full(n, -np.inf)
    q_state, q_action = [], []

    import pyarrow.parquet as pq
    for i, episode in enumerate(episodes):
        idx = int(episode['episode_index'])
        path = os.path.join(root, 'data', f'chunk-{idx // chunks:03d}',
                            f'episode_{idx:06d}.parquet')
        table = pq.read_table(path, columns=['observation.state', 'action'])
        state = np.asarray(table.column('observation.state').to_pylist(),
                           dtype=np.float64)
        action = np.asarray(table.column('action').to_pylist(), dtype=np.float64)
        origin = state[0, :6]
        state = to_local(state, origin)
        action = to_local(action, origin)
        total += len(state)
        s1 += action.sum(0)
        s2 += (action ** 2).sum(0)
        lo = np.minimum(lo, action.min(0))
        hi = np.maximum(hi, action.max(0))
        state_s1 += state.sum(0)
        state_s2 += (state ** 2).sum(0)
        state_lo = np.minimum(state_lo, state.min(0))
        state_hi = np.maximum(state_hi, state.max(0))
        if args.sample_per_episode and len(state) > args.sample_per_episode:
            pick = np.linspace(0, len(state) - 1, args.sample_per_episode).astype(int)
            q_state.append(state[pick])
            q_action.append(action[pick])
        else:
            q_state.append(state)
            q_action.append(action)
        if (i + 1) % 500 == 0:
            print(f'[{i + 1}/{len(episodes)}] frames={total}', flush=True)

    mean = s1 / total
    std = np.sqrt(np.maximum(s2 / total - mean ** 2, 1e-12))
    state_mean = state_s1 / total
    state_std = np.sqrt(np.maximum(state_s2 / total - state_mean ** 2, 1e-12))
    q_state = np.concatenate(q_state, 0)
    q_action = np.concatenate(q_action, 0)
    q01 = np.percentile(q_action, 1, axis=0)
    q99 = np.percentile(q_action, 99, axis=0)
    sq01 = np.percentile(q_state, 1, axis=0)
    sq99 = np.percentile(q_state, 99, axis=0)

    stats = {
        'proprio': dict(mean=state_mean.tolist(), std=state_std.tolist(),
                        q01=sq01.tolist(), q99=sq99.tolist(),
                        min=state_lo.tolist(), max=state_hi.tolist()),
        'action': dict(mean=mean.tolist(), std=std.tolist(),
                       q01=q01.tolist(), q99=q99.tolist(),
                       min=lo.tolist(), max=hi.tolist()),
        'num_transitions': int(total),
        'num_episodes': int(len(episodes)),
        'relative_frame': True,
        'split': args.split,
    }
    stats['state'] = stats['proprio']
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, 'w') as f:
        json.dump(stats, f, indent=1)
    print(f'wrote {args.out}: episodes={len(episodes)} frames={total}')


if __name__ == '__main__':
    main()
