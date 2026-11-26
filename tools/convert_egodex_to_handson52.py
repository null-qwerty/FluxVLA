#!/usr/bin/env python3
"""Convert EgoDex episodes to the HandsOn 52D EEF space (30 Hz, Wuji hand).

Output layout (same conventions as the other EgoDex EEF converters):

  <out>/ego_eef52.jsonl        one record per ego frame
  <out>/images/<task>/<id>.tar  one tar per episode with frame_%05d.jpg
  <out>/convert_stats.json     retarget residuals / throughput summary

Every record holds

  state        52D: [R xyz(3), R rotvec(3), R_hand20, L xyz(3), L rotvec(3),
               L_hand20] - current-frame absolute palm pose + Wuji hand joints
  action       52D: the same quantities one source frame later (30 Hz)
  action_mask  52D: all ones
  task         language instruction (hdf5 attribute llm_description)
  episode_id / id / timestamp (seconds)
  image_pack / image_member  frame JPEG inside the per-episode tar

The palm pose comes from the EgoDex rightHand/leftHand transform; the 20 Wuji
finger joints are retargeted from the 25 EgoDex hand landmarks with
fluxvla/utils/hand_retarget.py (MJCF FK + per-finger IK).  All 52D vectors are
then re-expressed in an episode-local frame whose origin is the first-frame
right palm pose, exactly like fluxvla/datasets/handson_eef_dataset.py does for
HandsOn, so the mixture is frame-consistent.

Usage:
  python tools/convert_egodex_to_handson52.py \
      --root /mnt/data/cpfs/users/neri/data/egodex/extra \
      --out /mnt/data/cpfs/users/neri/data/egodex52 \
      --fps 30 --workers 20
"""
from __future__ import annotations
import argparse
import importlib.util
import json
import os
import shutil
import subprocess
import tarfile
import tempfile
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

STATE_DIM = 52
HAND_DIM = 20
SOURCE_FPS = 30.0
ACTION_MASK = np.ones(STATE_DIM, dtype=np.float32)
DEFAULT_TASKS = None

_REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_retarget():
    """Load fluxvla/utils/hand_retarget.py without the fluxvla package.

    The converter runs on data-processing nodes that only have numpy / scipy
    / h5py / imageio-ffmpeg installed, so the package __init__ (transformers,
    torch, ...) must not be triggered.
    """
    path = _REPO_ROOT / 'fluxvla' / 'utils' / 'hand_retarget.py'
    spec = importlib.util.spec_from_file_location('fluxvla_hand_retarget',
                                                  str(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


retarget = _load_retarget()
FINGER_NAMES = retarget.FINGER_NAMES
HUMAN_JOINTS = retarget.HUMAN_JOINTS


# --------------------------------------------------------------------- maths
def rotvec_to_mat(rotvec):
    """Rotation vectors (..., 3) -> matrices (..., 3, 3)."""
    rotvec = np.asarray(rotvec, dtype=np.float64)
    theta = np.linalg.norm(rotvec, axis=-1, keepdims=True)
    axis = rotvec / np.maximum(theta, 1e-12)
    x, y, z = axis[..., 0], axis[..., 1], axis[..., 2]
    zeros = np.zeros_like(x)
    skew = np.stack([
        np.stack([zeros, -z, y], -1),
        np.stack([z, zeros, -x], -1),
        np.stack([-y, x, zeros], -1),
    ], -2)
    eye = np.broadcast_to(np.eye(3), skew.shape)
    return (eye + np.sin(theta)[..., None] * skew +
            (1.0 - np.cos(theta))[..., None] * (skew @ skew))


def mat_to_rotvec(mat):
    """Matrices (..., 3, 3) -> rotation vectors (..., 3)."""
    mat = np.asarray(mat, dtype=np.float64)
    cos = np.clip((np.trace(mat, axis1=-2, axis2=-1) - 1.0) / 2.0, -1.0, 1.0)
    theta = np.arccos(cos)
    vector = np.stack([
        mat[..., 2, 1] - mat[..., 1, 2],
        mat[..., 0, 2] - mat[..., 2, 0],
        mat[..., 1, 0] - mat[..., 0, 1],
    ], -1)
    sin = np.sin(theta)
    scale = np.where(sin > 1e-6, theta / (2.0 * np.maximum(sin, 1e-12)),
                     np.where(theta < 1e-6, 0.5, 0.0))
    return vector * scale[..., None]


def to_local(states, origin, mode='spec'):
    """Re-express (..., 52) states relative to an origin palm pose.

    The origin is [palm_xyz(3), palm_rotvec(3)]: p' = R0^T (p - p0) and
    R' = R0^T R for both hands; the 20 hand joints are unchanged.

    ``mode='spec'`` (default) is the transform the 52D data is documented with
    and makes the first frame exactly zero.  ``mode='dataset'`` reproduces
    ``fluxvla/datasets/handson_eef_dataset.py::to_local`` byte for byte, which
    - unlike its own docstring - uses ``origin[:3]`` (the palm position, not
    the rotation vector) to build the rotation.  Keep the default unless the
    HandsOn loader is fixed/changed; see docs in the task report.
    """
    out = np.array(states, dtype=np.float64, copy=True)
    if mode == 'dataset':
        rot = rotvec_to_mat(origin[:3])
    elif mode == 'spec':
        rot = rotvec_to_mat(origin[3:6])
    else:
        raise ValueError('unknown local-frame mode {!r}'.format(mode))
    for offset in (0, 26):
        out[..., offset:offset +
            3] = (out[..., offset:offset + 3] - origin[:3]) @ rot
        mats = rotvec_to_mat(out[..., offset + 3:offset + 6])
        out[..., offset + 3:offset + 6] = mat_to_rotvec(
            np.swapaxes(rot, -1, -2) @ mats)
    return out.astype(np.float32)


# ------------------------------------------------------------------- episodes
def discover(root, tasks=None, max_episodes=0):
    root = Path(root)
    episodes = []
    for hdf5_path in sorted(root.rglob('*.hdf5')):
        video_path = hdf5_path.with_suffix('.mp4')
        if not video_path.is_file():
            continue
        task = hdf5_path.parent.name
        if tasks and task not in tasks:
            continue
        episodes.append({
            'task': task,
            'episode_id': hdf5_path.stem,
            'hdf5': str(hdf5_path),
            'video': str(video_path),
        })
    if max_episodes:
        episodes = episodes[:int(max_episodes)]
    return episodes


def find_ffmpeg():
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:  # noqa: BLE001 - system ffmpeg fallback
        return 'ffmpeg'


def load_hand_landmarks(handle, side):
    """(T, 25, 4, 4) hand landmarks of one side from an EgoDex hdf5 file."""
    transforms = handle['transforms']
    frames = transforms[side + 'Hand'].shape[0]
    landmarks = np.tile(np.eye(4), (frames, len(HUMAN_JOINTS), 1, 1))
    for index, name in enumerate(HUMAN_JOINTS):
        landmarks[:, index] = transforms[side + name][:]
    return landmarks


def extract_frames(video_path, image_dir, fps, max_side):
    """Decode video frames on the target fps grid into image_dir/f_%05d.jpg."""
    image_dir.mkdir(parents=True, exist_ok=True)
    filters = 'fps={:g}'.format(fps)
    if max_side:
        filters += ',scale={}:-2'.format(int(max_side))
    command = [
        find_ffmpeg(),
        '-hide_banner',
        '-loglevel',
        'error',
        # One worker per CPU: keep ffmpeg from spawning a filter thread pool
        # per episode (16 workers x 8 scale threads thrashed an 8-core box).
        '-threads',
        '1',
        '-filter_threads',
        '1',
        '-i',
        str(video_path),
        '-vf',
        filters,
        '-q:v',
        '3',
        str(image_dir / 'f_%05d.jpg'),
    ]
    subprocess.run(command, check=True)
    return sorted(image_dir.glob('f_*.jpg'))


def pack_images(args, episode, image_root, files, frames):
    """Move the decoded JPEGs into the output (one tar or a directory)."""
    members = []
    if args.image_format == 'tar':
        pack_path = image_root / '{}.tar'.format(episode['episode_id'])
        with tarfile.open(pack_path, 'w') as archive:
            for index, path in enumerate(files[:frames]):
                member = 'frame_{:05d}.jpg'.format(index)
                archive.add(str(path), arcname=member)
                members.append(member)
        pack_rel = str(pack_path.relative_to(args.out))
    else:
        final_dir = image_root / episode['episode_id']
        final_dir.mkdir(parents=True, exist_ok=True)
        for index, path in enumerate(files[:frames]):
            member = 'frame_{:05d}.jpg'.format(index)
            shutil.move(str(path), str(final_dir / member))
            members.append(str((final_dir / member).relative_to(args.out)))
        pack_rel = None
    return members, pack_rel


def decode_task(handle, task):
    description = handle.attrs.get('llm_description', task)
    if isinstance(description, bytes):
        description = description.decode('utf-8', 'replace')
    return str(description)


_RETARGET_CACHE = {}


def _get_retargeters(args):
    """Build (and cache per worker process) the two Wuji retargeters."""
    key = (args.xml_right, args.xml_left, int(args.max_nfev))
    cached = _RETARGET_CACHE.get(key)
    if cached is None:
        cached = (retarget.WujiHandRetargeter(
            'right', xml_path=args.xml_right, max_nfev=args.max_nfev),
                  retarget.WujiHandRetargeter(
                      'left', xml_path=args.xml_left, max_nfev=args.max_nfev))
        _RETARGET_CACHE[key] = cached
    return cached


def convert_episode(job):
    """Retarget + pack one EgoDex episode into 52D records."""
    episode, args = job
    started = time.time()
    import h5py

    right_retargeter, left_retargeter = _get_retargeters(args)
    with h5py.File(episode['hdf5'], 'r') as handle:
        right_landmarks = load_hand_landmarks(handle, 'right')
        left_landmarks = load_hand_landmarks(handle, 'left')
        task = decode_task(handle, episode['task'])
        right_palm = handle['transforms/rightHand'][:].astype(np.float64)
        left_palm = handle['transforms/leftHand'][:].astype(np.float64)
    frames = min(
        len(right_palm), len(left_palm), len(right_landmarks),
        len(left_landmarks))
    if frames < 2:
        return {'records': [], 'stats': None, 'skipped': True}
    right_landmarks = right_landmarks[:frames]
    left_landmarks = left_landmarks[:frames]
    right_palm = right_palm[:frames]
    left_palm = left_palm[:frames]

    right_angles, right_stats = right_retargeter.retarget_sequence(
        right_landmarks)
    left_angles, left_stats = left_retargeter.retarget_sequence(left_landmarks)

    absolute = np.zeros((frames, STATE_DIM), dtype=np.float64)
    for start, palm, angles in ((0, right_palm, right_angles), (26, left_palm,
                                                                left_angles)):
        absolute[:, start:start + 3] = palm[:, :3, 3]
        absolute[:, start + 3:start + 6] = mat_to_rotvec(palm[:, :3, :3])
        absolute[:, start + 6:start + 26] = angles
    local = to_local(absolute, absolute[0, 0:6], mode=args.local_frame)
    actions = np.concatenate([local[1:], local[-1:]], axis=0)

    # One ffmpeg pass per episode decodes on the 30 Hz grid (source videos are
    # already 30 fps, so this is a pass-through with a resize).  The JPEGs are
    # written to *local* disk first: CPFS is metadata bound for many small
    # files (one tar per episode is cheap, 600k loose JPEGs are not).
    image_root = Path(args.out) / 'images' / episode['task']
    image_root.mkdir(parents=True, exist_ok=True)
    scratch = Path(tempfile.gettempdir())
    scratch_dir = Path(
        tempfile.mkdtemp(
            prefix='ego52_{}_'.format(episode['episode_id']),
            dir=str(scratch)))
    try:
        files = extract_frames(episode['video'], scratch_dir, args.fps,
                               args.image_max_side)
        frames = min(frames, len(files))
        if frames < 2:
            return {'records': [], 'stats': None, 'skipped': True}
        members, pack_rel = pack_images(args, episode, image_root, files,
                                        frames)
    finally:
        shutil.rmtree(scratch_dir, ignore_errors=True)

    episode_id = '{}/{}'.format(episode['task'], episode['episode_id'])
    records = []
    for index in range(frames):
        record = {
            'id': '{}/{:05d}'.format(episode_id, index),
            'episode_id': episode_id,
            'task': task,
            'state': local[index].tolist(),
            'action': actions[index].tolist(),
            'action_mask': ACTION_MASK.tolist(),
            'timestamp': index / float(args.fps),
        }
        if args.image_format == 'tar':
            record['image_pack'] = pack_rel
            record['image_member'] = members[index]
        else:
            record['image'] = members[index]
        records.append(record)

    elapsed = time.time() - started
    stats = {
        'episode_id': episode_id,
        'frames': int(frames),
        'seconds': elapsed,
        'right': right_stats.reshape(-1, 3).astype(np.float32),
        'left': left_stats.reshape(-1, 3).astype(np.float32),
    }
    return {'records': records, 'stats': stats, 'skipped': False}


# ------------------------------------------------------------------- driver
def summarize_residuals(stats_list):
    """Percentiles of the retarget residual per hand and target kind."""
    summary = {
        'episodes': sum(1 for stats in stats_list if stats),
        'frames': 0
    }
    for hand in ('right', 'left'):
        chunks = []
        for stats in stats_list:
            if stats is None:
                continue
            values = np.asarray(stats[hand], dtype=np.float64)
            if values.size:
                chunks.append(values)
        if not chunks:
            continue
        values = np.concatenate(chunks, axis=0).astype(np.float64)
        values *= 1000.0
        labels = ('pip', 'dip', 'tip')
        summary[hand] = {}
        for index, label in enumerate(labels):
            column = values[:, index]
            summary[hand][label] = {
                'median_mm': float(np.median(column)),
                'mean_mm': float(np.mean(column)),
                'p90_mm': float(np.percentile(column, 90)),
                'p99_mm': float(np.percentile(column, 99)),
                'max_mm': float(column.max()),
            }
        summary[hand]['all'] = {
            'median_mm': float(np.median(values)),
            'p90_mm': float(np.percentile(values, 90)),
            'p99_mm': float(np.percentile(values, 99)),
            'max_mm': float(values.max()),
        }
    summary['frames'] = int(
        sum((stats['frames'] if stats else 0) for stats in stats_list))
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--root',
        required=True,
        help='EgoDex extra root (<root>/<task>/<id>.hdf5)')
    parser.add_argument(
        '--out', required=True, help='output directory (jsonl + images/)')
    parser.add_argument(
        '--fps',
        type=float,
        default=SOURCE_FPS,
        help='target control frequency (default 30 = source)')
    parser.add_argument('--ego-fps', type=float, default=SOURCE_FPS)
    parser.add_argument('--max-episodes', type=int, default=0)
    parser.add_argument('--tasks', nargs='*', default=None)
    parser.add_argument('--workers', type=int, default=16)
    parser.add_argument('--image-max-side', type=int, default=640)
    parser.add_argument(
        '--image-format', choices=('tar', 'jpg'), default='tar')
    parser.add_argument(
        '--xml-dir',
        default=None,
        help='HandsOn MJCF directory (default: CPFS path)')
    parser.add_argument('--max-nfev', type=int, default=40)
    parser.add_argument(
        '--local-frame',
        choices=('spec', 'dataset'),
        default='spec',
        help='episode-local frame convention (see to_local)')
    parser.add_argument('--stats-out', default=None)
    parser.add_argument(
        '--skip-existing',
        action='store_true',
        help='skip episodes whose tar already exists')
    args = parser.parse_args(argv)

    if abs(args.fps - args.ego_fps) > 1e-9:
        raise SystemExit('only fps == ego_fps is supported (no resampling)')
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    xml_dir = args.xml_dir or retarget.DEFAULT_XML_DIR
    args.xml_right = os.path.join(xml_dir, 'rokae_wuji1_right.xml')
    args.xml_left = os.path.join(xml_dir, 'rokae_wuji1_left.xml')
    args.out = str(out)
    args.max_nfev = int(args.max_nfev)

    episodes = discover(args.root, args.tasks, args.max_episodes)
    if args.skip_existing:
        kept = []
        for episode in episodes:
            pack = out / 'images' / episode['task'] / ('{}.tar'.format(
                episode['episode_id']))
            if not pack.is_file():
                kept.append(episode)
        print(
            '[ego52] skipping {} already converted episodes'.format(
                len(episodes) - len(kept)),
            flush=True)
        episodes = kept
    print(
        '[ego52] {} episodes under {}'.format(len(episodes), args.root),
        flush=True)

    jsonl_path = out / 'ego_eef52.jsonl'
    stats_out = args.stats_out or str(out / 'convert_stats.json')
    if jsonl_path.exists() and not args.skip_existing:
        jsonl_path.unlink()
    shutil.rmtree(str(out / 'images' / '.scratch'), ignore_errors=True)
    statistics = []
    written = 0
    failures = []
    started = time.time()
    jobs = [(episode, args) for episode in episodes]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(convert_episode, job): job[0] for job in jobs}
        done = 0
        for future in as_completed(futures):
            episode = futures[future]
            done += 1
            try:
                result = future.result()
            except Exception:  # noqa: BLE001 - keep the batch going
                failures.append({
                    'episode': episode['episode_id'],
                    'task': episode['task'],
                    'error': traceback.format_exc()
                })
                print(
                    '[ego52] FAILED {}'.format(episode['episode_id']),
                    flush=True)
                continue
            statistics.append(result['stats'])
            if result['records']:
                with open(jsonl_path, 'a', encoding='utf-8') as stream:
                    for record in result['records']:
                        stream.write(json.dumps(record) + '\n')
                written += len(result['records'])
            if done % 10 == 0 or done == len(jobs):
                elapsed = time.time() - started
                ep_rate = done / max(elapsed, 1e-9)
                fps = written / max(elapsed, 1e-9)
                eta = (len(jobs) - done) / max(ep_rate, 1e-9)
                print(
                    '[ego52] {}/{} episodes, {} frames, {:.1f} frames/s, '
                    'elapsed {:.0f}s, eta {:.0f}s'.format(
                        done, len(jobs), written, fps, elapsed, eta),
                    flush=True)

    summary = summarize_residuals(statistics)
    summary.update({
        'episodes_requested': len(jobs),
        'episodes_converted': len(statistics),
        'frames_written': written,
        'failures': len(failures),
        'seconds': time.time() - started,
        'fps': args.fps,
        'state_dim': STATE_DIM,
        'action_mask': '52 ones',
        'max_nfev': args.max_nfev,
    })
    with open(stats_out, 'w', encoding='utf-8') as stream:
        json.dump(summary, stream, indent=1)
    if failures:
        with open(out / 'convert_failures.json', 'w', encoding='utf-8') as f:
            json.dump(failures, f, indent=1)
    print(
        '[ego52] wrote {} frames to {}'.format(written, jsonl_path),
        flush=True)
    print(
        '[ego52] retarget residuals: {}'.format(
            json.dumps({
                hand: summary.get(hand, {}).get('all', {})
                for hand in ('right', 'left')
            })),
        flush=True)
    print('[ego52] stats -> {}'.format(stats_out), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
