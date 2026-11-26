# Copyright 2026 Limx Dynamics
"""HandsOn (Wuji hand) LeRobot v2.1 dataset in the 52D EEF space.

Each episode is one parquet (LeRobot v2.1) with

    observation.state : 52 = [R xyz(3), R rotvec(3), R hand20, L xyz(3), L rotvec(3), L hand20]
    action            : 52, absolute palm + hand commands, same order
    observation.images.front / wrist_left / wrist_right : h264 videos

and three mp4 files per episode.  HandsOn commands live in the simulation world
frame; EgoDex only has an ARKit origin frame, so both datasets are re-expressed
in an *episode-local* frame (right palm pose at the first frame) before mixing.
Set relative_frame=False to keep raw world coordinates.
"""
from __future__ import annotations

import json
import os
from collections import OrderedDict
from typing import Dict, List, Optional, Sequence

import numpy as np

from fluxvla.engines.utils import DATASETS, TRANSFORMS

STATE_DIM = 52
CAMERAS = ('front', 'wrist_left', 'wrist_right')


def rotvec_to_mat(rv: np.ndarray) -> np.ndarray:
    """Rotation vectors (..., 3) -> matrices (..., 3, 3)."""
    rv = np.asarray(rv, dtype=np.float64)
    theta = np.linalg.norm(rv, axis=-1, keepdims=True)
    axis = rv / np.maximum(theta, 1e-12)
    x, y, z = axis[..., 0], axis[..., 1], axis[..., 2]
    zeros = np.zeros_like(x)
    k = np.stack([
        np.stack([zeros, -z, y], -1),
        np.stack([z, zeros, -x], -1),
        np.stack([-y, x, zeros], -1),
    ], -2)
    eye = np.broadcast_to(np.eye(3), k.shape)
    s = np.sin(theta)[..., None]
    c = np.cos(theta)[..., None]
    return eye + s * k + (1.0 - c) * (k @ k)


def mat_to_rotvec(mat: np.ndarray) -> np.ndarray:
    """Matrices (..., 3, 3) -> rotation vectors (..., 3)."""
    mat = np.asarray(mat, dtype=np.float64)
    cos = np.clip((np.trace(mat, axis1=-2, axis2=-1) - 1.0) / 2.0, -1.0, 1.0)
    theta = np.arccos(cos)
    v = np.stack([
        mat[..., 2, 1] - mat[..., 1, 2],
        mat[..., 0, 2] - mat[..., 2, 0],
        mat[..., 1, 0] - mat[..., 0, 1],
    ], -1)
    sin = np.sin(theta)
    scale = np.where(sin > 1e-6, theta / (2.0 * np.maximum(sin, 1e-12)),
                     np.where(theta < 1e-6, 0.5, 0.0))
    return v * scale[..., None]


def to_local(state: np.ndarray, origin_pose: np.ndarray) -> np.ndarray:
    """Re-express a 52D vector relative to an origin palm pose (xyz+rotvec)."""
    state = np.asarray(state, dtype=np.float64).copy()
    if origin_pose is None:
        return state.astype(np.float32)
    rot = rotvec_to_mat(origin_pose[3:6])
    trans = origin_pose[:3]
    for offset in (0, 26):
        pos = state[..., offset:offset + 3] - trans
        state[..., offset:offset + 3] = pos @ rot
        mats = rotvec_to_mat(state[..., offset + 3:offset + 6])
        state[..., offset + 3:offset + 6] = mat_to_rotvec(
            np.swapaxes(rot, -1, -2) @ mats)
    return state.astype(np.float32)


def _retry(call, what: str, attempts: int = 3, delay: float = 0.5):
    """Retry a filesystem call that can fail transiently on a shared mount.

    CPFS occasionally returns EIO/EAGAIN under metadata pressure; a dataloader
    worker raising there kills the whole job, so a couple of retries are much
    cheaper than a restart.
    """
    import time

    last = None
    for attempt in range(attempts):
        try:
            return call()
        except OSError as error:
            last = error
            if attempt + 1 < attempts:
                time.sleep(delay * (attempt + 1))
    raise OSError(f'{what} failed after {attempts} attempts: {last}') from last


class _VideoFrames:
    """Frame decoder with one open handle per video path."""

    def __init__(self, cache_size: int = 4):
        self.cache = OrderedDict()
        self.cache_size = cache_size
        self.kind = None

    def _open(self, path: str):
        if self.kind is None:
            try:
                from torchcodec.decoders import VideoDecoder  # noqa: F401
                self.kind = 'torchcodec'
            except Exception:  # noqa: BLE001
                self.kind = 'pyav'
        if self.kind == 'torchcodec':
            from torchcodec.decoders import VideoDecoder
            return _retry(lambda: VideoDecoder(path, device='cpu'),
                          f'open {path}')
        import av
        return _retry(lambda: av.open(path), f'open {path}')

    def frames(self, paths: Sequence[str], indices: Sequence[int]) -> np.ndarray:
        frames = []
        for path, index in zip(paths, indices):
            handle = self.cache.get(path)
            if handle is None:
                handle = self._open(path)
                self.cache[path] = handle
                while len(self.cache) > self.cache_size:
                    _, old = self.cache.popitem(last=False)
                    try:
                        if self.kind == 'pyav':
                            old.close()
                    except Exception:  # noqa: BLE001
                        pass
            else:
                self.cache.move_to_end(path)
            frames.append(self._frame(handle, int(index)))
        # Cameras have different resolutions (front 854x480, wrists 848x480), so
        # this must stay a list; the resize transform handles each view.
        return frames

    def _frame(self, handle, index: int) -> np.ndarray:
        if self.kind == 'torchcodec':
            data = handle.get_frames_at(indices=[index]).data
            return np.ascontiguousarray(data[0].permute(1, 2, 0).numpy())
        container = handle
        stream = container.streams.video[0]
        container.seek(int(index / 30.0 * 1e6), stream=stream, backward=True)
        time_base = float(stream.time_base) if stream.time_base else 0.0
        fallback = None
        last = None
        for frame in container.decode(stream):
            last = frame
            if frame.pts is not None and time_base:
                decoded = int(round(frame.pts * time_base * 30.0))
                if decoded == index:
                    return frame.to_ndarray(format='rgb24')
                if decoded > index:
                    break
            if fallback is None:
                fallback = frame
        candidate = last if last is not None else fallback
        if candidate is None:
            raise RuntimeError('video frame seek failed')
        return candidate.to_ndarray(format='rgb24')


def _resize(images, size: int) -> list:
    import cv2
    out = []
    for image in images:
        h, w = image.shape[:2]
        scale = size / max(h, w)
        out.append(cv2.resize(image, (int(round(w * scale)), int(round(h * scale))),
                              interpolation=cv2.INTER_AREA))
    return out


@DATASETS.register_module()
class HandsOnEEFDataset:
    """LeRobot v2.1 HandsOn episodes exposed as 52D EEF samples."""

    def __init__(self,
                 data_root_path: str,
                 split: str = 'train',
                 action_horizon: int = 30,
                 cameras: Sequence[str] = CAMERAS,
                 statistics: Optional[Dict] = None,
                 statistic_name: str = 'handson_eef',
                 relative_frame: bool = True,
                 transforms: Optional[List] = None,
                 episode_limit: int = 0,
                 episode_stride: int = 1,
                 image_size: Optional[int] = None,
                 seed: int = 0,
                 *args,
                 **kwargs) -> None:
        self.root = os.path.abspath(os.path.expanduser(data_root_path))
        self.action_horizon = int(action_horizon)
        self.cameras = tuple(cameras)
        self.statistics = statistics or {}
        self.statistic_name = statistic_name
        self.relative_frame = bool(relative_frame)
        self.image_size = image_size
        self.seed = int(seed)
        self.transforms = [build_transform(t) for t in (transforms or [])]

        meta = os.path.join(self.root, 'meta')
        with open(os.path.join(meta, 'info.json')) as f:
            self.info = json.load(f)
        with open(os.path.join(meta, 'episodes.jsonl')) as f:
            episodes = [json.loads(line) for line in f if line.strip()]
        with open(os.path.join(meta, 'tasks.jsonl')) as f:
            self.tasks = [json.loads(line) for line in f if line.strip()]

        keep = None
        splits_path = os.path.join(meta, 'splits.json')
        if os.path.isfile(splits_path):
            with open(splits_path) as f:
                split_meta = json.load(f)
            key = 'train' if split == 'train' else 'validation'
            if isinstance(split_meta.get(key), list):
                keep = set(int(x) for x in split_meta[key])
        if keep is None and split != 'all':
            raise ValueError(f'{self.root}: split={split!r} requires '
                             f'meta/splits.json with a {split!r} list')
        episodes = [e for e in episodes
                    if keep is None or int(e['episode_index']) in keep]
        episodes = episodes[::max(1, int(episode_stride))]
        if episode_limit:
            episodes = episodes[:int(episode_limit)]
        if not episodes:
            raise ValueError(f'{self.root}: no episodes for split={split!r}')

        self.episodes = episodes
        self.episode_index = np.array(
            [int(e['episode_index']) for e in episodes], dtype=np.int64)
        self.lengths = np.array([int(e['length']) for e in episodes],
                                dtype=np.int64)
        self.offsets = np.concatenate([[0], np.cumsum(self.lengths)])
        self.total_frames = int(self.offsets[-1])

        # DistributedBalancedRepeatingDataset reads .stats unconditionally, but
        # only uses it when dataset_statistics is not supplied. HandsOn
        # statistics always come from handson52_stats.py via the config, so an
        # empty list is enough and avoids parsing 15k episode-stat lines on
        # every rank.
        self.stats = []
        self._tables = OrderedDict()
        self._origins = OrderedDict()
        # One handle per camera is enough for a sample; a larger cache only
        # holds decoder buffers open, which costs memory on every worker.
        cache_size = int(os.environ.get('HANDSON_VIDEO_CACHE', '4'))
        self._videos = _VideoFrames(cache_size=cache_size)
        self._chunks = int(self.info.get('chunks_size', 1000))

    def __len__(self) -> int:
        return self.total_frames

    def _episode_slot(self, index: int) -> tuple:
        slot = int(np.searchsorted(self.offsets, index, side='right') - 1)
        return slot, index - int(self.offsets[slot])

    def _parquet_path(self, episode: int) -> str:
        chunk = episode // self._chunks
        return os.path.join(self.root, 'data', f'chunk-{chunk:03d}',
                            f'episode_{episode:06d}.parquet')

    def _table(self, episode: int):
        table = self._tables.get(episode)
        if table is None:
            import pyarrow.parquet as pq
            path = self._parquet_path(episode)
            table = _retry(lambda: pq.read_table(path), f'read {path}')
            self._tables[episode] = table
            while len(self._tables) > 2:
                self._tables.popitem(last=False)
        else:
            self._tables.move_to_end(episode)
        return table

    def _origin(self, episode: int):
        if not self.relative_frame:
            return None
        origin = self._origins.get(episode)
        if origin is None:
            table = self._table(episode)
            state = np.asarray(
                table.column('observation.state')[0].as_py(), dtype=np.float64)
            origin = state[:6]
            self._origins[episode] = origin
            while len(self._origins) > 64:
                self._origins.popitem(last=False)
        else:
            self._origins.move_to_end(episode)
        return origin

    def _video_path(self, episode: int, camera: str) -> str:
        chunk = episode // self._chunks
        return os.path.join(self.root, 'videos', f'chunk-{chunk:03d}',
                            f'observation.images.{camera}',
                            f'episode_{episode:06d}.mp4')

    def _task_name(self, table, row: int) -> str:
        task_index = int(table.column('task_index')[row].as_py())
        if 0 <= task_index < len(self.tasks):
            return self.tasks[task_index].get('task', '')
        return ''

    def __getitem__(self, index: int, dataset_statistics=None) -> Dict:
        # DistributedBalancedRepeatingDataset always passes its statistics dict;
        # this dataset already carries them from the config.
        del dataset_statistics
        slot, t = self._episode_slot(index)
        episode = int(self.episode_index[slot])
        length = int(self.lengths[slot])
        table = self._table(episode)

        horizon = self.action_horizon
        rows = list(range(t, min(t + horizon, length)))
        pad = horizon - len(rows)
        states = np.asarray(table.column('observation.state')[t].as_py(),
                            dtype=np.float32)
        actions = np.stack([
            np.asarray(table.column('action')[r].as_py(), dtype=np.float32)
            for r in rows
        ])
        # Per-dimension masks to match EgoEEFDataset, so a mixed batch has one
        # (B, H, D) mask instead of a ragged (B, H) / (B, H, D) pair.
        masks = np.ones((len(rows), STATE_DIM), dtype=np.float32)
        if pad:
            actions = np.concatenate(
                [actions, np.repeat(actions[-1:], pad, axis=0)], axis=0)
            masks = np.concatenate(
                [masks, np.zeros((pad, STATE_DIM), dtype=np.float32)], axis=0)

        origin = self._origin(episode)
        if origin is not None:
            states = to_local(states, origin)
            actions = to_local(actions, origin)

        images = self._videos.frames(
            [self._video_path(episode, c) for c in self.cameras], [t, t, t])
        if self.image_size:
            images = _resize(images, int(self.image_size))

        sample = {
            'states': states,
            'actions': actions.astype(np.float32),
            'action_masks': masks,
            'images': [np.ascontiguousarray(i) for i in images],
            'img_masks': np.ones(len(self.cameras), dtype=bool),
            'task_description': self._task_name(table, t),
            # The collator iterates the first sample's keys, so every source in
            # a mixed batch must expose the same key set (EgoEEFDataset has it).
            'timestamp': np.asarray(t / 30.0, dtype=np.float64),
            'info': self.info,
            'stats': self.statistics.get(self.statistic_name, {}),
        }
        for transform in self.transforms:
            sample = transform(sample)
        return sample

def build_transform(cfg):
    """Build one transform config through the FluxVLA registry."""
    from fluxvla.engines.utils.builder import build_transform_from_cfg
    return build_transform_from_cfg(cfg)