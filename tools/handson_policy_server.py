#!/usr/bin/env python3
"""Serve a FluxVLA HandsOn-52D checkpoint over the HandsOn policy protocol.

The simulator (Isaac Sim / Python 3.11) runs in its own process and talks to
this server over HTTP: it POSTs a NumPy NPZ with the measured 52D state, the
three camera frames, the language prompt and a seed/latent index, and expects
JSON with absolute world EEF52 actions of shape (horizon, 52).

Coordinate contract
-------------------
Training data is episode-relative (right palm pose at the first frame is the
origin), while the simulator speaks absolute world coordinates. This server
therefore keeps one origin per episode and inverts the transform on the way in
and out:

    state_rel = R0^T (state_world - p0)      (rotation: R0^T R)
    action_world = R0 action_rel + p0

The origin is taken from the first request of an episode and reset when the
prompt changes or the measured palm jumps (a new episode).

Usage
-----
  python tools/handson_policy_server.py \
      --config configs/pi05/pi05_paligemma_handson52.py \
      --checkpoint work_dirs/pi05_handson52_baseline/checkpoints/latest-checkpoint.safetensors \
      --port 8000
"""
from __future__ import annotations

import argparse
import io
import json
import os
import sys
import threading

import numpy as np

STATE_DIM = 52
CAMERA_KEYS = ('front', 'wrist_left', 'wrist_right')


# --------------------------------------------------------------- geometry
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


def to_local(vectors, origin):
    out = np.asarray(vectors, dtype=np.float64).copy()
    rot = rotvec_to_mat(origin[3:6])
    for offset in (0, 26):
        out[..., offset:offset + 3] = (out[..., offset:offset + 3]
                                       - origin[:3]) @ rot
        mats = rotvec_to_mat(out[..., offset + 3:offset + 6])
        out[..., offset + 3:offset + 6] = mat_to_rotvec(
            np.swapaxes(rot, -1, -2) @ mats)
    return out


def to_world(vectors, origin):
    out = np.asarray(vectors, dtype=np.float64).copy()
    rot = rotvec_to_mat(origin[3:6])
    for offset in (0, 26):
        out[..., offset:offset + 3] = out[..., offset:offset + 3] @ rot.T \
            + origin[:3]
        mats = rotvec_to_mat(out[..., offset + 3:offset + 6])
        out[..., offset + 3:offset + 6] = mat_to_rotvec(
            rot @ mats)
    return out


# ------------------------------------------------------------------ model
class Policy:

    def __init__(self, config, checkpoint, device='cuda', denoise_steps=10,
                 horizon=30):
        import torch
        from mmengine.config import Config
        from mmengine.config.utils import ConfigParsingError

        self.torch = torch
        try:
            cfg = Config.fromfile(config)
        except (ConfigParsingError, RuntimeError):
            cfg = Config.fromfile(config, lazy_import=False)

        self.cfg = cfg
        self.horizon = int(horizon)
        self.device = torch.device(device)
        self.stats = cfg.train_dataloader.dataset.dataset_statistics[
            cfg.train_dataloader.dataset.statistic_name]
        self.mean = np.asarray(self.stats['action']['mean'], dtype=np.float32)
        self.std = np.asarray(self.stats['action']['std'], dtype=np.float32)

        from fluxvla.engines.utils.builder import build_vla_from_cfg
        from fluxvla.engines.utils.builder import build_transform_from_cfg

        self.model = build_vla_from_cfg(cfg.model)
        self._load(checkpoint)
        self.model.to(self.device).eval()

        tokenizer = cfg.runner.tokenizer
        self.transforms = [
            build_transform_from_cfg(
                dict(type='NormalizeStatesAndActions', action_dim=None,
                     state_dim=None, state_key='proprio', action_key='action',
                     norm_type='mean_std', output_dtype='float32')),
            build_transform_from_cfg(
                dict(type='PreparePromptWithState',
                     lowercase_task_description=False, add_action_prefix=True)),
            build_transform_from_cfg(
                dict(type='ProcessPrompts', max_len=200, tokenizer=tokenizer)),
            build_transform_from_cfg(
                dict(type='PadStatesAndActions', model_action_dim=64)),
            build_transform_from_cfg(
                dict(type='ResizeImages', height=224, width=224)),
            build_transform_from_cfg(dict(type='SimpleNormalizeImages')),
        ]
        self.lock = threading.Lock()
        self.origin = None
        self.prompt = None

    def _load(self, checkpoint):
        from safetensors.torch import load_file
        state = load_file(checkpoint, device='cpu')
        if any(k.startswith('paligemma_with_expert.') for k in state):
            # Upstream pi05_base layout: let the model apply its name_mapping
            # (and the partial action-projection copy) instead of loading raw.
            print('[server] upstream checkpoint layout, using from_pretrained')
            self.model.pretrained_name_or_path = checkpoint
            self.model.from_pretrained()
            return
        cleaned = {}
        for key, value in state.items():
            for prefix in ('module.', '_orig_mod.', 'model.'):
                if key.startswith(prefix):
                    key = key[len(prefix):]
            cleaned[key] = value
        missing, unexpected = self.model.load_state_dict(cleaned, strict=False)
        missing = [k for k in missing if 'optimizer' not in k]
        print(f'[server] loaded {len(cleaned)} tensors; missing={len(missing)} '
              f'unexpected={len(unexpected)}')
        if missing[:3]:
            print('[server] first missing:', missing[:3])
        if unexpected[:3]:
            print('[server] first unexpected:', unexpected[:3])

    # -- episode origin ---------------------------------------------------
    def _origin_for(self, state, prompt, seed):
        reset = (self.origin is None or prompt != self.prompt
                 or seed != getattr(self, 'seed', None))
        if not reset:
            jump = np.linalg.norm(np.asarray(state[:3]) - self._last_pos)
            reset = jump > 0.5
        if reset:
            self.origin = np.asarray(state[:6], dtype=np.float64)
            self.prompt = prompt
            self.seed = seed
        self._last_pos = np.asarray(state[:3], dtype=np.float64)
        return self.origin

    # -- one request ------------------------------------------------------
    def act(self, state, images, prompt, seed):
        torch = self.torch
        state = np.asarray(state, dtype=np.float32).reshape(STATE_DIM)
        origin = self._origin_for(state, prompt, seed)
        rel = to_local(state, origin).astype(np.float32)[None]

        sample = {
            'states': rel[0],
            'actions': np.zeros((self.horizon, STATE_DIM), dtype=np.float32),
            'action_masks': np.ones((self.horizon, STATE_DIM),
                                    dtype=np.float32),
            'images': [np.asarray(images[k], dtype=np.uint8)
                       for k in CAMERA_KEYS],
            'img_masks': np.ones(len(CAMERA_KEYS), dtype=bool),
            'task_description': prompt,
            'timestamp': np.asarray(0.0, dtype=np.float64),
            'stats': self.stats,
            'info': {},
        }
        for transform in self.transforms:
            sample = transform(sample)

        batch = {
            'images': torch.from_numpy(np.asarray(sample['images'])).unsqueeze(0),
            'states': torch.from_numpy(np.asarray(sample['states'])).unsqueeze(0),
            'lang_tokens': torch.from_numpy(np.asarray(sample['lang_tokens'])).unsqueeze(0),
            'lang_masks': torch.from_numpy(np.asarray(sample['lang_masks'])).unsqueeze(0),
            'img_masks': torch.ones((1, len(CAMERA_KEYS)), dtype=torch.bool),
        }
        batch = {k: v.to(self.device) for k, v in batch.items()}
        with self.lock, torch.no_grad():
            with torch.autocast('cuda', dtype=torch.bfloat16):
                actions = self.model.predict_action(**batch)
        actions = actions.float().cpu().numpy()[0][:self.horizon]
        actions = actions[:, :STATE_DIM]
        actions = actions * self.std + self.mean          # denormalise
        actions = to_world(actions, origin).astype(np.float32)
        return actions


# ------------------------------------------------------------------ http
def decode_request(body):
    data = np.load(io.BytesIO(body), allow_pickle=True)
    payload = {k: data[k] for k in data.files}
    state = payload.get('state')
    if state is None:
        raise ValueError('request has no state array')
    prompt = payload.get('prompt')
    if prompt is None:
        raise ValueError('request has no prompt')
    if isinstance(prompt, np.ndarray):
        prompt = str(prompt.reshape(-1)[0])
    seed = int(np.asarray(payload.get('seed', 0)).reshape(-1)[0])
    images = {}
    for key in CAMERA_KEYS:
        frame = payload.get(key)
        if frame is None:
            frame = payload.get('base' if key == 'front' else key)
        if frame is None:
            raise ValueError(f'request has no {key} image')
        frame = np.asarray(frame)
        if frame.shape[0] == 3 and frame.ndim == 3 and frame.shape[-1] != 3:
            frame = np.transpose(frame, (1, 2, 0))
        images[key] = frame.astype(np.uint8)
    return state, images, prompt, seed


def serve(policy, host, port, metadata_path=None):
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    metadata = {}
    if metadata_path:
        with open(metadata_path) as f:
            metadata = json.load(f)

    class Handler(BaseHTTPRequestHandler):

        def log_message(self, fmt, *args):
            pass

        def _send(self, payload, code=200):
            body = json.dumps(payload).encode()
            self.send_response(code)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            self._send({'name': 'fluxvla-handson52', 'state_dim': STATE_DIM,
                        'action_dim': STATE_DIM, 'metadata': metadata})

        def do_POST(self):
            try:
                length = int(self.headers.get('Content-Length', '0'))
                body = self.rfile.read(length)
                state, images, prompt, seed = decode_request(body)
                actions = policy.act(state, images, prompt, seed)
                self._send({'actions': actions.tolist()})
            except Exception as error:  # noqa: BLE001
                import traceback
                traceback.print_exc()
                self._send({'error': f'{type(error).__name__}: {error}'}, 500)

    server = ThreadingHTTPServer((host, port), Handler)
    print(f'[server] listening on http://{host}:{port}', flush=True)
    server.serve_forever()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--host', default='0.0.0.0')
    parser.add_argument('--port', type=int, default=8000)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--horizon', type=int, default=30)
    parser.add_argument('--metadata', default=None)
    args = parser.parse_args()

    policy = Policy(args.config, args.checkpoint, device=args.device,
                    horizon=args.horizon)
    serve(policy, args.host, args.port, args.metadata)


if __name__ == '__main__':
    sys.exit(main())
