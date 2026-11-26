# Copyright 2026 Limx Dynamics
"""Drop (zero) the robot state for a fraction of samples.

Used for the "state-free VLA" ablation: the policy must act from images and
language only.  The transform is meant to run *after*
NormalizeStatesAndActions, so the zero vector corresponds to the training mean
in normalised space (an unambiguous "unknown" marker) instead of a valid pose.

Config:
    dict(type='DropState', prob=0.25)
"""
from __future__ import annotations

import numpy as np

from fluxvla.engines.utils.root import TRANSFORMS


@TRANSFORMS.register_module()
class DropState:

    def __init__(self, prob: float = 0.0, state_key: str = 'states',
                 seed: int = 0, **kwargs) -> None:
        if not 0.0 <= float(prob) <= 1.0:
            raise ValueError('DropState.prob must be within [0, 1].')
        self.prob = float(prob)
        self.state_key = state_key
        self.rng = np.random.default_rng(int(seed))

    def __call__(self, data: dict) -> dict:
        if self.prob <= 0.0 or self.state_key not in data:
            return data
        if self.rng.random() < self.prob:
            states = np.asarray(data[self.state_key])
            data[self.state_key] = np.zeros_like(states)
            data['state_dropped'] = np.array([1.0], dtype=np.float32)
        else:
            data['state_dropped'] = np.array([0.0], dtype=np.float32)
        return data
