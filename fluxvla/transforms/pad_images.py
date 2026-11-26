# Copyright 2026 Limx Dynamics
"""Pad a sample to a fixed number of camera views.

The PI0.5 prompt concatenates one token block per view, so every source in a
mixture must emit the same number of views.  Views added here are zero images
with img_masks=False -- the same convention the Parquet pipeline uses through
its num_padding_imgs option.
"""
from __future__ import annotations

import numpy as np

from fluxvla.engines.utils.root import TRANSFORMS


@TRANSFORMS.register_module()
class PadImages:

    def __init__(self, num_views: int = 3, **kwargs) -> None:
        self.num_views = int(num_views)

    def __call__(self, data: dict) -> dict:
        images = list(data.get('images', []))
        masks = list(np.asarray(data.get('img_masks', [True] * len(images))))
        if not images:
            return data
        while len(images) < self.num_views:
            images.append(np.zeros_like(images[0]))
            masks.append(False)
        if len(images) > self.num_views:
            images = images[:self.num_views]
            masks = masks[:self.num_views]
        data['images'] = images
        data['img_masks'] = np.asarray(masks, dtype=bool)
        return data
