# Copyright 2026 Limx Dynamics
"""ParquetDatasetV3 pads action windows the way ParquetDataset does."""

import numpy as np
import pytest

from datasets import Dataset
from fluxvla.datasets import parquet_dataset_v3
from fluxvla.datasets.parquet_dataset_v3 import ParquetDatasetV3

TASKS = {0: 'move', 1: 'empty'}


def _rows(episodes=(0, ) * 5 + (1, ) * 5, task_indices=None):
    count = len(episodes)
    return Dataset.from_dict(
        dict(
            episode_index=list(episodes),
            task_index=task_indices or [0] * count,
            timestamp=list(range(count)),
            action=[[float(i)] for i in range(count)]))


def _v3(supervise=False,
        episodes=(0, ) * 5 + (1, ) * 5,
        task_indices=None,
        **attrs):
    """In-memory rows; sampling and assembly stay real."""
    count = len(episodes)
    dataset = ParquetDatasetV3.__new__(ParquetDatasetV3)
    dataset.dataset = _rows(episodes, task_indices)
    state = dict(
        dataset_cumulative_sizes=np.array([0, count]),
        sample_indices=np.arange(count),
        tasks=[TASKS],
        info=[{}],
        data_root_path=['unused'],
        statistic_name='test',
        transforms=[],
        action_key='action',
        use_delta=False,
        expose_index=False,
        frame_window_size=1,
        frame_sample_stride=1,
        window_start_idx=0,
        action_window_size=3,
        supervise_terminal_padding=supervise)
    state.update(attrs)
    dataset.__dict__.update(state)
    return dataset


@pytest.mark.parametrize('supervise', [False, True])
@pytest.mark.parametrize('index', [3, 8])
def test_v3_terminal_padding_mask(supervise, index):
    # Two episodes of length 5: row 3 pads at the episode boundary, row 8 at
    # the dataset end. With a window of 3 the third step is padding.
    sample = _v3(supervise).__getitem__(index, {'test': {}})
    np.testing.assert_array_equal(sample['actions'],
                                  [[index], [index + 1], [index + 1]])
    np.testing.assert_array_equal(sample['action_masks'],
                                  [1, 1, int(supervise)])


@pytest.mark.parametrize('supervise', [False, True])
def test_v3_padding_after_an_empty_task_stays_masked(supervise):
    # Row 7 is an 'empty' step: the window of row 5 stops there and the
    # padding is not supervised, whatever supervise_terminal_padding says.
    dataset = _v3(supervise, task_indices=[0] * 7 + [1] + [0] * 2)
    sample = dataset.__getitem__(5, {'test': {}})
    np.testing.assert_array_equal(sample['actions'], [[5], [6], [6]])
    np.testing.assert_array_equal(sample['action_masks'], [1, 1, 0])


@pytest.mark.parametrize('supervise', [None, False, True])
def test_v3_constructor_keeps_the_flag(tmp_path, monkeypatch, supervise):
    meta = tmp_path / 'meta'
    meta.mkdir()
    (meta / 'info.json').write_text('{}')
    (meta / 'stats.json').write_text('{}')
    (meta / 'tasks.jsonl').write_text('{"task_index": 0, "task": "move"}\n')
    (meta / 'episodes.jsonl').write_text('{"episode_index": 0}\n')
    # Only the parquet read is replaced; metadata parsing and __init__ run.
    monkeypatch.setattr(parquet_dataset_v3, 'load_dataset',
                        lambda *args, **kwargs: _rows())
    options = {} if supervise is None else dict(
        supervise_terminal_padding=supervise)
    dataset = ParquetDatasetV3(
        str(tmp_path),
        transforms=[],
        action_window_size=3,
        action_key='action',
        window_start_idx=0,
        **options)
    sample = dataset.__getitem__(8, {'private': {}})
    np.testing.assert_array_equal(sample['action_masks'],
                                  [1, 1, int(bool(supervise))])
