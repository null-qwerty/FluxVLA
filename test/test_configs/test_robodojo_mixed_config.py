# Copyright 2026 Limx Dynamics
"""The RoboDojo VLA+VLM mixed baseline loads against this repo's base."""

import inspect
from collections.abc import Mapping
from pathlib import Path

import pytest
from mmengine import Config

from fluxvla.datasets.parquet_dataset_v3 import ParquetDatasetV3
from fluxvla.engines.utils.builder import build_lr_scheduler_from_cfg

ROOT = Path(__file__).resolve().parents[2]
MIXED = 'pi05/pi05_paligemma_robodojo_llava_mixed_full_finetune.py'
SCHEDULE = ('vla', 'vla', 'vla', 'vlm')


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for key in ('ROBODOJO_DATA_ROOT', 'ROBODOJO_VLM_ROOT',
                'VLM_INDEX_CACHE_DIR', 'PI05_CHECKPOINT', 'PI05_TOKENIZER',
                'MAX_STEPS'):
        monkeypatch.delenv(key, raising=False)


def load(name):
    # This interpreter may freeze the os module, which makes mmengine's
    # lazy-import sniffing treat "import os" as a third-party import. The
    # explicit flag parses the same files with the non-lazy parser.
    return Config.fromfile(ROOT / 'configs' / name, lazy_import=False)


def assert_relative_paths(value, key='config'):
    if isinstance(value, Mapping):
        for name, item in value.items():
            assert_relative_paths(item, '%s.%s' % (key, name))
    elif isinstance(value, (tuple, list)):
        for index, item in enumerate(value):
            assert_relative_paths(item, '%s[%d]' % (key, index))
    elif isinstance(value, str):
        assert not Path(value).is_absolute(), '%s: %s' % (key, value)
        assert not value.startswith('~/'), '%s: %s' % (key, value)


def walk(node, keys):
    """Yield every string stored under one of ``keys`` at any depth."""
    if isinstance(node, dict):
        for key, value in node.items():
            if key in keys and isinstance(value, str):
                yield value
            yield from walk(value, keys)
    elif isinstance(node, (list, tuple)):
        for value in node:
            yield from walk(value, keys)


def test_mixed_config_loads_against_this_repos_base():
    cfg = load(MIXED)
    (source, ) = cfg.train_dataloader.dataset.datasets
    assert source.type == 'ParquetDatasetV3'
    assert list(source.data_root_path) == ['./datasets/RoboDojo_lerobot_v3']
    assert source.supervise_terminal_padding is True
    accepted = set(inspect.signature(ParquetDatasetV3.__init__).parameters)
    assert set(source) - {'type'} <= accepted
    assert cfg.runner.train_task == 'mixed'
    assert tuple(cfg.runner.mixed_training.task_schedule) == SCHEDULE
    assert cfg.vlm_dataloader.dataset.type == 'LLaVAFormatDataset'


def test_vlm_stream_and_batches_keep_the_source_numbers():
    cfg = load(MIXED)
    assert cfg.train_dataloader.per_device_batch_size == 1
    assert cfg.vlm_dataloader.per_device_batch_size == 1
    assert cfg.vlm_dataloader.grad_accumulation_steps == 8
    assert cfg.runner.grad_accumulation_steps == 8
    dataset = cfg.vlm_dataloader.dataset
    root = './datasets/robodojo_vlm'
    assert dataset.anno_json_path == root + '/annotations.jsonl'
    assert dataset.data_root_path == root
    assert dataset.index_cache_dir == './datasets/.cache/vlm_robodojo'


def test_env_reaches_both_data_roots_and_the_vlm_index_cache(monkeypatch):
    monkeypatch.setenv('ROBODOJO_DATA_ROOT', '/x/vla')
    monkeypatch.setenv('ROBODOJO_VLM_ROOT', '/x/vlm')
    monkeypatch.setenv('VLM_INDEX_CACHE_DIR', '/x/index')
    cfg = load(MIXED)
    (source, ) = cfg.train_dataloader.dataset.datasets
    assert list(source.data_root_path) == ['/x/vla']
    dataset = cfg.vlm_dataloader.dataset
    assert dataset.anno_json_path == '/x/vlm/annotations.jsonl'
    assert dataset.data_root_path == '/x/vlm'
    assert dataset.index_cache_dir == '/x/index'


def test_env_reaches_every_checkpoint_and_tokenizer_path(monkeypatch):
    monkeypatch.setenv('PI05_CHECKPOINT', '/x/m.safetensors')
    monkeypatch.setenv('PI05_TOKENIZER', '/x/tok')
    cfg = load(MIXED)
    assert cfg.model.pretrained_name_or_path == '/x/m.safetensors'
    paths = set(walk(cfg.to_dict(), {'model_path', 'tokenizer_path'}))
    assert paths == {'/x/tok'}


def test_default_paths_are_relative():
    # The inherited themis.robodojo_root is an existing absolute path, so
    # the check covers the sections this recipe trains with.
    cfg = load(MIXED).to_dict()
    sections = ('model', 'train_dataloader', 'vlm_dataloader', 'runner')
    assert_relative_paths({key: cfg[key] for key in sections})


def test_lr_scheduler_is_registered_and_follows_max_steps(monkeypatch):
    runner = load(MIXED).runner
    assert runner.max_steps == runner.lr_scheduler.decay_steps == 40000
    monkeypatch.setenv('MAX_STEPS', '30000')
    runner = load(MIXED).runner
    policy = build_lr_scheduler_from_cfg(runner.lr_scheduler.to_dict())
    assert (runner.max_steps, policy.decay_steps,
            policy.schedule_style) == (30000, 30000, 'openpi')
