# Copyright 2026 Limx Dynamics
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Pi05 RoboDojo VLA + RoboDojo-VLM (subtask) mixed fine-tuning.

VLA stream : LeRobot v3 RoboDojo with the subtask annotations stored
             separately in the episode table (dense_subtask_names /
             start_frames / end_frames). tasks.parquet keeps the original
             35-task vocabulary.
VLM stream : LLaVA-format JSONL produced from the same subtask annotations.

Prepare data (copy it to local disk, do not train from a network mount):
  cp -r /mnt/data/cpfs/users/neri/robodojo/RoboDojo_lerobot_v3 ./datasets/
  cp -r /mnt/data/cpfs/users/neri/robodojo/fluxvla_vlm ./datasets/robodojo_vlm

Environment (all optional; the defaults are repository-relative):
  ROBODOJO_DATA_ROOT   RoboDojo LeRobot v3 root
                       (./datasets/RoboDojo_lerobot_v3)
  ROBODOJO_VLM_ROOT    VLM root that holds annotations.jsonl and images/
                       (./datasets/robodojo_vlm)
  VLM_INDEX_CACHE_DIR  byte-offset index of the VLM JSONL
                       (./datasets/.cache/vlm_robodojo)
  PI05_CHECKPOINT      Pi0.5 base weights (the base recipe's default)
  PI05_TOKENIZER       Pi0.5 tokenizer directory (the base recipe's default)
  MAX_STEPS            optimizer updates; the LR cosine decays over all of
                       them (40000)

Run from repository root:
  NPROC_PER_NODE=8 bash scripts/train.sh \
    configs/pi05/pi05_paligemma_robodojo_llava_mixed_full_finetune.py \
    ./work_dirs/pi05_robodojo_vlm_mixed
"""

import copy
import os

_base_ = './pi05_paligemma_robodojo_full_finetune.py'

_ROBODOJO_ROOT = os.environ.get('ROBODOJO_DATA_ROOT',
                                './datasets/RoboDojo_lerobot_v3')
_ROBODOJO_VLM = os.environ.get('ROBODOJO_VLM_ROOT', './datasets/robodojo_vlm')
_VLM_INDEX_CACHE = os.environ.get('VLM_INDEX_CACHE_DIR',
                                  './datasets/.cache/vlm_robodojo')
_MAX_STEPS = int(os.environ.get('MAX_STEPS', '40000'))

# The base reads LeRobot v2.1 through ParquetDataset. This recipe trains on
# the v3 release, so the one source is rebuilt from the base's own entry with
# ParquetDatasetV3 and the v3 root. A dict merged into the base's list would
# make mmengine raise a TypeError.
_vla_source = copy.deepcopy(dict(_base_.train_dataloader.dataset.datasets[0]))
_vla_source.update(type='ParquetDatasetV3', data_root_path=[_ROBODOJO_ROOT])

train_dataloader = dict(
    per_device_batch_size=1,
    per_device_num_workers=4,
    dataset=dict(datasets=[_vla_source]))

vlm_dataloader = dict(
    per_device_batch_size=1,
    per_device_num_workers=4,
    grad_accumulation_steps=8,
    collator=dict(type='VLMSFTCollator', pad_token_id=0, image_layout='views'),
    dataset=dict(
        type='LLaVAFormatDataset',
        anno_json_path=_ROBODOJO_VLM + '/annotations.jsonl',
        data_root_path=_ROBODOJO_VLM,
        index_cache_dir=_VLM_INDEX_CACHE,
        seed=_base_.runner.seed,
        transforms=[
            dict(type='BuildVLMMessages'),
            dict(
                type='ProcessPaliGemmaVLMSFTInputs',
                image_size=224,
                max_length=1024,
                tokenizer_path=_base_.runner.tokenizer.model_path),
        ]))

# 3 VLA updates : 1 VLM update, grad accumulation 8 for both streams. The LR
# decays over the whole run, so decay_steps follows max_steps.
runner = dict(
    train_task='mixed',
    mixed_training=dict(
        task_schedule=('vla', 'vla', 'vla', 'vlm'),
        sync_each_microbatch=True,
        loss_weights=dict(vla=1.0, vlm=1.0)),
    max_epochs=None,
    max_steps=_MAX_STEPS,
    grad_accumulation_steps=8,
    lr_scheduler=dict(decay_steps=_MAX_STEPS),
    metric=dict(run_dir='work_dirs/pi05_robodojo_vlm_mixed'))

eval = dict(output_dir='work_dirs/pi05_robodojo_vlm_mixed')
