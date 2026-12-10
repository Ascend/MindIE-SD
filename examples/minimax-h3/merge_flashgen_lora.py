#!/usr/bin/env python
# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All Rights Reserved.
# MindIE-SD is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Merge a native-layout FlashGen four-step LoRA into H3 transformer shards."""

import argparse
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import tempfile

import torch
from safetensors import safe_open
from safetensors.torch import save_file


LOGGER = logging.getLogger(__name__)
SCHEDULE = [1.0, 0.7, 0.4, 0.15, 0.0]


def file_sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def read_shifts(metadata, task, base_release):
    shifts = {}
    legacy_t2va = task == 't2va' and metadata.get('native_format_version', '1') == '1'
    for kind in ('video', 'audio'):
        key = f'{kind}_shift'
        if key in metadata:
            value = metadata[key]
        else:
            base_shifts = (base_release or {}).get('sigma_shift_scales')
            if not legacy_t2va or not isinstance(base_shifts, dict):
                raise ValueError(f'Missing adapter {key}; only T2VA v1 may inherit base sigma_shift_scales')
            value = base_shifts.get(kind)
            if not isinstance(value, (int, float)) or isinstance(value, bool):
                raise ValueError(f'Base sigma_shift_scales.{kind} must be a finite positive number')
            LOGGER.info('T2VA v1 inherits %s shift from base release', kind)
        try:
            value = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f'{key} must be finite and positive') from exc
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f'{key} must be finite and positive')
        shifts[kind] = value
    return shifts


def read_rank_overrides(metadata):
    try:
        overrides = json.loads(metadata.get('rank_overrides', '{}'))
    except (TypeError, ValueError) as exc:
        raise ValueError('rank_overrides must be a JSON object') from exc
    if not isinstance(overrides, dict) or any(
        name != 'attn.qkv_proj' or not isinstance(rank, int) or isinstance(rank, bool) or rank <= 0
        for name, rank in overrides.items()
    ):
        raise ValueError('rank_overrides supports only attn.qkv_proj with a positive integer rank')
    if overrides and metadata.get('scaling_mode') != 'unit_delta':
        raise ValueError('rank_overrides requires unit_delta scaling')
    return overrides


def read_adapter(path, task, base_release=None):
    pairs = {}
    with safe_open(path, framework='pt', device='cpu') as adapter:
        metadata = adapter.metadata() or {}
        if metadata.get('key_format') != 'minimax-h3-native' or metadata.get('qkv_layout') != 'grouped':
            raise ValueError('Expected native-layout FlashGen LoRA with grouped QKV')
        if task not in metadata.get('tasks', '').split(',') or metadata.get('fc1_layout', 'gate_up') != 'gate_up':
            raise ValueError('Adapter task or FFN layout does not match')
        rank = int(metadata['lora_rank'])
        if rank <= 0:
            raise ValueError('LoRA rank must be positive')
        scale = (
            float(metadata.get('delta_scale', '1'))
            if metadata.get('scaling_mode') == 'unit_delta'
            else float(metadata['lora_alpha']) / rank
        )
        schedule = [float(value) for value in metadata['base_schedule'].split(',')]
        if scale != 1.0 or schedule != SCHEDULE:
            raise ValueError('This example requires merge scale 1 and the FlashGen four-step schedule')
        shifts = read_shifts(metadata, task, base_release)
        overrides = read_rank_overrides(metadata)
        suffixes = {'.lora_A.default.weight': 'a', '.lora_B.default.weight': 'b'}
        for key in adapter.keys():
            suffix = next((value for value in suffixes if key.endswith(value)), None)
            if not key.startswith('transformer.') or suffix is None:
                raise ValueError(f'Unsupported adapter key: {key}')
            name = key[len('transformer.') : -len(suffix)]
            pair = pairs.setdefault(name, {})
            side = suffixes[suffix]
            tensor = adapter.get_tensor(key)
            if side in pair or tensor.ndim != 2 or not tensor.is_floating_point():
                raise ValueError(f'Invalid LoRA tensor: {key}')
            if not torch.isfinite(tensor).all():
                raise ValueError(f'Nonfinite LoRA tensor: {key}')
            pair[side] = tensor.float()
    if not pairs or any(set(pair) != {'a', 'b'} for pair in pairs.values()):
        raise ValueError('Each target must have a complete A/B pair')
    for name, pair in pairs.items():
        target_rank = overrides.get('attn.qkv_proj', rank) if name.endswith('.attn.qkv_proj') else rank
        if pair['a'].shape[0] != target_rank or pair['b'].shape[1] != target_rank:
            raise ValueError(f'Adapter rank mismatch: {name}')
    return metadata, pairs, shifts


def merge_shard(path, output, pairs, expected_keys):
    merged_targets = []
    with safe_open(path, framework='pt', device='cpu') as shard:
        if set(shard.keys()) != expected_keys:
            raise ValueError(f'Checkpoint index and shard keys differ: {path.name}')
        tensors = {}
        for key in shard.keys():
            value = shard.get_tensor(key)
            name = key[: -len('.weight')] if key.endswith('.weight') else None
            if name in pairs:
                pair = pairs[name]
                if not value.is_floating_point() or tuple(value.shape) != (pair['b'].shape[0], pair['a'].shape[1]):
                    raise ValueError(f'Target shape or dtype mismatch: {key}')
                value = value.float().addmm(pair['b'], pair['a']).to(value.dtype)
                if not torch.isfinite(value).all():
                    raise ValueError(f'Nonfinite merged weight: {key}')
                merged_targets.append(name)
            tensors[key] = value
    save_file(tensors, str(output), metadata={'format': 'pt'})
    return merged_targets


def merge(base, adapter, output, task):
    base, adapter, output = base.resolve(), adapter.resolve(), output.absolute()
    if output.exists() or output.is_symlink():
        raise FileExistsError(f'Output already exists: {output}')
    index = json.loads((base / 'transformer/model.safetensors.index.json').read_text(encoding='utf-8'))
    release = json.loads((base / 'model_index.json').read_text(encoding='utf-8'))
    config = base / 'transformer/config.json'
    partition = 'ref2va' if task == 'ref2va' else 'fl2va'
    if release.get('_minimax_h3', {}).get('partition') != partition:
        raise ValueError('Base partition does not match the requested task')
    if not config.is_file():
        raise FileNotFoundError(config)
    metadata, pairs, shifts = read_adapter(adapter, task, release['_minimax_h3'])
    weight_map = index['weight_map']
    if any(name + '.weight' not in weight_map for name in pairs):
        raise ValueError('Adapter contains a target absent from the checkpoint index')
    shard_names = sorted(set(weight_map.values()))
    if not shard_names:
        raise ValueError('Checkpoint index is empty')
    for name in shard_names:
        if Path(name).name != name or not (base / 'transformer' / name).is_file():
            raise ValueError(f'Invalid or missing checkpoint shard: {name}')
    release['_minimax_h3'].update(base_schedule=SCHEDULE, tasks=[task], sigma_shift_scales=shifts)
    output.parent.mkdir(parents=True, exist_ok=True)
    # Publish the directory only after all shards and metadata are complete.
    with tempfile.TemporaryDirectory(prefix='.h3-merge-', dir=output.parent) as temporary:
        staged = Path(temporary) / 'model'
        transformer = staged / 'transformer'
        transformer.mkdir(parents=True)
        targets, hashes = [], {}
        for name in shard_names:
            keys = {key for key, shard in weight_map.items() if shard == name}
            targets.extend(merge_shard(base / 'transformer' / name, transformer / name, pairs, keys))
            hashes[name] = file_sha256(transformer / name)
            LOGGER.info('Merged %s', name)
        if len(targets) != len(pairs) or set(targets) != set(pairs):
            raise ValueError('Not all adapter targets were merged exactly once')
        (transformer / 'config.json').write_bytes(config.read_bytes())
        (transformer / 'model.safetensors.index.json').write_text(json.dumps(index, indent=2) + '\n', encoding='utf-8')
        (staged / 'model_index.json').write_text(json.dumps(release, indent=2) + '\n', encoding='utf-8')
        manifest = {
            'adapter_sha256': file_sha256(adapter),
            'metadata': metadata,
            'task': task,
            'merge_scale': 1.0,
            'sigma_shift_scales': shifts,
            'merged_targets': sorted(targets),
            'shard_sha256': hashes,
        }
        (staged / 'merge-result.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
        if output.exists() or output.is_symlink():
            raise FileExistsError(f'Output appeared during merge: {output}')
        os.rename(staged, output)
    LOGGER.info('Merged %d targets into %s', len(targets), output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', type=Path, required=True, help='Official FL2VA or Ref2VA partition directory')
    parser.add_argument('--adapter', type=Path, required=True, help='Native-layout FlashGen LoRA safetensors')
    parser.add_argument('--output', type=Path, required=True, help='New merged model directory; must not exist')
    parser.add_argument('--task', choices=('t2va', 'fl2va', 'ref2va'), required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
    merge(args.base, args.adapter, args.output, args.task)


if __name__ == '__main__':
    main()
