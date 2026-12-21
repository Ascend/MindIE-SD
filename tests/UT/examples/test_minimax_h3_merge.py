# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# http://license.coscl.org.cn/MulanPSL2

"""CPU regression for the standalone H3 offline LoRA merge example."""

import importlib.util
import json
import subprocess
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
import torch
from safetensors.torch import save_file, load_file

ROOT = Path(__file__).resolve().parents[3]
SCRIPT = ROOT / 'examples/minimax-h3/merge_flashgen_lora.py'
spec = importlib.util.spec_from_file_location('h3merge', SCRIPT)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


class MergeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(2)

    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.root)
        self.base = self.root / 'base'
        (self.base / 'transformer').mkdir(parents=True)
        self.out = self.root / 'output'
        self.adapter = self.root / 'lora.safetensors'
        self.w = torch.arange(24, dtype=torch.float32).reshape(6, 4).to(torch.bfloat16) / 16
        self.a = torch.tensor([[1.0, 2.0, 0.0, -1.0], [0.0, 1.0, 2.0, 0.0]])
        self.b = torch.arange(12, dtype=torch.float32).reshape(6, 2) / 32
        self.target = 'blocks.0.attn.qkv_proj'
        self.bias = torch.tensor([1.0, 2.0], dtype=torch.bfloat16)
        self.index = {
            'metadata': {'total_size': 52},
            'weight_map': {self.target + '.weight': 'part1.safetensors', 'other.bias': 'part2.safetensors'},
        }
        (self.base / 'transformer/model.safetensors.index.json').write_text(json.dumps(self.index))
        (self.base / 'transformer/config.json').write_text('{"hidden_size":4}')
        self.release = {
            '_minimax_h3': {
                'partition': 'fl2va',
                'tasks': ['t2va', 'fl2va'],
                'sigma_shift_scales': {'video': 12, 'audio': 3},
            },
            'preserve_me': True,
        }
        self.write_release()
        save_file({self.target + '.weight': self.w}, str(self.base / 'transformer/part1.safetensors'))
        save_file({'other.bias': self.bias}, str(self.base / 'transformer/part2.safetensors'))
        self.meta = {
            'key_format': 'minimax-h3-native',
            'qkv_layout': 'grouped',
            'tasks': 't2va,fl2va,ref2va',
            'fc1_layout': 'gate_up',
            'lora_rank': '2',
            'scaling_mode': 'unit_delta',
            'delta_scale': '1',
            'base_schedule': '1,0.7,0.4,0.15,0',
            'video_shift': '12',
            'audio_shift': '3',
        }
        self.tensors = {
            'transformer.' + self.target + '.lora_A.default.weight': self.a,
            'transformer.' + self.target + '.lora_B.default.weight': self.b,
        }
        self.write_adapter()

    def write_release(self):
        (self.base / 'model_index.json').write_text(json.dumps(self.release))

    def write_adapter(self):
        save_file(self.tensors, str(self.adapter), metadata=self.meta)

    def native_fixture(self, task):
        """Use published metadata/ranks with small input and output dimensions."""
        self.meta = {
            'key_format': 'minimax-h3-native',
            'qkv_layout': 'grouped',
            'tasks': task,
            'base_schedule': '1,0.7,0.4,0.15,0',
        }
        targets = {self.target: 64}
        if task == 't2va':
            self.meta.update(lora_rank='64', lora_alpha='64')
        else:
            self.meta.update(
                native_format_version='2',
                partition='ref2va',
                target_profile='h3_ref2va_208_v1',
                fc1_layout='gate_up',
                lora_rank='128',
                rank_overrides='{"attn.qkv_proj":384}',
                scaling_mode='unit_delta',
                delta_scale='1.0',
                sampler='euler',
                video_shift='12',
                audio_shift='3',
            )
            targets = {self.target: 384, 'blocks.0.mlp.fc1': 128, 'token_refiner.blocks.0.attn.qkv_proj': 384}
        self.tensors, weights = {}, {}
        for target, rank in targets.items():
            self.tensors[f'transformer.{target}.lora_A.default.weight'] = (
                torch.arange(rank * 4).reshape(rank, 4) / (rank * 8)
            ).to(torch.bfloat16)
            self.tensors[f'transformer.{target}.lora_B.default.weight'] = (
                torch.arange(6 * rank).reshape(6, rank) / (rank * 16)
            ).to(torch.bfloat16)
            weights[target + '.weight'] = self.w.clone()
            self.index['weight_map'][target + '.weight'] = 'part1.safetensors'
        self.a = self.tensors[f'transformer.{self.target}.lora_A.default.weight']
        self.b = self.tensors[f'transformer.{self.target}.lora_B.default.weight']
        self.index['metadata']['total_size'] = sum(t.numel() * t.element_size() for t in weights.values()) + 4
        save_file(weights, str(self.base / 'transformer/part1.safetensors'))
        (self.base / 'transformer/model.safetensors.index.json').write_text(json.dumps(self.index))
        self.write_adapter()

    def check_success(self, task, shifts=None):
        if task == 'ref2va':
            self.release['_minimax_h3']['partition'] = 'ref2va'
            self.write_release()
        before = m.file_sha256(self.base / 'transformer/part1.safetensors')
        m.merge(self.base, self.adapter, self.out, task)
        actual = load_file(str(self.out / 'transformer/part1.safetensors'))[self.target + '.weight']
        expected = (self.w.double() + self.b.double() @ self.a.double()).to(torch.bfloat16)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        self.assertEqual(actual.dtype, torch.bfloat16)
        torch.testing.assert_close(load_file(str(self.out / 'transformer/part2.safetensors'))['other.bias'], self.bias)
        self.assertEqual(before, m.file_sha256(self.base / 'transformer/part1.safetensors'))
        release = json.loads((self.out / 'model_index.json').read_text())
        self.assertTrue(release['preserve_me'])
        self.assertEqual(release['_minimax_h3']['tasks'], [task])
        self.assertEqual(release['_minimax_h3']['base_schedule'], [1, 0.7, 0.4, 0.15, 0])
        self.assertEqual(release['_minimax_h3']['sigma_shift_scales'], shifts or {'video': 12, 'audio': 3})
        self.assertEqual(json.loads((self.out / 'transformer/model.safetensors.index.json').read_text()), self.index)
        manifest = json.loads((self.out / 'merge-result.json').read_text())
        self.assertEqual(manifest['adapter_sha256'], m.file_sha256(self.adapter))
        self.assertEqual(manifest['sigma_shift_scales'], release['_minimax_h3']['sigma_shift_scales'])
        for name, digest in manifest['shard_sha256'].items():
            self.assertEqual(digest, m.file_sha256(self.out / 'transformer' / name))
        for target in manifest['merged_targets']:
            a = self.tensors[f'transformer.{target}.lora_A.default.weight'].double()
            b = self.tensors[f'transformer.{target}.lora_B.default.weight'].double()
            expected = (self.w.double() + b @ a).to(torch.bfloat16)
            actual = load_file(str(self.out / 'transformer/part1.safetensors'))[target + '.weight']
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def rejected(self, task='fl2va'):
        with self.assertRaises((ValueError, KeyError, FileExistsError)):
            m.merge(self.base, self.adapter, self.out, task)
        self.assertFalse(self.out.exists())
        self.assertFalse(list(self.root.glob('.h3-merge-*')))

    def test_fl2va(self):
        self.check_success('fl2va')

    def test_t2va(self):
        self.check_success('t2va')

    def test_ref2va(self):
        self.check_success('ref2va')

    def test_t2va_v1_base_shifts(self):
        self.native_fixture('t2va')
        self.check_success('t2va')

    def test_t2va_v1_preserves_declared_shift(self):
        self.native_fixture('t2va')
        self.meta['video_shift'] = '12'
        self.release['_minimax_h3']['sigma_shift_scales']['video'] = 9
        self.write_release()
        self.write_adapter()
        self.check_success('t2va')

    def test_t2va_v1_nondefault_base_shifts(self):
        self.native_fixture('t2va')
        shifts = {'video': 8.5, 'audio': 2.5}
        self.release['_minimax_h3']['sigma_shift_scales'] = shifts
        self.write_release()
        self.check_success('t2va', shifts)

    def test_t2va_v1_invalid_base_shift(self):
        self.native_fixture('t2va')
        for shifts in (None, {}, {'video': 12}, {'video': 12, 'audio': None}):
            with self.subTest(shifts=shifts):
                self.release['_minimax_h3']['sigma_shift_scales'] = shifts
                self.write_release()
                self.rejected('t2va')
        for value in (0, -1, float('nan'), float('inf'), True, '3'):
            with self.subTest(value=value):
                self.release['_minimax_h3']['sigma_shift_scales'] = {'video': 12, 'audio': value}
                self.write_release()
                self.rejected('t2va')

    def test_v2_missing_shift_does_not_use_base(self):
        self.meta['native_format_version'] = '2'
        del self.meta['audio_shift']
        self.write_adapter()
        self.rejected()

    def test_invalid_declared_shift(self):
        self.native_fixture('t2va')
        for value in ('nan', 'inf', '0', '-1', 'invalid'):
            with self.subTest(value=value):
                self.meta['audio_shift'] = value
                self.write_adapter()
                self.rejected('t2va')

    def test_ref2va_v2_rank_overrides(self):
        self.native_fixture('ref2va')
        self.check_success('ref2va')

    def test_invalid_rank_overrides(self):
        for raw in (
            'invalid',
            '[]',
            'null',
            '{"unknown":384}',
            '{"attn.qkv_proj":0}',
            '{"attn.qkv_proj":-1}',
            '{"attn.qkv_proj":true}',
            '{"attn.qkv_proj":"384"}',
        ):
            with self.subTest(raw=raw):
                self.meta['rank_overrides'] = raw
                self.write_adapter()
                with self.assertRaises(ValueError):
                    m.read_adapter(self.adapter, 'fl2va')

    def test_ref2va_v2_wrong_qkv_override(self):
        self.native_fixture('ref2va')
        self.meta['rank_overrides'] = '{"attn.qkv_proj":128}'
        self.write_adapter()
        with self.assertRaisesRegex(ValueError, 'rank mismatch'):
            m.read_adapter(self.adapter, 'ref2va')

    def test_ref2va_v2_other_layers_keep_base_rank(self):
        self.native_fixture('ref2va')
        key = 'transformer.blocks.0.mlp.fc1.lora_A.default.weight'
        self.tensors[key] = torch.zeros(384, 4)
        self.write_adapter()
        with self.assertRaisesRegex(ValueError, 'rank mismatch'):
            m.read_adapter(self.adapter, 'ref2va')

    def test_ref2va_v2_wrong_qkv_b_rank(self):
        self.native_fixture('ref2va')
        key = f'transformer.{self.target}.lora_B.default.weight'
        self.tensors[key] = torch.zeros(6, 128)
        self.write_adapter()
        with self.assertRaisesRegex(ValueError, 'rank mismatch'):
            m.read_adapter(self.adapter, 'ref2va')

    def test_rank_overrides_require_unit_delta(self):
        self.native_fixture('ref2va')
        del self.meta['scaling_mode']
        self.meta['lora_alpha'] = '128'
        self.write_adapter()
        with self.assertRaisesRegex(ValueError, 'unit_delta'):
            m.read_adapter(self.adapter, 'ref2va')

    def test_wrong_task(self):
        self.meta['tasks'] = 'ref2va'
        self.write_adapter()
        self.rejected()

    def test_wrong_layout(self):
        self.meta['qkv_layout'] = 'contiguous'
        self.write_adapter()
        self.rejected()

    def test_bad_scale(self):
        self.meta['delta_scale'] = '2'
        self.write_adapter()
        self.rejected()

    def test_bad_rank(self):
        self.meta['lora_rank'] = '4'
        self.write_adapter()
        self.rejected()

    def test_missing_pair(self):
        self.tensors.pop(next(k for k in self.tensors if '.lora_B.' in k))
        self.write_adapter()
        self.rejected()

    def test_nonfinite(self):
        self.a[0, 0] = float('nan')
        self.write_adapter()
        self.rejected()

    def test_bad_target_shape_atomic(self):
        self.tensors[next(k for k in self.tensors if '.lora_B.' in k)] = torch.ones(5, 2)
        self.write_adapter()
        self.rejected()

    def test_bad_schedule(self):
        self.meta['base_schedule'] = '1,0.5,0'
        self.write_adapter()
        self.rejected()

    def test_missing_shift(self):
        del self.meta['audio_shift']
        self.write_adapter()
        self.rejected()

    def test_existing_output(self):
        self.out.mkdir()
        sentinel = self.out / 'keep'
        sentinel.write_text('unchanged')
        with self.assertRaises(FileExistsError):
            m.merge(self.base, self.adapter, self.out, 'fl2va')
        self.assertEqual(sentinel.read_text(), 'unchanged')

    def test_cli(self):
        help_run = subprocess.run([sys.executable, str(SCRIPT), '--help'], capture_output=True, text=True, check=False)
        self.assertEqual(help_run.returncode, 0, help_run.stderr)
        run = subprocess.run(
            [
                sys.executable,
                str(SCRIPT),
                '--base',
                str(self.base),
                '--adapter',
                str(self.adapter),
                '--output',
                str(self.out),
                '--task',
                'fl2va',
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertTrue((self.out / 'merge-result.json').is_file())


if __name__ == '__main__':
    unittest.main()
