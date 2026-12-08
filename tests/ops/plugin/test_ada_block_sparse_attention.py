#!/usr/bin/env python
# coding=utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2025-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.
"""On-device accuracy checks for the bitmap and precomputed INT32 kernel variants."""

import json
import math
import os
import unittest

import numpy as np
import torch

from tests.ops.device_support import init_test_device, native_test, require_support
from tests.ops.plugin.adabsa_v2_cases import BLOCK, encode_sparse_tables, reference_attention
from tests.ops.plugin.profile_adabsa_v2 import check_outputs, make_calls, make_case


def make_qkv(keep, query_dtype, value_dtype=torch.float16):
    batch, heads, qblocks, kvblocks = keep.shape
    generator = torch.Generator().manual_seed(10)
    sizes_and_types = ((qblocks, query_dtype), (kvblocks, query_dtype), (kvblocks, value_dtype))
    return tuple(
        torch.randn(batch, heads, blocks * BLOCK, 128, dtype=dtype, generator=generator)
        for blocks, dtype in sizes_and_types
    )


@unittest.skipIf(os.environ.get("MINDIE_TEST_MODE") == "CPU", "Requires the installed NPU operator")
class AdaBsaDeviceCase(unittest.TestCase):
    encoding = "bitmap"

    @classmethod
    def setUpClass(cls):
        cls.device = init_test_device()
        require_support("ada_block_sparse_attention")
        from mindiesd.layers.register_ops import _load_mindie_ops_library

        _load_mindie_ops_library()

    def assert_attention(self, actual, expected, qkv, layout, path, table_dtype, empty=None):
        self.assertEqual(actual.device, self.device)
        self.assertEqual(actual.shape, expected.shape)
        self.assertEqual(actual.dtype, qkv[0].dtype)
        actual = actual.cpu()
        errors = (actual.float() - expected).abs() / expected.abs().clamp_min(1)
        maximum, mean = errors.max().item(), errors.mean().item()
        empty_nonzero = actual[empty].count_nonzero().item() if empty is not None else None
        passed = maximum <= 2**-6 and mean <= 2**-7 and not empty_nonzero
        metrics = {
            "test": self.id(),
            "path": path,
            "layout": layout,
            "qkv_shapes": [list(t.shape) for t in qkv],
            "qkv_dtypes": [str(t.dtype) for t in qkv],
            "table_dtype": str(table_dtype),
            "output_dtype": str(actual.dtype),
            "max_scaled_error": maximum if math.isfinite(maximum) else None,
            "mean_scaled_error": mean if math.isfinite(mean) else None,
            "empty_token_count": empty.sum().item() if empty is not None else 0,
            "nonzero_values_in_empty_rows": empty_nonzero,
            "passed": passed,
        }
        print(json.dumps(metrics, allow_nan=False), flush=True)
        self.assertTrue(passed, metrics)

    def check_tables(
        self,
        keep,
        query_dtype,
        layout,
        *,
        causal=False,
        bitmap_dtype=torch.int8,
        value_dtype=torch.float16,
        encoding=None,
        query_length=None,
        qkv=None,
    ):
        if qkv is None:
            qkv = make_qkv(keep, query_dtype, value_dtype)
        if query_length is not None:
            qkv = (qkv[0][:, :, :query_length].contiguous(), *qkv[1:])
        host_qkv = qkv
        visible_blocks = keep.tril() if causal else keep
        empty = (~visible_blocks.any(dim=-1)).repeat_interleave(BLOCK, dim=-1)[..., : qkv[0].size(2)]
        if layout == "BSND":
            qkv = tuple(x.transpose(1, 2).contiguous() for x in qkv)
            empty = empty.transpose(1, 2)
        qkv = tuple(x.to(self.device) for x in qkv)
        bitmap, indices, counts = encode_sparse_tables(keep)
        counts = counts.to(self.device)
        path = self.encoding if encoding is None else encoding
        table = {"bitmap": bitmap.to(bitmap_dtype), "index": indices}[path]
        actual = torch.ops.mindiesd.ada_block_sparse_attention(
            *qkv,
            sparse_mask=table.to(self.device),
            sparse_count_table=counts,
            input_layout=layout,
            sparse_size=BLOCK,
            num_heads=keep.size(1),
            num_key_value_heads=host_qkv[1].size(1),
            scale_value=qkv[0].size(-1) ** -0.5,
            causal=causal,
        )
        expected = reference_attention(*host_qkv, keep, causal)
        if layout == "BSND":
            expected = expected.transpose(1, 2)
        self.assert_attention(actual, expected, qkv, layout, path, table.dtype, empty)


class SparseTableCasesMixin:
    """Run the same sparse-table cases with each device test class's encoding."""

    def test_fp16_bnsd_sparse_eight_heads_8192(self):
        qkv, keep, bitmap, indices, counts = make_case("sparse", "fp16", seed=10)
        calls = make_calls([self.encoding], self.device, qkv, bitmap, indices, counts)
        # Check the first and last token of every query block in every head.
        rows = [row for start in range(0, qkv[0].size(2), BLOCK) for row in (start, start + BLOCK - 1)]
        check_outputs("sparse", calls, qkv, keep, rows)

    def test_fp16_bnsd_multiple_index_tiles(self):
        # Last active ID is 31 for one head and 30 for the other. Both rows cross
        # the 16-ID inner tile. Include an odd count and a partially used last tile.
        keep = torch.ones(1, 2, 2, 32, dtype=torch.bool)
        keep[:, 0, :, 1:30:2] = False
        keep[:, 1, :, 1:28:2] = False
        keep[:, 1, :, -1] = False
        keep[:, :, 1, 1] = True
        self.check_tables(keep, torch.float16, "BNSD")

    def test_mixed_bnsd_nonconsecutive_ids(self):
        keep = torch.tensor([[[[True, False, True, False], [False, True, False, True]]]])
        self.check_tables(keep, torch.bfloat16, "BNSD")

    def test_fp16_bsnd_causal(self):
        # Each row lists only visible blocks, including its diagonal. The kernel
        # still needs to mask future tokens within that diagonal block.
        keep = torch.ones(1, 2, 4, 4, dtype=torch.bool).tril()
        keep[0, 0, 3, 1] = False
        self.check_tables(keep, torch.float16, "BSND", causal=True, bitmap_dtype=torch.bool)

    def test_mixed_bsnd_head_specific_ids(self):
        keep = torch.tensor([[[[True, False], [True, True]], [[False, True], [True, False]]]])
        self.check_tables(keep, torch.bfloat16, "BSND")

    def test_fp16_bnsd_causal_across_index_tiles(self):
        keep = torch.zeros(1, 1, 17, 17, dtype=torch.bool)
        keep[0, 0, 0, 1] = True  # The only selected block is entirely in the future.
        keep[0, 0, 1, 1:3] = True
        keep[0, 0, 16, :] = True  # The diagonal follows 16 past blocks.
        self.check_tables(keep, torch.float16, "BNSD", causal=True)

    def test_fp16_bsnd_causal_partial_diagonal(self):
        keep = torch.zeros(1, 2, 3, 3, dtype=torch.bool)
        keep[0, 0, 0, 1] = True
        keep[0, 0, 1, 1:] = True
        keep[0, 0, 2, :] = True
        keep[0, 1, 0, 0] = True
        keep[0, 1, 1, ::2] = True
        keep[0, 1, 2, 1] = True
        # Head 0 sees its 65-token diagonal tile; head 1 sees a complete past tile.
        seq = 2 * BLOCK + 65
        qkv = tuple(t[:, :, :seq].contiguous() for t in make_qkv(keep, torch.float16))
        self.check_tables(keep, torch.float16, "BSND", causal=True, qkv=qkv)

    def test_fp16_bsnd_grouped_heads_empty_head_tail(self):
        keep = torch.ones(2, 4, 2, 2, dtype=torch.bool)
        keep[0, 1] = False
        keep[1, 2] = False
        generator = torch.Generator().manual_seed(10)
        query = torch.randn(2, 4, BLOCK + 1, 128, dtype=torch.float16, generator=generator)
        key = torch.randn(2, 2, 2 * BLOCK, 128, dtype=torch.float16, generator=generator)
        value = torch.randn(key.shape, dtype=key.dtype, generator=generator)
        # Distinct per-batch and KV-head means expose cross-head or cross-batch addressing.
        value += torch.arange(1, 5, dtype=value.dtype).reshape(2, 2, 1, 1)
        self.check_tables(keep, torch.float16, "BSND", qkv=(query, key, value))

    def test_bf16_bsnd_grouped_heads_value_range(self):
        keep = torch.ones(2, 4, 2, 2, dtype=torch.bool)
        keep[:, 0, 1] = False
        keep[:, 1, 1, 0] = False
        query = torch.zeros(2, 4, 2 * BLOCK, 128, dtype=torch.bfloat16)
        key = torch.zeros(2, 2, 2 * BLOCK, 128, dtype=torch.bfloat16)
        # Distinguish every (batch, KV head, KV block); FP16 would overflow these values.
        markers = torch.arange(1, 9, dtype=torch.float32).reshape(2, 2, 2, 1) * 131072
        value = markers.to(torch.bfloat16).repeat_interleave(BLOCK, dim=2).expand_as(key).contiguous()
        self.check_tables(keep, torch.bfloat16, "BSND", qkv=(query, key, value))


class TestAdaBsaV2BitmapAccuracy(SparseTableCasesMixin, AdaBsaDeviceCase):
    def test_fp16_bnsd_repeated_bitmap_rows(self):
        qkv, original, *_ = make_case("sparse", "fp16", seed=10)
        # With 20 cube cores, these 26 nonempty Q blocks all run on core 7.
        keep = torch.zeros_like(original)
        keep.flatten(0, 2)[7::20] = original.flatten(0, 2)[7::20]
        bitmap, indices, counts = encode_sparse_tables(keep)
        actual = make_calls(["bitmap"], self.device, qkv, bitmap, indices, counts)["bitmap"]()

        query, key, value = qkv
        expected = torch.zeros_like(query, dtype=torch.float32)
        active = keep.any(dim=-1)
        for head, qblock in active[0].nonzero().tolist():
            rows = slice(qblock * BLOCK, (qblock + 1) * BLOCK)
            h = slice(head, head + 1)
            row_mask = keep[:, h, qblock : qblock + 1]
            expected[:, h, rows] = reference_attention(query[:, h, rows], key[:, h], value[:, h], row_mask, False)
        empty = (~active).repeat_interleave(BLOCK, dim=-1)
        self.assert_attention(actual, expected, qkv, "BNSD", "bitmap", bitmap.dtype, empty)

    def test_fp16_bnsd_all_empty(self):
        keep = torch.zeros(1, 2, 2, 2, dtype=torch.bool)
        self.check_tables(keep, torch.float16, "BNSD")

    def test_fp16_bnsd_empty_one_token_tail(self):
        # Clearing the last token must preserve the nonzero result of each preceding tile.
        keep = torch.ones(2, 3, 2, 2, dtype=torch.bool)
        keep[:, :, 1, :] = False
        self.check_tables(keep, torch.float16, "BNSD", query_length=BLOCK + 1)

    def test_fp16_bsnd_all_empty_tail(self):
        keep = torch.zeros(2, 3, 2, 2, dtype=torch.bool)
        self.check_tables(keep, torch.float16, "BSND", query_length=BLOCK + 65)

    def test_fp16_bnsd_single_active_task(self):
        # One query tile produces a result while the other tile is entirely empty.
        keep = torch.tensor([[[[False, False], [True, True]]]])
        self.check_tables(keep, torch.float16, "BNSD")

    def test_fp16_bnsd_single_query_tile(self):
        # One Q tile attends to both KV blocks; all query rows have work.
        keep = torch.ones(1, 1, 1, 2, dtype=torch.bool)
        self.check_tables(keep, torch.float16, "BNSD")


class TestAdaBsaV2IndexAccuracy(SparseTableCasesMixin, AdaBsaDeviceCase):
    encoding = "index"


class TestAdaBsaV2Accuracy(AdaBsaDeviceCase):
    def test_public_attention_with_estimated_bitmap(self):
        from mindiesd.layers.flash_attn import sparse_attention

        # With two KV blocks, keep_sink and keep_recent retain both endpoints.
        keep = torch.ones(1, 1, 2, 2, dtype=torch.bool)
        qkv = make_qkv(keep, torch.float16)
        expected = reference_attention(*qkv, keep)
        actual = sparse_attention(
            *(x.to(self.device) for x in qkv),
            head_num=1,
            input_layout="BNSD",
            sparse_type="ada_bsa",
            block_size=BLOCK,
            keep_sink=True,
            keep_recent=True,
            sparsity=0.0,
            cdf_threshold=1.0,
        )
        self.assert_attention(actual, expected, qkv, "BNSD", "public_bitmap", torch.int8)


class TestAdaBsaV2Compatibility(AdaBsaDeviceCase):
    def check_legacy_8192_bitmap(self, dtype):
        generator = torch.Generator().manual_seed(10)
        keep = torch.rand(1, 1, 64, 64, generator=generator) > 0.5
        keep[..., 0] = True
        keep[:, :, 1, :] = False
        keep[:, :, -2:, :] = False
        self.assertEqual((~keep.any(dim=-1)).sum().item() * BLOCK, 384)
        self.check_tables(keep, dtype, "BNSD", value_dtype=dtype, encoding="bitmap")

    def test_legacy_8192_all_bf16_bitmap(self):
        self.check_legacy_8192_bitmap(torch.bfloat16)

    def test_legacy_8192_fp16_bitmap(self):
        self.check_legacy_8192_bitmap(torch.float16)

    def check_bsnd_empty_head(self, encoding):
        keep = torch.ones(1, 2, 2, 2, dtype=torch.bool)
        keep[0, 0, 0] = False
        self.check_tables(keep, torch.float16, "BSND", encoding=encoding)

    def test_bsnd_one_head_empty_bitmap(self):
        self.check_bsnd_empty_head("bitmap")

    def test_bsnd_one_head_empty_index(self):
        self.check_bsnd_empty_head("index")


def ada_block_sparse_attention_cpu(query, key, value, smask, causal=False, blocksize=128):
    bs, nq, seq, dim = query.shape
    nkv = key.shape[1]
    gqa = nq // nkv

    output = torch.zeros(bs, nq, seq, dim, dtype=torch.float)
    query = query.float().cpu().numpy()
    key = key.float().cpu().numpy()
    value = value.float().cpu().numpy()
    smask = smask.cpu().numpy()

    for bi in range(bs):
        for ni in range(nq):
            num_blocks = (seq + blocksize - 1) // blocksize  # 向上取整

            for s1 in range(num_blocks):  # 当前 query 所在的 block 索引
                mask_block = smask[bi, ni, s1, :num_blocks]  # bool array

                # 展开为序列级掩码：每个 block 重复 blocksize 次
                mask_seq = np.repeat(mask_block, blocksize)[:seq].astype(bool)  # [seq], bool
                # 提取当前 query 块
                start = s1 * blocksize
                end = min((s1 + 1) * blocksize, seq)
                q = query[bi, ni, start:end]  # [q_len, dim]

                k_head = ni // gqa
                k = key[bi, k_head][mask_seq]  # [k_eff, dim]
                if k.shape[0] == 0:
                    out = np.zeros((end - start, dim), dtype=np.float32)
                else:
                    kt = k.T  # [dim, k_eff]
                    p = q @ kt  # [q_len, k_eff]
                    p = p / np.sqrt(dim)
                    if causal:
                        t = end - start
                        cm = np.triu(np.ones((t, t)), k=1) * (-10000.0)
                        p[:, -t:] += cm

                    p = p - p.max(axis=-1, keepdims=True)
                    exp_p = np.exp(p)
                    exp_sum = exp_p.sum(axis=-1, keepdims=True)
                    attn = exp_p / (exp_sum + 1e-12)  # softmax
                    # 提取对应的 value
                    v = value[bi, k_head][mask_seq]  # [v_eff, dim]

                    # 输出: attn @ V
                    out = attn @ v  # [q_len, dim]

                out_tensor = torch.from_numpy(out)
                output[bi, ni, start:end] = out_tensor

    return output


@native_test("ada_block_sparse_attention")
class TestBsaMindieSd(AdaBsaDeviceCase):
    def test_bsa_mindie_sd_vs_ada_block_sparse_attention_cpu(self):
        """Check the original BF16/8192 bitmap case against its independent NumPy reference."""
        qkv_shape = (1, 1, 8192, 128)
        generator = torch.Generator().manual_seed(10)
        qkv = tuple(torch.randn(qkv_shape, dtype=torch.bfloat16, generator=generator) for _ in range(3))
        blocks = qkv_shape[2] // BLOCK
        keep = torch.rand(1, 1, blocks, blocks, generator=generator) > 0.5
        keep[..., 0] = True
        keep[:, :, 1, :] = False
        keep[:, :, -2:, :] = False
        bitmap = keep.to(torch.int8)
        counts = bitmap.sum(dim=-1, dtype=torch.int32)
        actual = torch.ops.mindiesd.ada_block_sparse_attention(
            query=qkv[0].to(self.device),
            key=qkv[1].to(self.device),
            value=qkv[2].to(self.device),
            sparse_mask=bitmap.to(self.device),
            sparse_count_table=counts.to(self.device),
            input_layout="BNSD",
            sparse_size=BLOCK,
            num_heads=1,
            num_key_value_heads=1,
            scale_value=qkv_shape[-1] ** -0.5,
            causal=False,
        )
        expected = ada_block_sparse_attention_cpu(*qkv, bitmap, blocksize=BLOCK)
        empty = (~keep.any(dim=-1)).repeat_interleave(BLOCK, dim=-1)
        self.assert_attention(actual, expected, qkv, "BNSD", "bitmap", bitmap.dtype, empty)
