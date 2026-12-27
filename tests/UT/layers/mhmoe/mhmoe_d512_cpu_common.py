#!/usr/bin/env python
# coding=utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All Rights Reserved.
# MindIE-SD is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Fake-tensor positive and negative test suites for Ascend 950 MH-MoE d512 profiles."""

from __future__ import annotations

import torch

from tests.UT.layers.mhmoe.mhmoe_ref_common import (
    D512_EXPERT,
    D512_HEAD,
    D512_HIDDEN_SHARED,
    D512_INTER_SHARED,
    D512_K_EXP_FP4,
    D512_K_EXP_FP8,
    D512_K_EXP_SCALE,
    D512_K_HEAD_FP4,
    D512_K_HEAD_FP8,
    D512_K_HEAD_SCALE,
    D512_K_SH_SCALE,
    D512_TOP_K,
    D_EXPERT,
    D_HEAD,
    D_HIDDEN_SHARED,
    D_INTER_SHARED,
    K_EXP_SCALE,
    K_HEAD_FP4,
    K_SH_SCALE,
)


def make_mixed_d512_fake_tensor_suite() -> dict[str, torch.Tensor]:
    fwgq = torch.empty((8, D512_EXPERT, D512_K_HEAD_FP4), dtype=torch.uint8)
    fwgs = torch.empty((8, D512_EXPERT, D512_K_HEAD_SCALE), dtype=torch.uint8)
    fwuq = torch.empty((8, D512_EXPERT, D512_K_HEAD_FP4), dtype=torch.uint8)
    fwus = torch.empty((8, D512_EXPERT, D512_K_HEAD_SCALE), dtype=torch.uint8)
    fwdq = torch.empty((8, D512_HEAD, D512_K_EXP_FP4), dtype=torch.uint8)
    fwds = torch.empty((8, D512_HEAD, D512_K_EXP_SCALE), dtype=torch.uint8)
    return {
        "fx": torch.empty((8, 2, D512_HEAD), dtype=torch.bfloat16),
        "fp": torch.empty((2, 8, D512_TOP_K), dtype=torch.float32),
        "fi": torch.empty((2, 8, D512_TOP_K), dtype=torch.int32),
        "fwgq": fwgq,
        "fwgs": fwgs,
        "fwuq": fwuq,
        "fwus": fwus,
        "fwdq": fwdq,
        "fwds": fwds,
        "fwgq4": fwgq.view(2, 4, D512_EXPERT, D512_K_HEAD_FP4),
        "fwgs4": fwgs.view(2, 4, D512_EXPERT, D512_K_HEAD_SCALE),
        "fwuq4": fwuq.view(2, 4, D512_EXPERT, D512_K_HEAD_FP4),
        "fwus4": fwus.view(2, 4, D512_EXPERT, D512_K_HEAD_SCALE),
        "fwdq4": fwdq.view(2, 4, D512_HEAD, D512_K_EXP_FP4),
        "fwds4": fwds.view(2, 4, D512_HEAD, D512_K_EXP_SCALE),
        "fxsh": torch.empty((6, D512_HIDDEN_SHARED), dtype=torch.bfloat16),
        "fxsh0": torch.empty((0, D512_HIDDEN_SHARED), dtype=torch.bfloat16),
        "fwsh1q_1": torch.empty((1, 2 * D512_INTER_SHARED, D512_HIDDEN_SHARED), dtype=torch.uint8),
        "fwsh1s_1": torch.empty((1, 2 * D512_INTER_SHARED, D512_K_SH_SCALE), dtype=torch.uint8),
        "fwsh2q_1": torch.empty((1, D512_HIDDEN_SHARED, D512_INTER_SHARED), dtype=torch.uint8),
        "fwsh2s_1": torch.empty((1, D512_HIDDEN_SHARED, D512_K_EXP_SCALE), dtype=torch.uint8),
        "fx2": torch.empty((8, D512_HEAD), dtype=torch.bfloat16),
        "fp2": torch.empty((8, D512_TOP_K), dtype=torch.float32),
        "fi2": torch.empty((8, D512_TOP_K), dtype=torch.int32),
    }


def build_mixed_d512_fake_tensor_negative_cases(
    fx: torch.Tensor,
    fp: torch.Tensor,
    fi: torch.Tensor,
    fwgq: torch.Tensor,
    fwgs: torch.Tensor,
    fwuq: torch.Tensor,
    fwus: torch.Tensor,
    fwdq: torch.Tensor,
    fwds: torch.Tensor,
    fxsh: torch.Tensor,
    fwsh1q_1: torch.Tensor,
    fwsh1s_1: torch.Tensor,
    fwsh2q_1: torch.Tensor,
    fwsh2s_1: torch.Tensor,
) -> list[tuple]:
    fwsh1q_2 = torch.empty((2, 2 * D512_INTER_SHARED, D512_HIDDEN_SHARED), dtype=torch.uint8)
    fwsh1s_2 = torch.empty((2, 2 * D512_INTER_SHARED, D512_K_SH_SCALE), dtype=torch.uint8)
    fwsh2q_2 = torch.empty((2, D512_HIDDEN_SHARED, D512_INTER_SHARED), dtype=torch.uint8)
    fwsh2s_2 = torch.empty((2, D512_HIDDEN_SHARED, D512_K_EXP_SCALE), dtype=torch.uint8)
    base = (
        fx,
        fp,
        fi,
        4,
        fwgq,
        fwgs,
        fwuq,
        fwus,
        fwdq,
        fwds,
        fxsh,
        fwsh1q_2,
        fwsh1s_2,
        fwsh2q_2,
        fwsh2s_2,
        [6],
        28,
    )

    def _rep(pos: int, val):
        lst = list(base)
        lst[pos] = val
        return tuple(lst)

    return [
        # Unsupported d_head
        _rep(0, torch.empty((8, 2, 384), dtype=torch.bfloat16)),
        # Wrong top_k (6 instead of 8)
        _rep(2, torch.empty((2, 8, 6), dtype=torch.int32)),
        _rep(1, torch.empty((2, 8, 6), dtype=torch.float32)),
        # Cross-profile mismatch: d512 x with d256 weights or d256 x_shared
        _rep(4, torch.empty((8, D_EXPERT, K_HEAD_FP4), dtype=torch.uint8)),
        _rep(10, torch.empty((6, D_HIDDEN_SHARED), dtype=torch.bfloat16)),
        _rep(11, torch.empty((2, 2 * D_INTER_SHARED, D_HIDDEN_SHARED), dtype=torch.uint8)),
        _rep(12, torch.empty((2, 2 * D512_INTER_SHARED, K_SH_SCALE), dtype=torch.uint8)),
        _rep(13, torch.empty((2, D512_HIDDEN_SHARED, D_INTER_SHARED), dtype=torch.uint8)),
        _rep(14, torch.empty((2, D512_HIDDEN_SHARED, K_EXP_SCALE), dtype=torch.uint8)),
        # Extreme shared_group_sizes that would overflow int64 if summed naively
        (
            *base[:10],
            torch.empty((1, D512_HIDDEN_SHARED), dtype=torch.bfloat16),
            torch.empty((4, 2 * D512_INTER_SHARED, D512_HIDDEN_SHARED), dtype=torch.uint8),
            torch.empty((4, 2 * D512_INTER_SHARED, D512_K_SH_SCALE), dtype=torch.uint8),
            torch.empty((4, D512_HIDDEN_SHARED, D512_INTER_SHARED), dtype=torch.uint8),
            torch.empty((4, D512_HIDDEN_SHARED, D512_K_EXP_SCALE), dtype=torch.uint8),
            [(1 << 63) - 1, (1 << 63) - 1, 3],
            28,
        ),
        # x_flat int32 row-start offset boundary exceeded: (2,097,153 * 2 - 1) * 512 > INT32_MAX
        (
            torch.empty((2_097_153, 2, D512_HEAD), dtype=torch.bfloat16),
            torch.empty((2, 2_097_153, D512_TOP_K), dtype=torch.float32),
            torch.empty((2, 2_097_153, D512_TOP_K), dtype=torch.int32),
            *base[3:10],
            None,
            None,
            None,
            None,
            None,
            None,
            28,
        ),
        # M_max = 97 > 96 at G=28 (still below x_shared int32 limit 349,525)
        (
            *base[:10],
            torch.empty(((28 * 96 + 1) * 128, D512_HIDDEN_SHARED), dtype=torch.bfloat16),
            fwsh1q_1,
            fwsh1s_1,
            fwsh2q_1,
            fwsh2s_1,
            None,
            28,
        ),
        # x_shared elements exceed int32 offset limit (349,526 * 6144 > INT32_MAX)
        (
            *base[:10],
            torch.empty((349_526, D512_HIDDEN_SHARED), dtype=torch.bfloat16),
            fwsh1q_1,
            fwsh1s_1,
            fwsh2q_1,
            fwsh2s_1,
            None,
            32,
        ),
    ]


def make_bf16_d512_fake_tensor_suite() -> dict[str, torch.Tensor]:
    fwg = torch.empty((8, D512_HEAD, D512_EXPERT), dtype=torch.bfloat16)
    fwu = torch.empty((8, D512_HEAD, D512_EXPERT), dtype=torch.bfloat16)
    fwd = torch.empty((8, D512_EXPERT, D512_HEAD), dtype=torch.bfloat16)
    return {
        "fx": torch.empty((8, 2, D512_HEAD), dtype=torch.bfloat16),
        "fp": torch.empty((2, 8, D512_TOP_K), dtype=torch.float32),
        "fi": torch.empty((2, 8, D512_TOP_K), dtype=torch.int32),
        "fwg": fwg,
        "fwu": fwu,
        "fwd": fwd,
        "fwg4": fwg.view(2, 4, D512_HEAD, D512_EXPERT),
        "fwu4": fwu.view(2, 4, D512_HEAD, D512_EXPERT),
        "fwd4": fwd.view(2, 4, D512_EXPERT, D512_HEAD),
        "fxsh": torch.empty((6, D512_HIDDEN_SHARED), dtype=torch.bfloat16),
        "fxsh0": torch.empty((0, D512_HIDDEN_SHARED), dtype=torch.bfloat16),
        "fwsh1_1": torch.empty((1, 2 * D512_INTER_SHARED, D512_HIDDEN_SHARED), dtype=torch.bfloat16),
        "fwsh2_1": torch.empty((1, D512_HIDDEN_SHARED, D512_INTER_SHARED), dtype=torch.bfloat16),
        "fx2": torch.empty((8, D512_HEAD), dtype=torch.bfloat16),
        "fp2": torch.empty((8, D512_TOP_K), dtype=torch.float32),
        "fi2": torch.empty((8, D512_TOP_K), dtype=torch.int32),
    }


def build_bf16_d512_fake_tensor_negative_cases(
    fx: torch.Tensor,
    fp: torch.Tensor,
    fi: torch.Tensor,
    fwg: torch.Tensor,
    fwu: torch.Tensor,
    fwd: torch.Tensor,
    fxsh: torch.Tensor,
    fwsh1_1: torch.Tensor,
    fwsh2_1: torch.Tensor,
) -> list[tuple]:
    fwsh1_2 = torch.empty((2, 2 * D512_INTER_SHARED, D512_HIDDEN_SHARED), dtype=torch.bfloat16)
    fwsh2_2 = torch.empty((2, D512_HIDDEN_SHARED, D512_INTER_SHARED), dtype=torch.bfloat16)
    base = (fx, fp, fi, 4, fwg, fwu, fwd, fxsh, fwsh1_2, fwsh2_2, [6], 28)

    def _rep(pos: int, val):
        lst = list(base)
        lst[pos] = val
        return tuple(lst)

    return [
        # Unsupported d_head
        _rep(0, torch.empty((8, 2, 384), dtype=torch.bfloat16)),
        # Wrong top_k (6 instead of 8)
        _rep(2, torch.empty((2, 8, 6), dtype=torch.int32)),
        _rep(1, torch.empty((2, 8, 6), dtype=torch.float32)),
        # Non-256-multiple or < 256 routed/shared dims
        (
            fx,
            fp,
            fi,
            4,
            torch.empty((8, D512_HEAD, 384), dtype=torch.bfloat16),
            torch.empty((8, D512_HEAD, 384), dtype=torch.bfloat16),
            torch.empty((8, 384, D512_HEAD), dtype=torch.bfloat16),
            None,
            None,
            None,
            None,
            28,
        ),
        (
            fx,
            fp,
            fi,
            4,
            torch.empty((8, D512_HEAD, 128), dtype=torch.bfloat16),
            torch.empty((8, D512_HEAD, 128), dtype=torch.bfloat16),
            torch.empty((8, 128, D512_HEAD), dtype=torch.bfloat16),
            None,
            None,
            None,
            None,
            28,
        ),
        (
            fx,
            fp,
            fi,
            4,
            fwg,
            fwu,
            fwd,
            torch.empty((6, 384), dtype=torch.bfloat16),
            torch.empty((1, 512, 384), dtype=torch.bfloat16),
            torch.empty((1, 384, 256), dtype=torch.bfloat16),
            None,
            28,
        ),
        (
            fx,
            fp,
            fi,
            4,
            fwg,
            fwu,
            fwd,
            torch.empty((6, 512), dtype=torch.bfloat16),
            torch.empty((1, 768, 512), dtype=torch.bfloat16),
            torch.empty((1, 512, 384), dtype=torch.bfloat16),
            None,
            28,
        ),
        # Mismatched w_up / w_down / shared weight dimensions
        _rep(5, torch.empty((8, D512_HEAD, 1024), dtype=torch.bfloat16)),
        _rep(6, torch.empty((8, 1024, D512_HEAD), dtype=torch.bfloat16)),
        _rep(8, torch.empty((2, 2 * 1024, D512_HIDDEN_SHARED), dtype=torch.bfloat16)),
        _rep(9, torch.empty((2, D512_HIDDEN_SHARED, 1024), dtype=torch.bfloat16)),
        # x_shared=None with non-None shared weights
        (fx, fp, fi, 4, fwg, fwu, fwd, None, fwsh1_1, None, None, 28),
        # Extreme shared_group_sizes that would overflow int64 if summed naively
        (
            fx,
            fp,
            fi,
            4,
            fwg,
            fwu,
            fwd,
            torch.empty((1, D512_HIDDEN_SHARED), dtype=torch.bfloat16),
            torch.empty((4, 2 * D512_INTER_SHARED, D512_HIDDEN_SHARED), dtype=torch.bfloat16),
            torch.empty((4, D512_HIDDEN_SHARED, D512_INTER_SHARED), dtype=torch.bfloat16),
            [(1 << 63) - 1, (1 << 63) - 1, 3],
            28,
        ),
        # Isolated N_cap > INT32_MAX: H=1, E=8, S=268_435_440 -> H*S_pad*8=2,147,483,520 <= INT32_MAX,
        # while N_cap = 2,147,483,520 + 15*8 + 16 = 2,147,483,656 > INT32_MAX.
        (
            torch.empty((268_435_440, 1, D512_HEAD), dtype=torch.bfloat16),
            torch.empty((1, 268_435_440, D512_TOP_K), dtype=torch.float32),
            torch.empty((1, 268_435_440, D512_TOP_K), dtype=torch.int32),
            8,
            fwg,
            fwu,
            fwd,
            None,
            None,
            None,
            None,
            28,
        ),
        # M_max = 97 > 96 at G = 1
        (
            fx,
            fp,
            fi,
            4,
            fwg,
            fwu,
            fwd,
            torch.empty((97 * 128, D512_HIDDEN_SHARED), dtype=torch.bfloat16),
            fwsh1_1,
            fwsh2_1,
            None,
            1,
        ),
        # sh_ws exceeds 4 GiB cap (G=32, M_max=96, N=2, d_inter_sh=4096 -> 6 GiB)
        (
            fx,
            fp,
            fi,
            4,
            fwg,
            fwu,
            fwd,
            torch.empty((32 * 96 * 128, 512), dtype=torch.bfloat16),
            torch.empty((2, 2 * 4096, 512), dtype=torch.bfloat16),
            torch.empty((2, 512, 4096), dtype=torch.bfloat16),
            [32 * 96 * 128],
            32,
        ),
    ]


def make_w8a8_d512_fake_tensor_suite() -> dict[str, torch.Tensor]:
    fwgq = torch.empty((8, D512_EXPERT, D512_K_HEAD_FP8), dtype=torch.uint8)
    fwgs = torch.empty((8, D512_EXPERT, D512_K_HEAD_SCALE), dtype=torch.uint8)
    fwuq = torch.empty((8, D512_EXPERT, D512_K_HEAD_FP8), dtype=torch.uint8)
    fwus = torch.empty((8, D512_EXPERT, D512_K_HEAD_SCALE), dtype=torch.uint8)
    fwdq = torch.empty((8, D512_HEAD, D512_K_EXP_FP8), dtype=torch.uint8)
    fwds = torch.empty((8, D512_HEAD, D512_K_EXP_SCALE), dtype=torch.uint8)
    return {
        "fx": torch.empty((8, 2, D512_HEAD), dtype=torch.bfloat16),
        "fp": torch.empty((2, 8, D512_TOP_K), dtype=torch.float32),
        "fi": torch.empty((2, 8, D512_TOP_K), dtype=torch.int32),
        "fwgq": fwgq,
        "fwgs": fwgs,
        "fwuq": fwuq,
        "fwus": fwus,
        "fwdq": fwdq,
        "fwds": fwds,
        "fwgq4": fwgq.view(2, 4, D512_EXPERT, D512_K_HEAD_FP8),
        "fwgs4": fwgs.view(2, 4, D512_EXPERT, D512_K_HEAD_SCALE),
        "fwuq4": fwuq.view(2, 4, D512_EXPERT, D512_K_HEAD_FP8),
        "fwus4": fwus.view(2, 4, D512_EXPERT, D512_K_HEAD_SCALE),
        "fwdq4": fwdq.view(2, 4, D512_HEAD, D512_K_EXP_FP8),
        "fwds4": fwds.view(2, 4, D512_HEAD, D512_K_EXP_SCALE),
        "fxsh": torch.empty((6, D512_HIDDEN_SHARED), dtype=torch.bfloat16),
        "fxsh0": torch.empty((0, D512_HIDDEN_SHARED), dtype=torch.bfloat16),
        "fwsh1q_1": torch.empty((1, 2 * D512_INTER_SHARED, D512_HIDDEN_SHARED), dtype=torch.uint8),
        "fwsh1s_1": torch.empty((1, 2 * D512_INTER_SHARED, D512_K_SH_SCALE), dtype=torch.uint8),
        "fwsh2q_1": torch.empty((1, D512_HIDDEN_SHARED, D512_INTER_SHARED), dtype=torch.uint8),
        "fwsh2s_1": torch.empty((1, D512_HIDDEN_SHARED, D512_K_EXP_SCALE), dtype=torch.uint8),
        "fx2": torch.empty((8, D512_HEAD), dtype=torch.bfloat16),
        "fp2": torch.empty((8, D512_TOP_K), dtype=torch.float32),
        "fi2": torch.empty((8, D512_TOP_K), dtype=torch.int32),
    }


def build_w8a8_d512_fake_tensor_negative_cases(
    fx: torch.Tensor,
    fp: torch.Tensor,
    fi: torch.Tensor,
    fwgq: torch.Tensor,
    fwgs: torch.Tensor,
    fwuq: torch.Tensor,
    fwus: torch.Tensor,
    fwdq: torch.Tensor,
    fwds: torch.Tensor,
    fxsh: torch.Tensor,
    fwsh1q_1: torch.Tensor,
    fwsh1s_1: torch.Tensor,
    fwsh2q_1: torch.Tensor,
    fwsh2s_1: torch.Tensor,
) -> list[tuple]:
    fwsh1q_2 = torch.empty((2, 2 * D512_INTER_SHARED, D512_HIDDEN_SHARED), dtype=torch.uint8)
    fwsh1s_2 = torch.empty((2, 2 * D512_INTER_SHARED, D512_K_SH_SCALE), dtype=torch.uint8)
    fwsh2q_2 = torch.empty((2, D512_HIDDEN_SHARED, D512_INTER_SHARED), dtype=torch.uint8)
    fwsh2s_2 = torch.empty((2, D512_HIDDEN_SHARED, D512_K_EXP_SCALE), dtype=torch.uint8)
    nc_wgq = fwgq.transpose(1, 2).contiguous().transpose(1, 2)
    nc_wsh1s = fwsh1s_2.transpose(1, 2).contiguous().transpose(1, 2)
    base = (
        fx,
        fp,
        fi,
        4,
        fwgq,
        fwgs,
        fwuq,
        fwus,
        fwdq,
        fwds,
        fxsh,
        fwsh1q_2,
        fwsh1s_2,
        fwsh2q_2,
        fwsh2s_2,
        [6],
        28,
    )

    def _rep(pos: int, val):
        lst = list(base)
        lst[pos] = val
        return tuple(lst)

    return [
        # Pure d512 only: d256 and d384 must be rejected
        _rep(0, torch.empty((8, 2, D_HEAD), dtype=torch.bfloat16)),
        _rep(0, torch.empty((8, 2, 384), dtype=torch.bfloat16)),
        # Wrong top_k or routing dtypes
        _rep(2, torch.empty((2, 8, 6), dtype=torch.int32)),
        _rep(1, torch.empty((2, 8, 6), dtype=torch.float32)),
        _rep(2, fi.to(torch.int64)),
        _rep(1, fp.to(torch.bfloat16)),
        # S=0, H=14, num_experts out of range, num_aic out of range, H*E > 2*G*96
        (
            torch.empty((0, 2, D512_HEAD), dtype=torch.bfloat16),
            torch.empty((2, 0, D512_TOP_K), dtype=torch.float32),
            torch.empty((2, 0, D512_TOP_K), dtype=torch.int32),
            *base[3:],
        ),
        (
            torch.empty((8, 14, D512_HEAD), dtype=torch.bfloat16),
            torch.empty((14, 8, D512_TOP_K), dtype=torch.float32),
            torch.empty((14, 8, D512_TOP_K), dtype=torch.int32),
            4,
            torch.empty((56, D512_EXPERT, D512_K_HEAD_FP8), dtype=torch.uint8),
            torch.empty((56, D512_EXPERT, D512_K_HEAD_SCALE), dtype=torch.uint8),
            torch.empty((56, D512_EXPERT, D512_K_HEAD_FP8), dtype=torch.uint8),
            torch.empty((56, D512_EXPERT, D512_K_HEAD_SCALE), dtype=torch.uint8),
            torch.empty((56, D512_HEAD, D512_K_EXP_FP8), dtype=torch.uint8),
            torch.empty((56, D512_HEAD, D512_K_EXP_SCALE), dtype=torch.uint8),
            *base[10:],
        ),
        _rep(3, 0),
        _rep(3, 257),
        _rep(16, 0),
        _rep(16, 33),
        (
            fx,
            fp,
            fi,
            100,
            torch.empty((200, D512_EXPERT, D512_K_HEAD_FP8), dtype=torch.uint8),
            torch.empty((200, D512_EXPERT, D512_K_HEAD_SCALE), dtype=torch.uint8),
            torch.empty((200, D512_EXPERT, D512_K_HEAD_FP8), dtype=torch.uint8),
            torch.empty((200, D512_EXPERT, D512_K_HEAD_SCALE), dtype=torch.uint8),
            torch.empty((200, D512_HEAD, D512_K_EXP_FP8), dtype=torch.uint8),
            torch.empty((200, D512_HEAD, D512_K_EXP_SCALE), dtype=torch.uint8),
            *base[10:16],
            1,
        ),
        # Routed weight/scale guards (incl. MXFP4 packed width 256/1024 rejected for MXFP8 512/2048)
        _rep(4, nc_wgq),
        _rep(4, fwgq.to(torch.int8)),
        _rep(4, torch.empty((8, D512_EXPERT, D512_K_HEAD_FP4), dtype=torch.uint8)),
        _rep(8, torch.empty((8, D512_HEAD, D512_K_EXP_FP4), dtype=torch.uint8)),
        _rep(5, torch.empty((8, D512_EXPERT, 8), dtype=torch.uint8)),
        _rep(4, torch.empty((8, D512_EXPERT, D512_K_HEAD_FP8), dtype=torch.uint8, device="meta")),
        # Shared weight/scale/group guards
        _rep(10, None),
        _rep(10, torch.empty((6, D_HIDDEN_SHARED), dtype=torch.bfloat16)),
        _rep(12, nc_wsh1s),
        _rep(11, torch.empty((2, 2 * D_INTER_SHARED, D_HIDDEN_SHARED), dtype=torch.uint8)),
        _rep(12, torch.empty((2, 2 * D512_INTER_SHARED, K_SH_SCALE), dtype=torch.uint8)),
        _rep(13, torch.empty((2, D512_HIDDEN_SHARED, D_INTER_SHARED), dtype=torch.uint8)),
        _rep(14, torch.empty((2, D512_HIDDEN_SHARED, K_EXP_SCALE), dtype=torch.uint8)),
        _rep(15, None),
        _rep(15, [-1]),
        _rep(15, [5]),
        # Extreme shared_group_sizes that would overflow int64 if summed naively
        (
            *base[:10],
            torch.empty((1, D512_HIDDEN_SHARED), dtype=torch.bfloat16),
            torch.empty((4, 2 * D512_INTER_SHARED, D512_HIDDEN_SHARED), dtype=torch.uint8),
            torch.empty((4, 2 * D512_INTER_SHARED, D512_K_SH_SCALE), dtype=torch.uint8),
            torch.empty((4, D512_HIDDEN_SHARED, D512_INTER_SHARED), dtype=torch.uint8),
            torch.empty((4, D512_HIDDEN_SHARED, D512_K_EXP_SCALE), dtype=torch.uint8),
            [(1 << 63) - 1, (1 << 63) - 1, 3],
            28,
        ),
        # Isolated N_cap > INT32_MAX: H=1, E=8, S=268_435_440 -> H*S_pad*8=2,147,483,520 <= INT32_MAX,
        # while N_cap = 2,147,483,520 + 15*8 + 16 = 2,147,483,656 > INT32_MAX.
        (
            torch.empty((268_435_440, 1, D512_HEAD), dtype=torch.bfloat16),
            torch.empty((1, 268_435_440, D512_TOP_K), dtype=torch.float32),
            torch.empty((1, 268_435_440, D512_TOP_K), dtype=torch.int32),
            8,
            *base[4:10],
            None,
            None,
            None,
            None,
            None,
            None,
            28,
        ),
        # M_max = 97 > 96 at G=28 (still below x_shared int32 limit 349,525)
        (
            *base[:10],
            torch.empty(((28 * 96 + 1) * 128, D512_HIDDEN_SHARED), dtype=torch.bfloat16),
            fwsh1q_1,
            fwsh1s_1,
            fwsh2q_1,
            fwsh2s_1,
            None,
            28,
        ),
        # x_shared elements exceed int32 offset limit (349,526 * 6144 > INT32_MAX)
        (
            *base[:10],
            torch.empty((349_526, D512_HIDDEN_SHARED), dtype=torch.bfloat16),
            fwsh1q_1,
            fwsh1s_1,
            fwsh2q_1,
            fwsh2s_1,
            None,
            32,
        ),
    ]


def make_w4a4_d512_fake_tensor_suite() -> dict[str, torch.Tensor]:
    k_sh_fp4 = D512_HIDDEN_SHARED // 2
    fwgq = torch.empty((8, D512_EXPERT, D512_K_HEAD_FP4), dtype=torch.uint8)
    fwgs = torch.empty((8, D512_EXPERT, D512_K_HEAD_SCALE), dtype=torch.uint8)
    fwuq = torch.empty((8, D512_EXPERT, D512_K_HEAD_FP4), dtype=torch.uint8)
    fwus = torch.empty((8, D512_EXPERT, D512_K_HEAD_SCALE), dtype=torch.uint8)
    fwdq = torch.empty((8, D512_HEAD, D512_K_EXP_FP4), dtype=torch.uint8)
    fwds = torch.empty((8, D512_HEAD, D512_K_EXP_SCALE), dtype=torch.uint8)
    return {
        "fx": torch.empty((8, 2, D512_HEAD), dtype=torch.bfloat16),
        "fp": torch.empty((2, 8, D512_TOP_K), dtype=torch.float32),
        "fi": torch.empty((2, 8, D512_TOP_K), dtype=torch.int32),
        "fwgq": fwgq,
        "fwgs": fwgs,
        "fwuq": fwuq,
        "fwus": fwus,
        "fwdq": fwdq,
        "fwds": fwds,
        "fwgq4": fwgq.view(2, 4, D512_EXPERT, D512_K_HEAD_FP4),
        "fwgs4": fwgs.view(2, 4, D512_EXPERT, D512_K_HEAD_SCALE),
        "fwuq4": fwuq.view(2, 4, D512_EXPERT, D512_K_HEAD_FP4),
        "fwus4": fwus.view(2, 4, D512_EXPERT, D512_K_HEAD_SCALE),
        "fwdq4": fwdq.view(2, 4, D512_HEAD, D512_K_EXP_FP4),
        "fwds4": fwds.view(2, 4, D512_HEAD, D512_K_EXP_SCALE),
        "fxsh": torch.empty((6, D512_HIDDEN_SHARED), dtype=torch.bfloat16),
        "fxsh0": torch.empty((0, D512_HIDDEN_SHARED), dtype=torch.bfloat16),
        "fwsh1q_1": torch.empty((1, 2 * D512_INTER_SHARED, k_sh_fp4), dtype=torch.uint8),
        "fwsh1s_1": torch.empty((1, 2 * D512_INTER_SHARED, D512_K_SH_SCALE), dtype=torch.uint8),
        "fwsh2q_1": torch.empty((1, D512_HIDDEN_SHARED, D512_K_EXP_FP4), dtype=torch.uint8),
        "fwsh2s_1": torch.empty((1, D512_HIDDEN_SHARED, D512_K_EXP_SCALE), dtype=torch.uint8),
        "fx2": torch.empty((8, D512_HEAD), dtype=torch.bfloat16),
        "fp2": torch.empty((8, D512_TOP_K), dtype=torch.float32),
        "fi2": torch.empty((8, D512_TOP_K), dtype=torch.int32),
    }


def build_w4a4_d512_fake_tensor_negative_cases(
    fx: torch.Tensor,
    fp: torch.Tensor,
    fi: torch.Tensor,
    fwgq: torch.Tensor,
    fwgs: torch.Tensor,
    fwuq: torch.Tensor,
    fwus: torch.Tensor,
    fwdq: torch.Tensor,
    fwds: torch.Tensor,
    fxsh: torch.Tensor,
    fwsh1q_1: torch.Tensor,
    fwsh1s_1: torch.Tensor,
    fwsh2q_1: torch.Tensor,
    fwsh2s_1: torch.Tensor,
) -> list[tuple]:
    k_sh_fp4 = D512_HIDDEN_SHARED // 2
    fwsh1q_2 = torch.empty((2, 2 * D512_INTER_SHARED, k_sh_fp4), dtype=torch.uint8)
    fwsh1s_2 = torch.empty((2, 2 * D512_INTER_SHARED, D512_K_SH_SCALE), dtype=torch.uint8)
    fwsh2q_2 = torch.empty((2, D512_HIDDEN_SHARED, D512_K_EXP_FP4), dtype=torch.uint8)
    fwsh2s_2 = torch.empty((2, D512_HIDDEN_SHARED, D512_K_EXP_SCALE), dtype=torch.uint8)
    nc_wgq = fwgq.transpose(1, 2).contiguous().transpose(1, 2)
    nc_wsh1s = fwsh1s_2.transpose(1, 2).contiguous().transpose(1, 2)
    base = (
        fx,
        fp,
        fi,
        4,
        fwgq,
        fwgs,
        fwuq,
        fwus,
        fwdq,
        fwds,
        fxsh,
        fwsh1q_2,
        fwsh1s_2,
        fwsh2q_2,
        fwsh2s_2,
        [6],
        28,
    )

    def _rep(pos: int, val):
        lst = list(base)
        lst[pos] = val
        return tuple(lst)

    return [
        # Pure d512 only: d256 and d384 must be rejected
        _rep(0, torch.empty((8, 2, D_HEAD), dtype=torch.bfloat16)),
        _rep(0, torch.empty((8, 2, 384), dtype=torch.bfloat16)),
        # Wrong top_k or routing dtypes
        _rep(2, torch.empty((2, 8, 6), dtype=torch.int32)),
        _rep(1, torch.empty((2, 8, 6), dtype=torch.float32)),
        _rep(2, fi.to(torch.int64)),
        _rep(1, fp.to(torch.bfloat16)),
        # S=0, H=14, num_experts out of range, num_aic out of range, H*E > 2*G*96
        (
            torch.empty((0, 2, D512_HEAD), dtype=torch.bfloat16),
            torch.empty((2, 0, D512_TOP_K), dtype=torch.float32),
            torch.empty((2, 0, D512_TOP_K), dtype=torch.int32),
            *base[3:],
        ),
        (
            torch.empty((8, 14, D512_HEAD), dtype=torch.bfloat16),
            torch.empty((14, 8, D512_TOP_K), dtype=torch.float32),
            torch.empty((14, 8, D512_TOP_K), dtype=torch.int32),
            4,
            torch.empty((56, D512_EXPERT, D512_K_HEAD_FP4), dtype=torch.uint8),
            torch.empty((56, D512_EXPERT, D512_K_HEAD_SCALE), dtype=torch.uint8),
            torch.empty((56, D512_EXPERT, D512_K_HEAD_FP4), dtype=torch.uint8),
            torch.empty((56, D512_EXPERT, D512_K_HEAD_SCALE), dtype=torch.uint8),
            torch.empty((56, D512_HEAD, D512_K_EXP_FP4), dtype=torch.uint8),
            torch.empty((56, D512_HEAD, D512_K_EXP_SCALE), dtype=torch.uint8),
            *base[10:],
        ),
        _rep(3, 0),
        _rep(3, 257),
        _rep(16, 0),
        _rep(16, 33),
        (
            fx,
            fp,
            fi,
            100,
            torch.empty((200, D512_EXPERT, D512_K_HEAD_FP4), dtype=torch.uint8),
            torch.empty((200, D512_EXPERT, D512_K_HEAD_SCALE), dtype=torch.uint8),
            torch.empty((200, D512_EXPERT, D512_K_HEAD_FP4), dtype=torch.uint8),
            torch.empty((200, D512_EXPERT, D512_K_HEAD_SCALE), dtype=torch.uint8),
            torch.empty((200, D512_HEAD, D512_K_EXP_FP4), dtype=torch.uint8),
            torch.empty((200, D512_HEAD, D512_K_EXP_SCALE), dtype=torch.uint8),
            *base[10:16],
            1,
        ),
        # Routed weight/scale guards (incl. MXFP8 width 512/2048 rejected for MXFP4 256/1024)
        _rep(4, nc_wgq),
        _rep(4, fwgq.to(torch.int8)),
        _rep(4, torch.empty((8, D512_EXPERT, D512_K_HEAD_FP8), dtype=torch.uint8)),
        _rep(8, torch.empty((8, D512_HEAD, D512_K_EXP_FP8), dtype=torch.uint8)),
        _rep(5, torch.empty((8, D512_EXPERT, 8), dtype=torch.uint8)),
        _rep(4, torch.empty((8, D512_EXPERT, D512_K_HEAD_FP4), dtype=torch.uint8, device="meta")),
        # Shared weight/scale/group guards (incl. MXFP8 shared width 6144/2048 rejected for MXFP4 3072/1024)
        _rep(10, None),
        _rep(10, torch.empty((6, D_HIDDEN_SHARED), dtype=torch.bfloat16)),
        _rep(12, nc_wsh1s),
        _rep(11, torch.empty((2, 2 * D512_INTER_SHARED, D512_HIDDEN_SHARED), dtype=torch.uint8)),
        _rep(11, torch.empty((2, 2 * D_INTER_SHARED, D_HIDDEN_SHARED // 2), dtype=torch.uint8)),
        _rep(12, torch.empty((2, 2 * D512_INTER_SHARED, K_SH_SCALE), dtype=torch.uint8)),
        _rep(13, torch.empty((2, D512_HIDDEN_SHARED, D512_INTER_SHARED), dtype=torch.uint8)),
        _rep(14, torch.empty((2, D512_HIDDEN_SHARED, K_EXP_SCALE), dtype=torch.uint8)),
        _rep(15, None),
        _rep(15, [-1]),
        _rep(15, [5]),
        # Extreme shared_group_sizes that would overflow int64 if summed naively
        (
            *base[:10],
            torch.empty((1, D512_HIDDEN_SHARED), dtype=torch.bfloat16),
            torch.empty((4, 2 * D512_INTER_SHARED, k_sh_fp4), dtype=torch.uint8),
            torch.empty((4, 2 * D512_INTER_SHARED, D512_K_SH_SCALE), dtype=torch.uint8),
            torch.empty((4, D512_HIDDEN_SHARED, D512_K_EXP_FP4), dtype=torch.uint8),
            torch.empty((4, D512_HIDDEN_SHARED, D512_K_EXP_SCALE), dtype=torch.uint8),
            [(1 << 63) - 1, (1 << 63) - 1, 3],
            28,
        ),
        # x_flat int32 row-start offset boundary exceeded: (2,097,153 * 2 - 1) * 512 > INT32_MAX
        (
            torch.empty((2_097_153, 2, D512_HEAD), dtype=torch.bfloat16),
            torch.empty((2, 2_097_153, D512_TOP_K), dtype=torch.float32),
            torch.empty((2, 2_097_153, D512_TOP_K), dtype=torch.int32),
            *base[3:10],
            None,
            None,
            None,
            None,
            None,
            None,
            28,
        ),
        # M_max = 97 > 96 at G=28 (still below x_shared int32 limit 349,525)
        (
            *base[:10],
            torch.empty(((28 * 96 + 1) * 128, D512_HIDDEN_SHARED), dtype=torch.bfloat16),
            fwsh1q_1,
            fwsh1s_1,
            fwsh2q_1,
            fwsh2s_1,
            None,
            28,
        ),
        # x_shared elements exceed int32 offset limit (349,526 * 6144 > INT32_MAX)
        (
            *base[:10],
            torch.empty((349_526, D512_HIDDEN_SHARED), dtype=torch.bfloat16),
            fwsh1q_1,
            fwsh1s_1,
            fwsh2q_1,
            fwsh2s_1,
            None,
            32,
        ),
    ]
