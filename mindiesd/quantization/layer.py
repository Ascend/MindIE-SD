#!/usr/bin/env python
# coding=utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2024-2025. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.
# pylint: disable=too-many-lines,duplicate-code

from ..layers.flash_attn.quant_flash_attn import quant_attention
from abc import ABC, abstractmethod
import math
import torch
import torch.nn.functional as F
import torch_npu
from torch import nn

from ..layers.flash_attn.quant_attention_mxfp4 import (  # pylint: disable=useless-import-alias
    _reshape_mxfp4_v_scale_for_fa as _reshape_mxfp4_v_scale_for_fa,  # RFv3 compatibility import.
)
from ..layers.flash_attn.hif4_attention import hif4_attention
from ..layers._custom_ops import quant_four_over_six_a5
from .utils import ensure_hif4_fa_available
from .config import QuantConfig, TimestepPolicyConfig
from .mode import FP8FAMode, normalize_fp8_fa_mode
from .utils import get_mxfp4_quant_kwargs, get_quant_weight, TimestepManager
from .utils import ensure_hif4_linear_available, get_dynamic_hi_f4_quant
from ..utils import ParametersInvalid
from ..utils.logs.logging import logger


MXFP4_GROUP_SIZES_W4A4 = [1, 1, 32]
MXFP4_GROUP_SIZES_W4A8 = [0, 0, 32]
MXFP4_SCALE_ALG_C7 = 2
MXFP4_DST_TYPE_MAX_C7 = 7.25
HIF4_GROUP_SIZES = [1, 1, 64]  # HiFloat4 quantization block is fixed to 64 (shared by activation and weight ops).


def _prepare_mxfp4_weight(weight, use_nz=False):
    fp8_dtype = getattr(torch, 'float8_e4m3fn', None)
    if fp8_dtype is not None and weight.dtype == fp8_dtype:
        weight = torch_npu.npu_dtype_cast(weight.npu(), torch_npu.float4_e2m1fn_x2)
    elif weight.dtype != torch.uint8:
        raise TypeError(f"W4A4 MXFP4 weight must be torch.float8_e4m3fn or torch.uint8, but got {weight.dtype}.")
    if not use_nz:
        return weight
    return torch_npu.npu_format_cast(weight.view(torch.int8).npu(), 29, customize_dtype=torch.int8)


def _get_quant_config(kwargs):
    quant_config = kwargs.get('quant_config', None)
    if quant_config is None:
        quant_config = QuantConfig.from_kwargs(kwargs)
    return quant_config


def _resolve_fp8_fa_mode(mode, kwargs):
    if mode is None:
        mode = kwargs.get('fp8_fa_mode')
    if mode is None:
        mode = getattr(_get_quant_config(kwargs), 'fp8_fa_mode', None)
    resolved = normalize_fp8_fa_mode(mode)
    return FP8FAMode.HIGH_PRECISION if resolved is None else resolved


def _has_quant_weight(weights, key):
    return weights is not None and key in weights.keys()


def _dynamic_mx_quant(input_tensor, dst_type, quant_config=None, **kwargs):
    quant_kwargs = {'dst_type': dst_type}
    if dst_type == torch_npu.float4_e2m1fn_x2:
        quant_kwargs.update(get_mxfp4_quant_kwargs(quant_config))
    quant_kwargs.update(kwargs)

    try:
        result = torch_npu.npu_dynamic_mx_quant(input_tensor, **quant_kwargs)
    except TypeError as exc:
        if any(name in quant_kwargs for name in ('axis', 'scale_alg', 'dst_type_max')):
            raise RuntimeError(
                "npu_dynamic_mx_quant must support axis, scale_alg and dst_type_max for MXFP4 quantization."
            ) from exc
        try:
            result = torch_npu.npu_dynamic_mx_quant(input_tensor, dst_type=dst_type)
        except TypeError:
            result = torch_npu.npu_dynamic_mx_quant(input_tensor)
    if not isinstance(result, tuple) or len(result) < 2:
        raise RuntimeError("npu_dynamic_mx_quant must return at least quantized tensor and scale.")
    return result[0], result[1]


def _four_over_six_quant(input_tensor):
    # 46 自适应激活量化（quant_four_over_six_a5 算子，仅尾轴/bf16/32 对齐组合）。
    # 输出与 npu_dynamic_mx_quant(dst_type=float4_e2m1fn_x2) 同构：
    # y 为 uint8 打包 fp4（尾维减半），mxscale 为 uint8 E8M0（尾维 [dim/64, 2]）。
    if input_tensor.dtype != torch.bfloat16:
        input_tensor = input_tensor.to(torch.bfloat16)
    if input_tensor.shape[-1] % 32 != 0:
        raise ParametersInvalid(
            f"four over six quant requires the tail axis to be 32-aligned, but got {input_tensor.shape[-1]}."
        )
    return quant_four_over_six_a5(input_tensor, axis=-1)


def _get_fa_shape(query, layout):
    if layout == "BNSD":
        _, n, s, d = query.shape
    elif layout == "BSND":
        _, s, n, d = query.shape
    else:
        raise ValueError(f"Unsupported layout: {layout}, expected 'BNSD' or 'BSND'.")
    return n, s, d


class WeightQuantLinear(nn.Module):
    def __init__(self, in_features, out_features, bias=True, weights=None, prefix=None, **kwargs):
        super().__init__()
        # 根据入参作为可选属性
        self.prefix = prefix
        self.dtype = kwargs.get('dtype', torch.bfloat16)
        self.input_feature = in_features
        self.output_feature = out_features

        weight_scale = get_quant_weight(weights, f'{prefix}.weight_scale').T.to(self.dtype)
        self.register_buffer("weight_scale", weight_scale, persistent=False)

        weight = get_quant_weight(weights, f'{prefix}.weight')
        if kwargs.get('use_nz', False):
            weight = torch_npu.npu_format_cast(weight, 29).T
            if kwargs.get('is_w4', False):
                weight = torch_npu.npu_convert_weight_to_int4pack(weight.npu().to(torch.int32).contiguous())
        else:
            weight = weight.T
            if kwargs.get('is_w4', False):
                weight = torch_npu.npu_convert_weight_to_int4pack(weight.npu().to(torch.int32).contiguous())
        self.register_buffer("weight", weight, persistent=False)

        if bias:
            bias = get_quant_weight(weights, f'{prefix}.bias')
            if self.dtype == torch.bfloat16:
                bias = bias.to(torch.float32)
            self.register_buffer("bias", bias, persistent=False)
        else:
            self.bias = None

    def quant_matmul(self, x):
        if x.dtype != self.dtype:
            x = x.to(self.dtype)

        output = torch_npu.npu_weight_quant_batchmatmul(x, self.weight, self.weight_scale, bias=self.bias)
        return output

    def forward(self, x):
        # dynamic场景算子虽然也支持3维，但性能会劣化，这里展平做运算
        if x.ndim >= 3:
            return self._flatten_linear(x)
        output = self.quant_matmul(x)
        return output

    def _flatten_linear(self, x):
        x_reshpe = x.reshape(x.shape[:-1].numel(), -1)
        output = self.quant_matmul(x_reshpe)
        new_size = list(x.shape)[:-1]
        new_size.append(output.shape[1])
        return output.view(*new_size)


class W8A8QuantBaseLinear(ABC, nn.Module):
    def __init__(self, in_features, out_features, bias=True, weights=None, prefix=None, **kwargs):
        super().__init__()
        # 根据入参作为可选属性
        self.dtype = kwargs.get('dtype', torch.bfloat16)
        self.input_feature = in_features
        self.output_feature = out_features

        if bias:
            bias = get_quant_weight(weights, f'{prefix}.bias')
            self.register_buffer("bias", bias, persistent=False)
        else:
            self.bias = None
        mul_scale = kwargs.get('mul_scale', None)
        if mul_scale is not None:
            mul_scale = mul_scale.to(self.dtype)
            self.register_buffer("mul_scale", mul_scale, persistent=False)
        else:
            self.mul_scale = None

    def pack_weight(self, weight, **kwargs):
        return weight

    @abstractmethod
    def quant_matmul(self, x):
        pass

    def forward(self, x):
        # dynamic场景算子虽然也支持3维，但性能会劣化，这里展平做运算
        if x.ndim >= 3 or (x.ndim == 3 and self.is_dynamic):
            return self._flatten_linear(x)
        output = self.quant_matmul(x)
        return output

    def _flatten_linear(self, x):
        x_reshpe = x.reshape(x.shape[:-1].numel(), -1)
        output = self.quant_matmul(x_reshpe)
        new_size = list(x.shape)[:-1]
        new_size.append(output.shape[1])
        return output.view(*new_size)

    def _init_static_quant_param(self, prefix=None, weights=None, **kwargs):
        quant_bias = get_quant_weight(weights, f'{prefix}.quant_bias')
        self.register_buffer("quant_bias", quant_bias, persistent=False)
        deq_scale = get_quant_weight(weights, f'{prefix}.deq_scale')
        self.register_buffer("deq_scale", deq_scale, persistent=False)
        weight = get_quant_weight(weights, f'{prefix}.weight')
        self.register_buffer("weight", weight, persistent=False)
        if self.dtype == torch.float16:
            input_scale = get_quant_weight(weights, f'{prefix}.input_scale').to(torch.float32)
        else:
            input_scale = get_quant_weight(weights, f'{prefix}.input_scale').to(self.dtype)
        if input_scale.dim() == 1:
            input_scale = input_scale.repeat(weight.data.shape[1])
        else:
            input_scale = input_scale.repeat(1, weight.data.shape[1])

        self.register_buffer("input_scale", input_scale, persistent=False)

        if self.dtype == torch.bfloat16:
            input_offset = get_quant_weight(weights, f'{prefix}.input_offset').to(self.dtype)
        else:
            input_offset = get_quant_weight(weights, f'{prefix}.input_offset').to(torch.int8)
        if input_offset.dim() == 1:
            input_offset = input_offset.repeat(weight.data.shape[1])
        else:
            input_offset = input_offset.repeat(1, weight.data.shape[1])

        self.register_buffer("input_offset", input_offset, persistent=False)

    def _init_dynamic_quant_param(self, prefix=None, weights=None, **kwargs):
        weight_scale = get_quant_weight(weights, f'{prefix}.weight_scale').squeeze().to(self.dtype)
        if self.dtype == torch.float16:
            weight_scale = weight_scale.to(torch.float32)
        self.register_buffer("weight_scale", weight_scale, persistent=False)
        if self.bias is not None:
            self.bias = self.bias.to(self.dtype)
        weight = get_quant_weight(weights, f'{prefix}.weight')
        weight = self.pack_weight(weight, **kwargs)
        if kwargs.get('use_nz', False):
            weight = torch_npu.npu_format_cast(weight.npu(), 29).T
        else:
            weight = weight.T
        self.register_buffer("weight", weight, persistent=False)


class W8A8QuantLinear(W8A8QuantBaseLinear):
    def __init__(self, in_features, out_features, bias=True, weights=None, prefix=None, **kwargs):
        super().__init__(in_features, out_features, bias, weights, prefix, **kwargs)

        self.is_dynamic = kwargs.get('is_dynamic', False)

        if not self.is_dynamic:
            self._init_static_quant_param(prefix, weights, **kwargs)
        else:
            self._init_dynamic_quant_param(prefix, weights, **kwargs)

    def quant_matmul(self, x):
        if x.dtype != self.dtype:
            x = x.to(self.dtype)

        if not self.is_dynamic:
            if self.mul_scale is not None:
                x_scaled = x * self.mul_scale
                x_int8 = torch_npu.npu_quantize(
                    x_scaled, scales=self.input_scale, zero_points=self.input_offset, dtype=torch.qint8, axis=-1
                )
            else:
                x_int8 = torch_npu.npu_quantize(
                    x, scales=self.input_scale, zero_points=self.input_offset, dtype=torch.qint8, axis=-1
                )

            output = torch_npu.npu_quant_matmul(
                x_int8, self.weight.T, self.deq_scale, bias=self.quant_bias, output_dtype=self.dtype
            )
        else:
            if self.mul_scale is not None:
                x_int8, input_scale = torch_npu.npu_dynamic_quant(x * self.mul_scale)
            else:
                x_int8, input_scale = torch_npu.npu_dynamic_quant(x)

            output = torch_npu.npu_quant_matmul(
                x_int8,
                self.weight,
                self.weight_scale,
                pertoken_scale=input_scale,
                output_dtype=self.dtype,
                bias=self.bias,
            )
        return output


class W4A4QuantLinear(W8A8QuantBaseLinear):
    def __init__(self, in_features, out_features, bias=True, weights=None, prefix=None, **kwargs):
        super().__init__(in_features, out_features, bias, weights, prefix, **kwargs)
        self.is_dynamic = True
        self._init_dynamic_quant_param(prefix, weights, **kwargs)

    def pack_weight(self, weight, **kwargs):
        weight.data = torch_npu.npu_convert_weight_to_int4pack(weight.data.to(torch.int32).npu())
        return weight

    def quant_matmul(self, x):
        if x.dtype != self.dtype:
            x = x.to(self.dtype)

        x, pertoken_scale = torch_npu.npu_dynamic_quant(x, dst_type=torch.quint4x2)
        pertoken_scale = pertoken_scale.reshape(-1, 1)
        pertoken_scale = pertoken_scale.squeeze(-1)
        output = torch_npu.npu_quant_matmul(
            x,
            self.weight,
            self.weight_scale.data.view(-1),
            pertoken_scale=pertoken_scale,
            bias=None,
            output_dtype=self.dtype,
        )
        return output


class W8A8TimeStepQuantLinear(W8A8QuantBaseLinear):
    def __init__(self, in_features, out_features, bias=True, weights=None, prefix=None, **kwargs):
        super().__init__(in_features, out_features, bias, weights, prefix, **kwargs)

        self.timestep_config = _get_quant_config(kwargs).timestep_config or TimestepPolicyConfig()

        self.is_dynamic = True

        self._init_dynamic_quant_param(prefix, weights, **kwargs)
        # 最后使用的是n k的权重
        self._init_static_quant_param(prefix, weights, **kwargs)

        TimestepManager.set_timestep_idx_max(self.input_scale.shape[0])

    def quant_matmul(self, x):
        if x.dtype != self.dtype:
            x = x.to(self.dtype)
        # 判断时间步状态
        t_idx = TimestepManager.get_timestep_idx()
        strategy = self.timestep_config.get_strategy(t_idx, target="w8a8_static_linear")

        if strategy == "static":
            self.is_dynamic = False
        else:
            self.is_dynamic = True

        if not self.is_dynamic:
            if self.mul_scale is not None:
                x_scaled = x * self.mul_scale
                x_int8 = torch_npu.npu_quantize(
                    x_scaled,
                    scales=self.input_scale[t_idx],
                    zero_points=self.input_offset[t_idx],
                    dtype=torch.qint8,
                    axis=-1,
                )
            else:
                x_int8 = torch_npu.npu_quantize(
                    x, scales=self.input_scale[t_idx], zero_points=self.input_offset[t_idx], dtype=torch.qint8, axis=-1
                )

            output = torch_npu.npu_quant_matmul(
                x_int8, self.weight.T, self.deq_scale[t_idx], bias=self.quant_bias[t_idx], output_dtype=self.dtype
            )
        else:
            if self.mul_scale is not None:
                x_int8, input_scale = torch_npu.npu_dynamic_quant(x * self.mul_scale)
            else:
                x_int8, input_scale = torch_npu.npu_dynamic_quant(x)

            output = torch_npu.npu_quant_matmul(
                x_int8,
                self.weight.T,
                self.weight_scale,
                pertoken_scale=input_scale,
                output_dtype=self.dtype,
                bias=self.bias,
            )
        return output


class FP8RotateQuantFA(nn.Module):
    def __init__(self, prefix=None, weights=None, mode=None, **kwargs):
        super().__init__()

        if _has_quant_weight(weights, f'{prefix}.q_rot'):
            self.register_buffer("q_rot", get_quant_weight(weights, f'{prefix}.q_rot'), persistent=False)
        else:
            self.q_rot = None
        if _has_quant_weight(weights, f'{prefix}.k_rot'):
            self.register_buffer("k_rot", get_quant_weight(weights, f'{prefix}.k_rot'), persistent=False)
        else:
            self.k_rot = None

        self.mode = _resolve_fp8_fa_mode(mode, kwargs)

    def forward(self, query, key, value, **kwargs):
        return quant_attention(
            query,
            key,
            value,
            precision="fp8",
            q_rot=self.q_rot,
            k_rot=self.k_rot,
            fp8_fa_mode=self.mode,
            layout=kwargs.get("layout", "BNSD"),
        )


class MXFP8RotateQuantFA(nn.Module):
    def __init__(self, prefix=None, weights=None):
        super().__init__()

        q_rot = get_quant_weight(weights, f'{prefix}.q_rot')
        self.register_buffer("q_rot", q_rot, persistent=False)
        k_rot = get_quant_weight(weights, f'{prefix}.k_rot')
        self.register_buffer("k_rot", k_rot, persistent=False)

    def forward(self, query, key, value, **kwargs):
        return quant_attention(
            query,
            key,
            value,
            precision="mxfp8",
            q_rot=self.q_rot,
            k_rot=self.k_rot,
            layout=kwargs.get("layout", "BNSD"),
        )


class MXFP4QuantFA(nn.Module):
    def __init__(self, prefix=None, weights=None, **kwargs):
        super().__init__()
        self.prefix = prefix
        self.quant_config = _get_quant_config(kwargs)
        self.timestep_config = self.quant_config.timestep_config or TimestepPolicyConfig()

        if _has_quant_weight(weights, f'{prefix}.q_rot'):
            self.register_buffer("q_rot", get_quant_weight(weights, f'{prefix}.q_rot'), persistent=False)
        else:
            self.q_rot = None
        if _has_quant_weight(weights, f'{prefix}.k_rot'):
            self.register_buffer("k_rot", get_quant_weight(weights, f'{prefix}.k_rot'), persistent=False)
        else:
            self.k_rot = None

    def _quant_qk_tail(self, tensor):
        # Q/K 沿尾轴（D）的 fp4 量化钩子，fouroversix 子类覆写为 quant_four_over_six_a5。
        # c7（scale_alg/dst_type_max）仅在 quant_config 显式配置 mxfp4_scale_alg 时生效。
        return _dynamic_mx_quant(tensor, dst_type=torch_npu.float4_e2m1fn_x2, axis=-1, quant_config=self.quant_config)

    def _quant_v(self, tensor, axis):
        # V 沿 seq 轴量化（quant_flash_attn 的 PV 收缩轴为 S，scale 形状随 seq 分块）。
        return _dynamic_mx_quant(tensor, dst_type=torch_npu.float4_e2m1fn_x2, axis=axis, quant_config=self.quant_config)

    def _forward_float(self, query, key, value, **kwargs):
        layout = kwargs.get("layout", "BNSD")
        n, s, d = _get_fa_shape(query, layout)
        output = torch_npu.npu_fusion_attention(
            query,
            key,
            value,
            input_layout=layout,
            scale=kwargs.get("softmax_scale", 1.0 / math.sqrt(d)),
            pre_tockens=kwargs.get("pre_tokens", 2147483647),
            next_tockens=kwargs.get("next_tokens", 2147483647),
            head_num=n,
        )[0]
        return output

    def _forward_fp8(self, query, key, value, **kwargs):
        return quant_attention(
            query,
            key,
            value,
            precision="fp8",
            q_rot=self.q_rot,
            k_rot=self.k_rot,
            layout=kwargs.get("layout", "BNSD"),
            scale=kwargs.get("softmax_scale"),
            pre_tokens=kwargs.get("pre_tokens", 2147483647),
            next_tokens=kwargs.get("next_tokens", 2147483647),
        )

    def _forward_mxfp4(self, query, key, value, **kwargs):
        quant_options = get_mxfp4_quant_kwargs(self.quant_config)
        return quant_attention(
            query,
            key,
            value,
            precision="mxfp4",
            q_rot=self.q_rot,
            k_rot=self.k_rot,
            layout=kwargs.get("layout", "BNSD"),
            layout_kv=kwargs.get("layout_kv"),
            layout_out=kwargs.get("layout_out"),
            scale=kwargs.get("softmax_scale"),
            pre_tokens=kwargs.get("pre_tokens", 2147483647),
            next_tokens=kwargs.get("next_tokens", 2147483647),
            mxfp4_scale_alg=quant_options.get("scale_alg"),
            mxfp4_dst_type_max=quant_options.get("dst_type_max"),
            qk_quant_fn=self._quant_qk_tail,
            v_quant_fn=self._quant_v,
            metadata=kwargs.get("metadata"),
            num_key_value_heads=kwargs.get("num_key_value_heads"),
            max_seqlen_q=kwargs.get("max_seqlen_q", -1),
            max_seqlen_kv=kwargs.get("max_seqlen_kv", -1),
            mask_mode=kwargs.get("mask_mode", 0),
            win_left=kwargs.get("win_left"),
            win_right=kwargs.get("win_right"),
            block_table=kwargs.get("block_table"),
            sinks=kwargs.get("sinks"),
            attn_mask=kwargs.get("attn_mask"),
            return_softmax_lse=kwargs.get("return_softmax_lse", 0),
        )

    def forward(self, query, key, value, **kwargs):
        t_idx = TimestepManager.get_timestep_idx()
        strategy = self.timestep_config.get_strategy(t_idx, target="fa")
        if strategy == "FLOAT":
            return self._forward_float(query, key, value, **kwargs)
        if strategy == "FP8":
            return self._forward_fp8(query, key, value, **kwargs)
        return self._forward_mxfp4(query, key, value, **kwargs)


class HIF4QuantFA(nn.Module):
    r"""
    HIF4 FA quantization layer: Q/K/V go through cann_ops_nn dynamic_hi_f4_quant (block 64) and then the QFA HiF4 path.

    Operator contract (ops-transformer quant_flash_attn, quant_mode=10, BNSD/NO_MASK only): Q/K quantize along D (axis=-1),
    V quantizes along S (axis=-2). Descale is 4D: Q (B,N,S,D/64), K (B,N_kv,S,D/64), V (B,N_kv,D,ceil(S/64)).
    V quantization requires S aligned to 64; zero-pad when shorter and crop back to the original length. Output is fixed BF16 and cast back to the input dtype.
    """

    def __init__(self, prefix=None, weights=None, **kwargs):
        super().__init__()
        ensure_hif4_fa_available("HIFP4_DYNAMIC FA quantization")

        if _has_quant_weight(weights, f'{prefix}.q_rot'):
            self.register_buffer("q_rot", get_quant_weight(weights, f'{prefix}.q_rot'), persistent=False)
        else:
            self.q_rot = None
        if _has_quant_weight(weights, f'{prefix}.k_rot'):
            self.register_buffer("k_rot", get_quant_weight(weights, f'{prefix}.k_rot'), persistent=False)
        else:
            self.k_rot = None

    @torch._dynamo.disable
    def forward(self, query, key, value, **kwargs):
        mask_mode = kwargs.get("mask_mode", 0)
        if mask_mode not in (0, None):
            raise ValueError(f"HIF4 FA only supports mask_mode=0, got mask_mode={mask_mode!r}.")
        for mask_key in ("attn_mask", "attention_mask", "mask"):
            if kwargs.get(mask_key) is not None:
                raise ValueError(f"HIF4 FA does not support {mask_key}.")
        layout = kwargs.get("layout", "BNSD")
        if layout == "BSND":
            query = query.transpose(1, 2)
            key = key.transpose(1, 2)
            value = value.transpose(1, 2)
        elif layout != "BNSD":
            raise ValueError(f"Unsupported layout: {layout}, expected 'BNSD' or 'BSND'.")
        output = hif4_attention(
            query,
            key,
            value,
            q_rot=self.q_rot,
            k_rot=self.k_rot,
            softmax_scale=kwargs.get("softmax_scale"),
        )
        if layout == "BSND":
            output = output.transpose(1, 2)
        return output


class MXFP4FourOverSixQuantFA(MXFP4QuantFA):
    r"""MXFP4 FA 量化，Q/K 激活改走 quant_four_over_six_a5（46 自适应）。

    quant_flash_attn 要求 V 沿 seq 轴分块量化，而 quant_four_over_six_a5 仅支持尾轴，
    故 V 保留 npu_dynamic_mx_quant 路径；Q/K 沿尾轴（D）量化，替换为 46 自适应算子。
    时间步 FLOAT/FP8 回退路径继承基类不变。
    """

    def _quant_qk_tail(self, tensor):
        return _four_over_six_quant(tensor)


class W8A8MXFP8QuantLinear(W8A8QuantBaseLinear):
    def __init__(self, in_features, out_features, bias=True, weights=None, prefix=None, **kwargs):
        super().__init__(in_features, out_features, bias, weights, prefix, **kwargs)

        self.is_dynamic = True
        self._init_dynamic_quant_param(prefix, weights, **kwargs)

    def quant_matmul(self, x):
        if x.dtype != self.dtype:
            x = x.to(self.dtype)

        if self.mul_scale is not None:
            x1, input_scale = torch_npu.npu_dynamic_mx_quant(x * self.mul_scale, dst_type=torch_npu.float8_e4m3fn)
        else:
            x1, input_scale = torch_npu.npu_dynamic_mx_quant(x, dst_type=torch_npu.float8_e4m3fn)

        bias = self.bias.to(torch.float32) if self.bias.dtype != torch.float32 else self.bias

        x2 = self.weight
        if x2.dtype != torch.float8_e4m3fn:
            x2 = torch_npu.npu_dtype_cast(x2, torch_npu.float8_e4m3fn)
        x2 = x2.transpose(0, 1)

        output = torch_npu.npu_quant_matmul(
            x1,
            x2,
            self.weight_scale.transpose(0, 1),
            scale_dtype=torch_npu.float8_e8m0fnu,
            pertoken_scale=input_scale,
            pertoken_scale_dtype=torch_npu.float8_e8m0fnu,
            bias=bias,
            output_dtype=self.dtype,
            group_sizes=[1, 1, 32],
        )
        return output

    def _init_dynamic_quant_param(self, prefix=None, weights=None, **kwargs):
        weight_scale = get_quant_weight(weights, f'{prefix}.weight_scale')
        if weight_scale.shape[1] % 2 != 0:
            weight_scale = F.pad(weight_scale, pad=(0, 1))
        weight_scale = weight_scale.reshape(weight_scale.shape[0], -1, 2)
        self.register_buffer("weight_scale", weight_scale, persistent=False)

        weight = get_quant_weight(weights, f'{prefix}.weight')
        if kwargs.get('use_nz', False):
            weight = torch_npu.npu_format_cast(weight.npu(), 29)
        self.register_buffer("weight", weight, persistent=False)


class W4A4MXFP4DualQuantLinear(W8A8QuantBaseLinear):
    def __init__(self, in_features, out_features, bias=True, weights=None, prefix=None, **kwargs):
        super().__init__(in_features, out_features, bias, weights, prefix, **kwargs)

        self.is_dynamic = kwargs.get('is_dynamic', True)
        self._init_dynamic_quant_param(prefix, weights, **kwargs)

    def quant_matmul(self, x):
        if x.dtype != self.dtype:
            x = x.to(self.dtype)

        x1, l0_scale, l1_scale = torch_npu.npu_dynamic_dual_level_mx_quant(x, smooth_scale=self.mul_scale)
        bias = self.bias.to(torch.float32) if self.bias.dtype != torch.float32 else self.bias

        output = torch_npu.npu_dual_level_quant_matmul(
            x1,
            self.weight,
            l0_scale,
            self.weight_dual_scale,
            l1_scale,
            self.weight_scale,
            bias=bias,
            output_dtype=self.dtype,
        )
        return output

    def _init_dynamic_quant_param(self, prefix=None, weights=None, **kwargs):
        weight_scale = get_quant_weight(weights, f'{prefix}.weight_scale')
        weight_scale = weight_scale.reshape(weight_scale.shape[0], -1, 2)
        self.register_buffer("weight_scale", weight_scale, persistent=False)

        weight_dual_scale = get_quant_weight(weights, f'{prefix}.weight_dual_scale')
        weight_dual_scale = weight_dual_scale.squeeze(-1).transpose(0, 1).contiguous()
        self.register_buffer("weight_dual_scale", weight_dual_scale, persistent=False)

        weight = get_quant_weight(weights, f'{prefix}.weight')
        weight = _prepare_mxfp4_weight(weight, kwargs.get('use_nz', False))
        self.register_buffer("weight", weight, persistent=False)


class W4A4MXFP4QuantLinear(W8A8QuantBaseLinear):
    def __init__(self, in_features, out_features, bias=True, weights=None, prefix=None, **kwargs):
        super().__init__(in_features, out_features, bias, weights, prefix, **kwargs)

        self.is_dynamic = True
        self.prefix = f'{prefix}'
        self.quant_config = _get_quant_config(kwargs)
        self.timestep_config = self.quant_config.timestep_config or TimestepPolicyConfig()
        self._init_dynamic_quant_param(prefix, weights, **kwargs)

    def quant_matmul(self, x):
        if x.dtype != self.dtype:
            x = x.to(self.dtype)

        t_idx = TimestepManager.get_timestep_idx()
        strategy = self.timestep_config.get_strategy(t_idx, target="w4a4_linear")
        if strategy == "W4A8":
            return self._quant_matmul_w4a8(x)
        return self._quant_matmul_w4a4(x)

    def _get_weight_for_matmul(self):
        x2 = self.weight
        x2 = x2.transpose(0, 1)
        weight_scale = self.weight_scale.transpose(0, 1)
        if 'fc2' in self.prefix:
            x2 = x2.contiguous()
            weight_scale = weight_scale.contiguous()
        return x2, weight_scale

    def _get_bias_for_matmul(self, target_dtype, squeeze=False, unsqueeze=False):
        if self.bias is None:
            return None
        bias = self.bias
        if bias.dtype != target_dtype:
            bias = bias.to(target_dtype)
        if squeeze and len(bias.shape) == 2 and bias.shape[0] == 1:
            bias = bias.squeeze(0)
        if unsqueeze and len(bias.shape) == 1:
            bias = bias.unsqueeze(0)
        return bias

    def _quant_act_fp4(self, x):
        return _dynamic_mx_quant(x, dst_type=torch_npu.float4_e2m1fn_x2, quant_config=self.quant_config)

    def _quant_matmul_w4a4(self, x):
        if self.mul_scale is not None:
            x = x * self.mul_scale
        x1, input_scale = self._quant_act_fp4(x)

        x2, weight_scale = self._get_weight_for_matmul()
        bias = self._get_bias_for_matmul(torch.float32, squeeze=True)
        output = torch_npu.npu_quant_matmul(
            x1,
            x2,
            weight_scale,
            scale_dtype=torch_npu.float8_e8m0fnu,
            x1_dtype=torch_npu.float4_e2m1fn_x2,
            x2_dtype=torch_npu.float4_e2m1fn_x2,
            pertoken_scale=input_scale,
            pertoken_scale_dtype=torch_npu.float8_e8m0fnu,
            bias=bias,
            output_dtype=self.dtype,
            group_sizes=MXFP4_GROUP_SIZES_W4A4,
        )
        return output

    def _quant_matmul_w4a8(self, x):
        if self.mul_scale is not None:
            x1, input_scale = _dynamic_mx_quant(x * self.mul_scale, dst_type=torch_npu.float8_e4m3fn)
        else:
            x1, input_scale = _dynamic_mx_quant(x, dst_type=torch_npu.float8_e4m3fn)

        x2, weight_scale = self._get_weight_for_matmul()
        bias = self._get_bias_for_matmul(torch.bfloat16, unsqueeze=True)
        output = torch_npu.npu_quant_matmul(
            x1,
            x2,
            weight_scale,
            scale_dtype=torch_npu.float8_e8m0fnu,
            pertoken_scale=input_scale,
            pertoken_scale_dtype=torch_npu.float8_e8m0fnu,
            bias=bias,
            output_dtype=self.dtype,
            group_sizes=MXFP4_GROUP_SIZES_W4A8,
            x2_dtype=torch_npu.float4_e2m1fn_x2,
        )
        return output

    def _init_dynamic_quant_param(self, prefix=None, weights=None, **kwargs):
        weight_scale = get_quant_weight(weights, f'{prefix}.weight_scale')
        if weight_scale.shape[1] % 2 != 0:
            weight_scale = torch.nn.functional.pad(weight_scale, pad=(0, 1))
        weight_scale = weight_scale.reshape(weight_scale.shape[0], -1, 2)
        self.register_buffer("weight_scale", weight_scale, persistent=False)

        weight = get_quant_weight(weights, f'{prefix}.weight')
        weight = _prepare_mxfp4_weight(weight, kwargs.get('use_nz', False))
        self.register_buffer("weight", weight, persistent=False)


_HIF4_NZ_WARNING_SHOWN = False


class W4A4HIF4QuantLinear(W8A8QuantBaseLinear):
    r"""
    W4A4 HiFloat4 dynamic quantized linear layer (modelslim offline checkpoint path).

    Key differences from W4A4MXFP4QuantLinear:
    - Weight dtype tag is torch_npu.hifloat4_x2 (underlying uint8, 2 fp4 values per byte, packed along K);
    - Scale is a float32 tensor tagged torch_npu.hifloat4_scale with trailing dim 1 (unlike MXFP4's ALIGN 2 trailing dim,
      and no odd-column pad/reshape);
    - Quantization block is fixed to 64 (activation dynamic_hi_f4_quant hardcodes it; weight scale shape must be K/64);
    - Does not use the timestep policy or W4A8 branch (W4A4/W4A8 switching on w4a4_linear is MXFP4 semantics).
    """

    def __init__(self, in_features, out_features, bias=True, weights=None, prefix=None, **kwargs):
        # HIFP4 checkpoints do not export a bias tensor (no .bias entry in the descriptor): fall back to the original float layer bias when missing.
        bias_fallback = kwargs.pop('bias_fallback', None)
        use_bias_fallback = bias and bias_fallback is not None and not _has_quant_weight(weights, f'{prefix}.bias')
        if use_bias_fallback:
            bias = False
        super().__init__(in_features, out_features, bias, weights, prefix, **kwargs)
        if use_bias_fallback:
            del self.bias
            self.register_buffer("bias", bias_fallback, persistent=False)

        ensure_hif4_linear_available("W4A4_HIFP4 linear quantization")

        # NZ layout is not part of the HiF4 operator contract (callers may hardcode use_nz=True); warn once and ignore.
        global _HIF4_NZ_WARNING_SHOWN
        if kwargs.get('use_nz', False) and not _HIF4_NZ_WARNING_SHOWN:
            logger.warning("W4A4_HIFP4 requires ND layout, NZ format ignored.")
            _HIF4_NZ_WARNING_SHOWN = True

        self.is_dynamic = True
        self._init_dynamic_quant_param(prefix, weights, **kwargs)

    def _validate_hif4_weight_layout(self, prefix, weight, weight_scale):
        r"""Infer and strictly validate block=64 from checkpoint shapes instead of reading group_size from the descriptor."""
        in_features = self.input_feature
        out_features = self.output_feature
        if in_features % 64 != 0:
            raise ParametersInvalid(
                f"Layer '{prefix}' with in_features={in_features} cannot use W4A4_HIFP4: "
                f"hifloat4 group size is fixed to 64; in_features must be divisible by 64."
            )
        expected_weight_shape = (out_features, in_features // 2)
        expected_scale_shape = (out_features, in_features // 64)
        if weight.dtype != torch.uint8 or tuple(weight.shape) != expected_weight_shape:
            raise ParametersInvalid(
                f"Layer '{prefix}' (in_features={in_features}, out_features={out_features}) W4A4_HIFP4 weight "
                f"mismatch: expected shape {expected_weight_shape} with dtype torch.uint8, "
                f"but got shape {tuple(weight.shape)} with dtype {weight.dtype}."
            )
        if weight_scale.dtype != torch.float32 or tuple(weight_scale.shape) != expected_scale_shape:
            raise ParametersInvalid(
                f"Layer '{prefix}' (in_features={in_features}, out_features={out_features}) W4A4_HIFP4 "
                f"weight_scale mismatch: expected shape {expected_scale_shape} with dtype torch.float32, "
                f"but got shape {tuple(weight_scale.shape)} with dtype {weight_scale.dtype}. "
                f"hifloat4 group size is fixed to 64; in_features must be divisible by 64."
            )

    def _init_dynamic_quant_param(self, prefix=None, weights=None, **kwargs):
        weight = get_quant_weight(weights, f'{prefix}.weight')
        weight_scale = get_quant_weight(weights, f'{prefix}.weight_scale')
        self._validate_hif4_weight_layout(prefix, weight, weight_scale)
        # Keep the original contiguous checkpoint layout ((N, K/2) packed along K, (N, K/64) float32); transpose views in forward;
        # No pad/reshape/dtype cast/NZ format cast.
        self.register_buffer("weight", weight, persistent=False)
        self.register_buffer("weight_scale", weight_scale, persistent=False)

    def quant_matmul(self, x):
        if x.dtype != self.dtype:
            x = x.to(self.dtype)

        if self.mul_scale is not None:
            x = x * self.mul_scale

        # Dedicated dynamic quantization op (do not use npu_dynamic_mx_quant(dst_type=hifloat4): that signature depends on
        # aclnnDynamicMxQuantV3, which is not widely released in firmware); its return already has the expected trailing dim-1 float32 scale.
        quantized_x, pertoken_scale = get_dynamic_hi_f4_quant()(x, axis=-1)

        # x2 and scale must keep transposed views with matching transpose flags (do not make contiguous): aclnnQuantMatmulV5's
        # host stride validation requires scale and x2 to share the same layout; contiguous layout triggers
        # "Input x2 tensor and scale tensor's transpose are not same" (without MXFP4's fc2 contiguous special case).
        x2 = self.weight.transpose(0, 1)
        weight_scale = self.weight_scale.transpose(0, 1).unsqueeze(-1)
        # The HiF4 path operator does not accept bias; add it back outside the operator.
        output = torch_npu.npu_quant_matmul(
            quantized_x,
            x2,
            weight_scale,
            scale_dtype=torch_npu.hifloat4_scale,
            pertoken_scale=pertoken_scale,
            pertoken_scale_dtype=torch_npu.hifloat4_scale,
            bias=None,
            output_dtype=self.dtype,
            x1_dtype=torch_npu.hifloat4_x2,
            x2_dtype=torch_npu.hifloat4_x2,
            group_sizes=HIF4_GROUP_SIZES,
        )
        if self.bias is not None:
            output = output + self.bias.to(output.dtype)
        return output


class W4A4MXFP4FourOverSixQuantLinear(W4A4MXFP4QuantLinear):
    r"""W4A4 MXFP4 线性层，激活改走 quant_four_over_six_a5（46 自适应）量化。

    权重通路与 W4A4_MXFP4_DYNAMIC 完全一致（可直接复用其量化权重产物）；
    激活量化固定 bf16 输入 + 尾轴 32 对齐 + dst_type_max=4.0 的 46 自适应组合，
    mxfp4_scale_alg / mxfp4_dst_type_max 仅作用于权重。
    """

    def __init__(self, in_features, out_features, bias=True, weights=None, prefix=None, **kwargs):
        if in_features % 32 != 0:
            raise ParametersInvalid(
                f"W4A4MXFP4FourOverSixQuantLinear requires in_features to be 32-aligned, but got {in_features}."
            )
        super().__init__(in_features, out_features, bias, weights, prefix, **kwargs)

    def _quant_act_fp4(self, x):
        return _four_over_six_quant(x)


class W4A8HIF4MXFP8QuantLinear(W8A8QuantBaseLinear):
    """MXFP8 activations and preprocessed HiFloat4 weights with native quant matmul."""

    def __init__(self, in_features, out_features, bias=True, weights=None, prefix=None, **kwargs):
        weight = get_quant_weight(weights, f"{prefix}.weight")
        weight_scale = get_quant_weight(weights, f"{prefix}.weight_scale")
        if self._validate_weight_layout(weight, weight_scale) != (in_features, out_features):
            raise ParametersInvalid(f"Layer '{prefix}' W4A8_HIFP4_MXFP8 weight dimensions mismatch.")

        bias_fallback = kwargs.pop("bias_fallback", None)
        use_fallback = bias and not _has_quant_weight(weights, f"{prefix}.bias")
        if use_fallback and bias_fallback is None:
            raise ParametersInvalid(f"Layer '{prefix}' requires checkpoint bias or bias_fallback.")
        super().__init__(in_features, out_features, bias and not use_fallback, weights, prefix, **kwargs)
        if self.dtype not in (torch.float16, torch.bfloat16):
            raise ParametersInvalid("W4A8_HIFP4_MXFP8 requires float16 or bfloat16 output dtype.")
        if use_fallback:
            del self.bias
            self.register_buffer("bias", bias_fallback, persistent=False)
        self.is_dynamic = True
        # Keep ND checkpoint data on CPU outside Module._apply. NZ outputs cannot be
        # copied back to CPU, and packed FP32 scale words must never be dtype-cast.
        weight = weight.detach().contiguous()
        weight_scale = weight_scale.detach().contiguous()
        # FSDP1 may replace buffer.data directly. Share CPU storage, not the Tensor
        # object, so moving the registered buffer does not move the CPU backup.
        self.register_buffer("weight", weight, persistent=False)
        self.register_buffer("weight_scale", weight_scale, persistent=False)
        # self.bias stays in checkpoint layout for the next expert reload.
        self._matmul_bias = None
        if weight.device.type == "npu":
            self._prepare_on_device(weight, weight_scale, weight.device, self.dtype)
        else:
            self._cpu_weight = weight.detach()
            self._cpu_weight_scale = weight_scale.detach()

    def quant_matmul(self, x):
        if self.weight.device.type != "npu":
            raise ParametersInvalid("Move the W4A8_HIFP4_MXFP8 layer to NPU before forward.")
        if x.ndim == 0 or x.shape[-1] != self.input_feature:
            raise ParametersInvalid("W4A8_HIFP4_MXFP8 input last dimension must match in_features.")
        # FSDP may run forward immediately after moving/broadcasting raw buffers.
        if self.weight_scale.ndim == 2:
            self._prepare_on_device(self.weight, self.weight_scale, self.weight.device, self.dtype)
        shape = (*x.shape[:-1], self.output_feature)
        x = x.to(self.dtype).reshape(-1, self.input_feature)
        if self.mul_scale is not None:
            x = x * self.mul_scale.to(x.dtype)
        quantized, input_scale = torch_npu.npu_dynamic_mx_quant(x, dst_type=torch.float8_e4m3fn)
        # Omit group_sizes: PTA selects the fixed MXFP8/HiFloat4 groups (32/64).
        output = torch_npu.npu_quant_matmul(
            quantized,
            self.weight,
            self.weight_scale,
            offset=None,
            bias=self._matmul_bias,
            pertoken_scale=input_scale,
            x2_dtype=torch_npu.hifloat4_x2,
            pertoken_scale_dtype=torch_npu.float8_e8m0fnu,
            scale_dtype=torch_npu.hifloat4_scale,
            output_dtype=self.dtype,
            y_scale=None,
        )
        return output.reshape(shape)

    # pylint: disable=attribute-defined-outside-init
    def _apply(self, fn, recurse=True):
        # Probe a normal ND tensor; never pass the NZ weight or packed scale to fn.
        target = fn(torch.empty(0, device=self.weight.device, dtype=self.dtype))
        if target.device.type not in ("cpu", "npu"):
            raise ParametersInvalid("W4A8_HIFP4_MXFP8 supports CPU storage and NPU execution.")
        if target.dtype not in (torch.float16, torch.bfloat16):
            raise ParametersInvalid("W4A8_HIFP4_MXFP8 requires float16 or bfloat16 output dtype.")
        weight, weight_scale = self.weight, self.weight_scale
        bias, mul_scale = self.bias, self.mul_scale
        self.weight = self.weight_scale = None
        try:
            super()._apply(fn, recurse=recurse)
            self.weight, self.weight_scale = weight, weight_scale
            # Raw checkpoint scale is [N, K/64]; preprocess returns [K/64, N, 1].
            # Use the buffer FSDP synchronized, including on a same-device .to().
            if target.device.type == "cpu":
                if weight_scale.ndim == 2:
                    self._cpu_weight, self._cpu_weight_scale = (weight.detach().cpu(), weight_scale.detach().cpu())
                self.weight = self._cpu_weight.detach()
                self.weight_scale = self._cpu_weight_scale.detach()
                self._matmul_bias = None
            elif weight_scale.ndim == 2:
                self._prepare_on_device(weight, weight_scale, target.device, target.dtype)
            elif target.device != weight.device or (bias is not None and target.dtype != self.dtype):
                self._prepare_on_device(self._cpu_weight, self._cpu_weight_scale, target.device, target.dtype)
        except BaseException:
            # A failed preprocess must leave the old weight and its bias usable together.
            self.bias, self.mul_scale = bias, mul_scale
            self.weight, self.weight_scale = weight, weight_scale
            raise
        self.dtype = target.dtype
        return self

    def _prepare_on_device(self, weight, weight_scale, device, dtype):
        # On the FSDP path these buffers already hold rank 0's broadcast data.
        # cpu() shares storage for an ordinary CPU checkpoint.
        cpu_weight, cpu_scale = weight.detach().cpu(), weight_scale.detach().cpu()
        weight = weight.to(device=device)
        weight_scale = weight_scale.to(device=device)
        bias = self.bias
        if bias is not None:
            # WeightNz expects [1, N], and preprocess preserves the bias shape.
            if bias.ndim == 1:
                bias = bias.unsqueeze(0)
            bias = bias.to(device=device, dtype=dtype).contiguous()
        weight, weight_scale, _, out_bias = torch_npu.npu_weight_quant_preprocess(
            weight.contiguous().transpose(-2, -1),
            weight_scale.contiguous().unsqueeze(-1).transpose(-3, -2),
            x_dtype=torch.float8_e4m3fn,
            weight_dtype=torch_npu.hifloat4_x2,
            weight_scale_dtype=torch_npu.hifloat4_scale,
            bias=bias,
            x_scale_dtype=torch_npu.float8_e8m0fnu,
            k_group_size=-1,
        )
        self._cpu_weight, self._cpu_weight_scale = cpu_weight, cpu_scale
        self.weight, self.weight_scale, self._matmul_bias = weight, weight_scale, out_bias

    @staticmethod
    def _validate_weight_layout(weight, scale):
        if weight.ndim != 2 or weight.dtype != torch.uint8:
            raise ValueError("HiFloat4 weight must be uint8 [N, K/2].")
        rows, packed_k = weight.shape
        if rows <= 0 or packed_k <= 0 or packed_k % 32:
            raise ValueError("HiFloat4 weight must be nonempty with K divisible by 64.")
        if scale.dtype != torch.float32 or tuple(scale.shape) != (rows, packed_k // 32):
            raise ValueError("HiFloat4 weight_scale must be packed float32 [N, K/64].")
        if scale.device != weight.device:
            raise ValueError("HiFloat4 weight and weight_scale must be on the same device.")
        return packed_k * 2, rows


class _OnlineQuantLinearBase(nn.Module):
    def __init__(self, original_linear, dtype=torch.bfloat16):
        super().__init__()
        self.dtype = dtype
        self.input_feature = original_linear.in_features
        self.output_feature = original_linear.out_features
        self.is_dynamic = True
        self.mul_scale = None
        if original_linear.bias is not None:
            bias = original_linear.bias.data.to(dtype)
            self.register_buffer("bias", bias, persistent=False)
        else:
            self.bias = None

    @abstractmethod
    def quant_matmul(self, x):
        pass

    def forward(self, x):
        if x.ndim >= 3:
            return self._flatten_linear(x)
        output = self.quant_matmul(x)
        return output

    def _flatten_linear(self, x):
        x_reshpe = x.reshape(x.shape[:-1].numel(), -1)
        output = self.quant_matmul(x_reshpe)
        new_size = list(x.shape)[:-1]
        new_size.append(output.shape[1])
        return output.view(*new_size)


class W8A8OnlineQuantLinear(_OnlineQuantLinearBase):
    def __init__(self, original_linear, dtype=torch.bfloat16):
        super().__init__(original_linear, dtype)
        weight = original_linear.weight.data.npu().to(dtype)
        qweight, weight_scale = torch_npu.npu_dynamic_quant(weight)
        qweight = qweight.t().contiguous()
        weight_scale = weight_scale.squeeze().to(dtype)
        if dtype == torch.float16:
            weight_scale = weight_scale.to(torch.float32)
        self.register_buffer("weight", qweight, persistent=False)
        self.register_buffer("weight_scale", weight_scale, persistent=False)

    def quant_matmul(self, x):
        if x.dtype != self.dtype:
            x = x.to(self.dtype)
        x_int8, input_scale = torch_npu.npu_dynamic_quant(x)
        output = torch_npu.npu_quant_matmul(
            x_int8, self.weight, self.weight_scale, pertoken_scale=input_scale, output_dtype=self.dtype, bias=self.bias
        )
        return output


class W8A8MXFP8OnlineQuantLinear(_OnlineQuantLinearBase):
    def __init__(self, original_linear, dtype=torch.bfloat16):
        super().__init__(original_linear, dtype)
        weight = original_linear.weight.data.npu().to(dtype)
        weight_fp8, weight_scale_raw = torch_npu.npu_dynamic_mx_quant(weight, dst_type=torch_npu.float8_e4m3fn)
        weight_scale = weight_scale_raw.reshape(weight_scale_raw.shape[0], -1, 2)
        self.register_buffer("weight", weight_fp8, persistent=False)
        self.register_buffer("weight_scale", weight_scale, persistent=False)

    def quant_matmul(self, x):
        if x.dtype != self.dtype:
            x = x.to(self.dtype)
        x1, input_scale = torch_npu.npu_dynamic_mx_quant(x, dst_type=torch_npu.float8_e4m3fn)
        bias = (
            self.bias.to(torch.float32) if (self.bias is not None and self.bias.dtype != torch.float32) else self.bias
        )
        x2 = self.weight
        if x2.dtype != torch.float8_e4m3fn:
            x2 = torch_npu.npu_dtype_cast(x2, torch_npu.float8_e4m3fn)
        x2 = x2.transpose(0, 1)
        output = torch_npu.npu_quant_matmul(
            x1,
            x2,
            self.weight_scale.transpose(0, 1),
            scale_dtype=torch_npu.float8_e8m0fnu,
            pertoken_scale=input_scale,
            pertoken_scale_dtype=torch_npu.float8_e8m0fnu,
            bias=bias,
            output_dtype=self.dtype,
            group_sizes=[1, 1, 32],
        )
        return output


class W4A4MXFP4OnlineQuantLinear(_OnlineQuantLinearBase):
    def __init__(self, original_linear, dtype=torch.bfloat16, quant_config=None):
        super().__init__(original_linear, dtype)
        self.quant_config = quant_config or QuantConfig()
        self.timestep_config = self.quant_config.timestep_config or TimestepPolicyConfig()
        weight = original_linear.weight.data.npu().to(dtype)
        weight_fp4, weight_scale_raw = _dynamic_mx_quant(
            weight, dst_type=torch_npu.float4_e2m1fn_x2, quant_config=self.quant_config
        )
        weight_scale = weight_scale_raw.reshape(weight_scale_raw.shape[0], -1, 2)
        self.register_buffer("weight", weight_fp4, persistent=False)
        self.register_buffer("weight_scale", weight_scale, persistent=False)

    def _quant_act_fp4(self, x):
        return _dynamic_mx_quant(x, dst_type=torch_npu.float4_e2m1fn_x2, quant_config=self.quant_config)

    def _w4a4_matmul(self, x):
        x1, input_scale = self._quant_act_fp4(x)
        bias = (
            self.bias.to(torch.float32) if (self.bias is not None and self.bias.dtype != torch.float32) else self.bias
        )
        x2 = self.weight.transpose(0, 1)
        output = torch_npu.npu_quant_matmul(
            x1,
            x2,
            self.weight_scale.transpose(0, 1),
            scale_dtype=torch_npu.float8_e8m0fnu,
            x1_dtype=torch_npu.float4_e2m1fn_x2,
            x2_dtype=torch_npu.float4_e2m1fn_x2,
            pertoken_scale=input_scale,
            pertoken_scale_dtype=torch_npu.float8_e8m0fnu,
            bias=bias,
            output_dtype=self.dtype,
            group_sizes=MXFP4_GROUP_SIZES_W4A4,
        )
        return output

    def _w4a8_matmul(self, x):
        x1, input_scale = _dynamic_mx_quant(x, dst_type=torch_npu.float8_e4m3fn)
        bias = self.bias
        if bias is not None:
            bias = bias.to(torch.bfloat16)
            if len(bias.shape) == 1:
                bias = bias.unsqueeze(0)
        x2 = self.weight.transpose(0, 1)
        output = torch_npu.npu_quant_matmul(
            x1,
            x2,
            self.weight_scale.transpose(0, 1),
            scale_dtype=torch_npu.float8_e8m0fnu,
            x2_dtype=torch_npu.float4_e2m1fn_x2,
            pertoken_scale=input_scale,
            pertoken_scale_dtype=torch_npu.float8_e8m0fnu,
            bias=bias,
            output_dtype=self.dtype,
            group_sizes=MXFP4_GROUP_SIZES_W4A8,
        )
        return output

    def quant_matmul(self, x):
        if x.dtype != self.dtype:
            x = x.to(self.dtype)
        t_idx = TimestepManager.get_timestep_idx()
        strategy = self.timestep_config.get_strategy(t_idx, target="w4a4_linear")
        if strategy == "W4A8":
            return self._w4a8_matmul(x)
        return self._w4a4_matmul(x)


class W4A4MXFP4FourOverSixOnlineQuantLinear(W4A4MXFP4OnlineQuantLinear):
    r"""在线量化版 W4A4 MXFP4 + 46 自适应激活（quant_four_over_six_a5）。

    权重仍走 npu_dynamic_mx_quant 在线量化；仅 W4A4 路径的激活量化替换为 46 自适应算子，
    W4A8 时间步回退路径不变。
    """

    def __init__(self, original_linear, dtype=torch.bfloat16, quant_config=None):
        if original_linear.in_features % 32 != 0:
            raise ParametersInvalid(
                "W4A4MXFP4FourOverSixOnlineQuantLinear requires in_features to be 32-aligned, "
                f"but got {original_linear.in_features}."
            )
        super().__init__(original_linear, dtype=dtype, quant_config=quant_config)

    def _quant_act_fp4(self, x):
        return _four_over_six_quant(x)


class W4A4MXFP4DualOnlineQuantLinear(_OnlineQuantLinearBase):
    def __init__(self, original_linear, dtype=torch.bfloat16, quant_config=None):
        super().__init__(original_linear, dtype)
        self.quant_config = quant_config or QuantConfig()
        self.timestep_config = self.quant_config.timestep_config or TimestepPolicyConfig()
        weight = original_linear.weight.data.npu().to(dtype)
        weight_fp4, w_l0_scale, w_l1_scale = torch_npu.npu_dynamic_dual_level_mx_quant(weight, smooth_scale=None)
        w = torch_npu.npu_format_cast(weight_fp4.view(torch.int8), 29, customize_dtype=torch.int8)
        s = w_l1_scale.reshape(w_l1_scale.shape[0], -1, 2).contiguous()
        ds = w_l0_scale.reshape(w_l0_scale.shape[0], -1).transpose(0, 1).contiguous()
        ms = torch.ones(self.input_feature, dtype=torch.bfloat16, device=weight.device)
        self.register_buffer("weight", w, persistent=False)
        self.register_buffer("weight_scale", s, persistent=False)
        self.register_buffer("weight_dual_scale", ds, persistent=False)
        self.mul_scale = ms

    def _w4a4_matmul(self, x):
        x1, l0_scale, l1_scale = torch_npu.npu_dynamic_dual_level_mx_quant(x, smooth_scale=self.mul_scale)
        bias = (
            self.bias.to(torch.float32) if (self.bias is not None and self.bias.dtype != torch.float32) else self.bias
        )
        output = torch_npu.npu_dual_level_quant_matmul(
            x1,
            self.weight,
            l0_scale,
            self.weight_dual_scale,
            l1_scale,
            self.weight_scale,
            bias=bias,
            output_dtype=self.dtype,
        )
        return output

    def _w4a8_matmul(self, x):
        x1, input_scale = _dynamic_mx_quant(x, dst_type=torch_npu.float8_e4m3fn)
        bias = self.bias
        if bias is not None:
            bias = bias.to(torch.bfloat16)
            if len(bias.shape) == 1:
                bias = bias.unsqueeze(0)
        x2 = self.weight.transpose(0, 1)
        output = torch_npu.npu_quant_matmul(
            x1,
            x2,
            self.weight_scale.transpose(0, 1),
            scale_dtype=torch_npu.float8_e8m0fnu,
            x2_dtype=torch_npu.float4_e2m1fn_x2,
            pertoken_scale=input_scale,
            pertoken_scale_dtype=torch_npu.float8_e8m0fnu,
            bias=bias,
            output_dtype=self.dtype,
            group_sizes=MXFP4_GROUP_SIZES_W4A8,
        )
        return output

    def quant_matmul(self, x):
        if x.dtype != self.dtype:
            x = x.to(self.dtype)
        t_idx = TimestepManager.get_timestep_idx()
        strategy = self.timestep_config.get_strategy(t_idx, target="w4a4_linear")
        if strategy == "W4A8":
            return self._w4a8_matmul(x)
        return self._w4a4_matmul(x)
