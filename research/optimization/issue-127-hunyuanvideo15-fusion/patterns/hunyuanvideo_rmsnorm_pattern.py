#!/usr/bin/env python
# coding=utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""魔乐社区 HunyuanVideo 1.5 的 qk RMSNorm 融合。

模型源码(hyvideo/models/transformers/modules/norm_layers.py, RMSNorm.forward):

    output = self._norm(x.float()).type_as(x)
    if hasattr(self, "weight"):
        output = output * self.weight

展开成图是:

    npu._npu_dtype_cast(x, f32) -> pow(2) -> mean(-1, keepdim) -> +eps -> rsqrt
    -> *x(f32) -> aten._to_copy(降回输入精度) -> *weight(权重乘法)

与仓库既有的三个 rms_norm pattern(rms_norm / wan_rmsnorm / minimax_h3_rmsnorm)的区别:
既有 pattern 都是「权重乘法在 fp32 域、之后才降转」, 本形态是「先降转、再乘权重」, 图不同,
因此互不冲突, 注册顺序无要求(实测既有 rms_norm pattern 命中不到这条链)。

命中规模: qk_norm_layer 在 double stream block 里作用于 img/model 的 q 与 k 共 4 处,
54 个 block 即 216 处/前向。

算子拼写说明: 本仓库的 pattern 由 PatternMatchPass 用 select_custom_decomp_table()(空表)
追踪, 不做任何分解, 所以 pattern 里必须写出与目标图**逐字相同**的算子 —— 用 .float()/
.type_as() 会追踪成 aten._to_copy, 而模型源码的 x.float() 在 torch_npu 下是
npu._npu_dtype_cast, 两者匹配不上。此处按目标图写成显式算子。

推理前提: pattern_matcher 要求 pattern 节点的 user 数与图中该节点**完全相等**
(_TargetArgsExpr._match -> _match_users)。梯度模式下 AOTAutograd 会把归一化结果
额外作为前向图的输出(反传算 weight 的梯度要用它), _to_copy 因此有两个 user, 匹配会被
以 multiple_users 拒绝; 在 torch.no_grad() 下前向图没有这个额外输出, pattern 正常命中。
MindIE-SD 的推理链路即运行在 no_grad / inference_mode 下, 故按此前提注册本 pattern。

替换为 torch_npu.npu_rms_norm(x, weight, epsilon)[0]。与模型原写法相比, 归一化后的权重
乘法由融合算子在 fp32 域完成(模型是先降转成低精度再乘), 属于精度提升方向; 实测差异在低精度
的 1 个 ULP 量级, 测试按该 ULP 阈值比对。

此处实测环境: Ascend 910B4 / CANN 9.1.0 / torch & torch_npu 2.9.0。
"""

import torch

try:
    from mindiesd.compilation.passes.register_pattern_to_pass import PatternBase
except ModuleNotFoundError:
    from abc import ABC

    class PatternBase(ABC):
        """Fallback base class when MindIE-SD/torch_npu is unavailable on CPU."""

npu_available = (
    hasattr(torch, "npu")
    and hasattr(torch.npu, "is_available")
    and torch.npu.is_available()
)
if npu_available:
    import torch_npu


def create(dtype, epsilon=1e-6):
    class HunyuanVideoRmsNormPattern(PatternBase):
        @staticmethod
        def name():
            return __class__.__name__ + f"-{dtype}"

        @staticmethod
        def inputs():
            hidden_states = torch.empty(2, 2, 2, 128, dtype=dtype, device="meta")
            weight = torch.empty(128, dtype=dtype, device="meta")
            return [hidden_states, weight]

        @staticmethod
        def pattern(hidden_states, weight):
            def func(hidden_states, weight):
                input_dtype = hidden_states.dtype
                hidden_states_fp32 = torch.ops.npu._npu_dtype_cast.default(hidden_states, torch.float32)
                variance = torch.ops.aten.pow.Tensor_Scalar(hidden_states_fp32, 2)
                variance = torch.ops.aten.mean.dim(variance, [-1], True)
                variance_eps = torch.ops.aten.add.Tensor(variance, epsilon)
                rsqrt = torch.ops.aten.rsqrt.default(variance_eps)
                normalized = torch.ops.aten.mul.Tensor(hidden_states_fp32, rsqrt)
                normalized_cast = torch.ops.aten._to_copy.default(
                    normalized,
                    dtype=input_dtype,
                    layout=torch.strided,
                    device=hidden_states.device,
                )
                return torch.ops.aten.mul.Tensor(normalized_cast, weight)

            return func(hidden_states, weight)

        @staticmethod
        def replacement(hidden_states, weight):
            def func(hidden_states, weight):
                return torch_npu.npu_rms_norm(hidden_states, weight, epsilon=epsilon)[0]

            return func(hidden_states, weight)

    return HunyuanVideoRmsNormPattern


HunyuanVideoRmsNormPatternGroup = [
    create(torch.bfloat16, epsilon=1e-6),
    create(torch.float16, epsilon=1e-6),
]
