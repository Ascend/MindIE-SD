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

"""HunyuanVideo 1.5 QK 配对 RoPE 融合:
两个共享同一份 cos/sin 的 npu_rotary_mul(half) -> rotary_position_embedding_qk
-> aclnnApplyRotaryPosEmb(单次下发同时旋转 q 与 k)。

为什么是匹配 npu_rotary_mul 而不是分解链:
    注意力块里 q 与 k 各自走一遍 rope, 单张量的 rope pattern(如 wan_rope_pattern)
    会先把两条分解链分别融合成 npu_rotary_mul。本 pattern 因此注册在它们**之后**,
    匹配的是融合产物本身 —— 两个共用 cos/sin 的 npu_rotary_mul 节点。若注册在之前,
    两条分解链会先被本 pattern 吃掉, 反而挡掉单张量融合。

    四路输入的 dtype 都按 pattern 的 dtype 注册: 单张量 rope pattern 的产物
    npu_rotary_mul 的 q/k 与 cos/sin 同精度时才会命中(见 inputs())。

注册顺序要求(见 passes/__init__.py):
    必须在所有单张量 rope pattern(enable_rope / enable_wan_rope /
    enable_minimax_h3_rope / enable_qwen_rope)与 wan_residual_gate 之后注册。

原地语义与安全守卫:
    aclnnApplyRotaryPosEmb 是原地算子, 且其 schema 被声明为纯函数, tracer 看不到这次改写;
    追踪替换图时 torch 又会把 aten.clone 当 no-op 删掉(pattern_matcher.fwd_only ->
    remove_noop_ops)。因此本 pattern 通过 `extra_check(match)` 将配对替换严格限制在
    **无外部别名且可证明为图内新产出的非输入节点**上:
    1) `q` 与 `k` 必须是不同的 `torch.fx.Node`, 且不能是 `placeholder` / `get_attr`;
    2) 两者及沿 view/alias 链回溯到的上游节点均不得有其它消费者, 且不得追溯到图输入或模块属性;
    3) 任一条件无法证明时拒绝替换, 保留原始无原地改写的 `npu_rotary_mul` 子图。

受算子契约限制, 只有 rotated_half + BSND(head_first=False)+ head dim 64/128 才会真正
落到 aclnnApplyRotaryPosEmb; 其它形态由 rotary_position_embedding_qk 自行回退, 因此本
pattern 一律按 rotated_half + head_first=False 注册。此处实测环境: Ascend 910B4 /
CANN 9.1.0 / torch_npu 2.9.0。
"""

import operator

import torch
import torch._inductor.pattern_matcher as pm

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
    import torch_npu  # noqa: F401

    import mindiesd


# Operations that may return a view/alias sharing storage with their input tensor.
_ALIAS_TARGET_NAMES = frozenset({
    "alias",
    "as_strided",
    "broadcast_to",
    "chunk",
    "contiguous",
    "detach",
    "diagonal",
    "expand",
    "getitem",
    "movedim",
    "narrow",
    "permute",
    "reshape",
    "select",
    "slice",
    "split",
    "split_with_sizes",
    "squeeze",
    "swapaxes",
    "swapdims",
    "t",
    "transpose",
    "unbind",
    "unsqueeze",
    "view",
})


def _is_alias_or_view_node(node: torch.fx.Node) -> bool:
    if node.op == "call_method":
        return str(node.target) in _ALIAS_TARGET_NAMES
    if node.op != "call_function":
        return False
    if node.target is operator.getitem:
        return True
    target_name = getattr(node.target, "__name__", str(node.target))
    # Handle OpOverload names such as "aten.view.default" or "aten.slice.Tensor".
    parts = [part for part in str(target_name).replace("::", ".").split(".") if part]
    return any(part in _ALIAS_TARGET_NAMES for part in parts)


def _is_non_aliased_internal_node(node: torch.fx.Node, consumer_node: torch.fx.Node) -> bool:
    """Return True only when mutating `node` in-place cannot affect graph inputs or other users."""
    if not isinstance(node, torch.fx.Node):
        return False
    current = node
    expected_user = consumer_node
    visited = set()
    while True:
        if current in visited:
            return False
        visited.add(current)
        if current.op in ("placeholder", "get_attr", "output"):
            return False
        if len(current.users) != 1 or expected_user not in current.users:
            return False
        if not _is_alias_or_view_node(current):
            # Reached a fresh tensor-producing op whose sole consumer chain is `consumer_node`.
            return current.op in ("call_function", "call_method", "call_module")
        if not current.args or not isinstance(current.args[0], torch.fx.Node):
            return False
        expected_user = current
        current = current.args[0]


def is_safe_inplace_qk_match(match) -> bool:
    """Guard paired QK RoPE replacement against mutating graph inputs or aliased tensors."""
    matched_nodes = list(getattr(match, "nodes", ()))
    q_node = match.kwargs.get("q")
    k_node = match.kwargs.get("k")
    if not isinstance(q_node, torch.fx.Node) or not isinstance(k_node, torch.fx.Node):
        return False
    if q_node is k_node:
        return False

    q_consumers = [n for n in matched_nodes if q_node in n.all_input_nodes]
    k_consumers = [n for n in matched_nodes if k_node in n.all_input_nodes]
    if len(q_consumers) != 1 or len(k_consumers) != 1:
        return False
    if q_consumers[0] is k_consumers[0]:
        return False

    return (
        _is_non_aliased_internal_node(q_node, q_consumers[0])
        and _is_non_aliased_internal_node(k_node, k_consumers[0])
    )


def create(dtype):
    class HunyuanVideoQkRopePattern(PatternBase):
        @staticmethod
        def name():
            return __class__.__name__ + f"-{dtype}"

        @staticmethod
        def inputs():
            # 只需形状/dtype 正确即可, 用来追踪 pattern 与 replacement。
            q = torch.empty(1, 16, 40, 128, dtype=dtype, device="meta")
            k = torch.empty(1, 16, 40, 128, dtype=dtype, device="meta")
            cos = torch.empty(1, 16, 1, 128, dtype=dtype, device="meta")
            sin = torch.empty(1, 16, 1, 128, dtype=dtype, device="meta")
            return [q, k, cos, sin]

        @staticmethod
        def pattern(q, k, cos, sin):
            def func(q, k, cos, sin):
                # torch_npu.npu_rotary_mul(x, cos, sin, "half"), 见 rope_pattern 的替换产物
                q_out = torch.ops.npu.npu_rotary_mul.default(q, cos, sin, "half")
                k_out = torch.ops.npu.npu_rotary_mul.default(k, cos, sin, "half")
                return q_out, k_out

            return func(q, k, cos, sin)

        @staticmethod
        def extra_check(match) -> bool:
            return is_safe_inplace_qk_match(match)

        @staticmethod
        def replacement(q, k, cos, sin):
            # pattern_matcher 是按位置把占用位映射到形参名的, 而这里两个 npu_rotary_mul 结构完全
            # 相同, matcher 把它们与 pattern 的两个节点对应到哪一边并无保证(实测会出现 q、k 对调)。
            # replacement 对两个张量的处理完全对称 —— 同一个算子、同一份 cos/sin, 输出顺序也跟着
            # 一起对调 —— 所以两种对应关系的结果一致。
            def func(q, k, cos, sin):
                return mindiesd.rotary_position_embedding_qk(
                    q, k, cos, sin,
                    rotated_mode="rotated_half",
                    head_first=False,
                    fused=True,
                )

            return func(q, k, cos, sin)

    return HunyuanVideoQkRopePattern


HunyuanVideoQkRopePatternGroup = [create(torch.bfloat16), create(torch.float32)]


def register_safe_qk_rope_patterns(pattern_pass, trace_fn=None):
    """Register HunyuanVideoQkRopePatternGroup with `extra_check` enforced on every match."""
    from mindiesd.compilation._custom_decomposition import select_custom_decomp_table

    if trace_fn is None:
        def trace_fn(fn, args):
            return pm.fwd_only(
                fn=fn,
                args=args,
                run_functional_passes=True,
                get_decomp_fn=select_custom_decomp_table,
            )

    for pattern_cls in HunyuanVideoQkRopePatternGroup:
        pm.register_replacement(
            pattern_cls.pattern,
            pattern_cls.replacement,
            pattern_cls.inputs(),
            trace_fn,
            pattern_pass.patterns,
            extra_check=pattern_cls.extra_check,
        )
