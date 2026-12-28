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

"""MHMoE full forward: composes split/route/experts/merge for the fused entry."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from .fused_ops import (
    _validate_modality_group_sizes,
    experts_forward_full,
    merge_linear_exchange,
    split_linear_exchange,
)
from .parallel import local_mh_config, resolve_topology
from .routing import route_heads_fused
from .stage_timer import moe_stage
from .weights import MHMoEWeights


def full_forward(
    hidden_states: torch.Tensor,
    weights: MHMoEWeights,
    *,
    modality_group_sizes: object = None,
    token_state: dict | None = None,
) -> torch.Tensor:
    """Run split linear, HEAD exchange, routing, experts, exchange back and merge.

    ``hidden_states`` is the ``[T, hidden_size]`` BF16 pre-norm output and
    ``weights`` is the validated bundle from
    :func:`mindiesd.prepare_mhmoe_weights` (which already holds the static
    split/merge/router/routed/shared/modality weights and the HEAD-parallel
    topology).  ``modality_group_sizes`` carries the per-request modality
    token counts -- ``N_modality`` entries whose sum equals ``T``; it must be
    ``None`` when the layer has no ``modality_expert``.
    """

    if not isinstance(weights, MHMoEWeights):
        raise TypeError(f"weights must be an MHMoEWeights from prepare_mhmoe_weights, got {type(weights).__name__}")
    if not isinstance(hidden_states, torch.Tensor):
        raise TypeError(f"hidden_states must be a torch.Tensor, got {type(hidden_states).__name__}")
    config = weights.config
    parallel_config = weights.parallel_config
    if hidden_states.ndim != 2 or hidden_states.shape[-1] != config.hidden_size:
        raise ValueError(f"hidden_states must be [T, {config.hidden_size}], got shape {tuple(hidden_states.shape)}")
    if hidden_states.dtype != torch.bfloat16:
        raise ValueError(f"hidden_states must be torch.bfloat16, got {hidden_states.dtype}")
    if hidden_states.device != weights.device:
        raise ValueError(f"hidden_states is on {hidden_states.device}, weights are on {weights.device}")
    if token_state is not None and not isinstance(token_state, dict):
        raise TypeError(f"token_state must be a dict or None, got {type(token_state).__name__}")

    head_parallel = parallel_config.head_parallel_size > 1
    if token_state is not None and not head_parallel:
        raise ValueError("token_state is only supported with HEAD parallel (head_parallel_size > 1)")

    shared_expert = weights.shared_expert
    modality_expert = weights.modality_expert
    stacked_experts = weights.stacked_experts
    if modality_expert is not None and shared_expert is None:
        raise ValueError("modality_expert requires shared_expert in the prepared weights")
    modality_count = 0 if modality_expert is None else int(modality_expert.w_fc1.shape[0])
    # Validate dynamic modality counts before any exchange communication.
    groups = _validate_modality_group_sizes(modality_count, modality_group_sizes, int(hidden_states.shape[0]))
    if stacked_experts is not None and stacked_experts.w_fc1.device != hidden_states.device:
        raise ValueError(
            f"shared_expert weights are on {stacked_experts.w_fc1.device}, expected {hidden_states.device}"
        )

    if head_parallel:
        topology = resolve_topology(config, parallel_config)
        local_cfg = local_mh_config(config, parallel_config)
    else:
        topology = None
        local_cfg = config

    exchange_state = None
    if topology is not None:
        with moe_stage("split_alltoall"):
            x_local, exchange_state = split_linear_exchange(
                hidden_states,
                weights.split_weight,
                weights.split_bias,
                topology,
                config,
                token_state=token_state,
            )
        if tuple(x_local.shape[1:]) != (local_cfg.num_heads, local_cfg.head_dim):
            raise ValueError(
                f"split exchange output must be [T_ex, {local_cfg.num_heads}, {local_cfg.head_dim}], "
                f"got shape {tuple(x_local.shape)}"
            )
    else:
        with moe_stage("split_alltoall"):
            x_local = F.linear(hidden_states, weights.split_weight, weights.split_bias).view(
                hidden_states.shape[0], local_cfg.num_heads, local_cfg.head_dim
            )

    with moe_stage("router_topk"):
        topk_probs, topk_indices = route_heads_fused(
            x_local,
            weights.router_weight,
            config=local_cfg,
            expert_bias=weights.expert_bias,
        )

    with moe_stage("local_ffn"):
        output_local, out_shared = experts_forward_full(
            x_local,
            topk_probs,
            topk_indices,
            local_cfg,
            weights.gate_weight,
            weights.up_weight,
            weights.down_weight,
            x_shared=hidden_states if stacked_experts is not None else None,
            shared_spec=stacked_experts,
            modality_group_sizes=groups,
            quantized=weights.quantized,
        )

    with moe_stage("alltoall_merge"):
        if topology is not None:
            output = merge_linear_exchange(
                output_local,
                weights.merge_weight,
                weights.merge_bias,
                topology,
                exchange_state,
                config,
            )
        else:
            output = F.linear(
                output_local.reshape(hidden_states.shape[0], config.split_merge_dim),
                weights.merge_weight,
                weights.merge_bias,
            )
    if out_shared is not None:
        output = output + out_shared
    return output


__all__ = ["full_forward"]
