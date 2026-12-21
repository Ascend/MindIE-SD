# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All Rights Reserved.
# MindIE-SD is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.
"""Assemble a cached chain and schedule forward, compute and reverse work per round."""

from dataclasses import dataclass

from . import _layers
from .comm import CommunicationCounts, Transport
from .consumer import Consumer, RainFusionConsumer, PlaceholderConsumer, PlaceholderMixConsumer
from .cp_strategy import RingStrategy, NoCPStrategy, CPStrategy, HeadInputs, PlaceholderStrategy
from .distributed_quant import (
    DistributedQuantizer,
    AttentionTensor,
    MixQuantizer,
    PlaceholderMixQuantizer,
    PlaceholderQuantizer,
    QKVScales,
)
from .geometry import build_pool_mapping, derive_plan
from .packet import MixWire, PacketFields, PacketWire, PlaceholderWire, derive_packet_layout
from .topology import validate_ring_topology, get_heads_for_round, restore_output_heads, select_heads_by_destination


@dataclass(frozen=True)
class PipelineComponents:
    quantizer: DistributedQuantizer
    wire: PacketWire
    strategy: CPStrategy
    consumer: Consumer


def select_pipeline_components(config, state):
    """Choose classes before deriving geometry; do not construct a chain on rejection."""
    if config.sparse_type != "rf_v3":
        raise NotImplementedError(f"unsupported consumer: {config.sparse_type}")
    if config.precision == "mix" and state.quantized_comm and state.bsa_backend == "eagle":
        if state.ring_degree > 1:
            validate_ring_topology(config, state.group, state.cp_group)
            return MixQuantizer, MixWire, RingStrategy, RainFusionConsumer
        if config.cp_size != 1:
            raise NotImplementedError("KV AllGather is not registered")
        return MixQuantizer, MixWire, NoCPStrategy, RainFusionConsumer
    if config.precision == "placeholder":
        if state.quantized_comm:
            raise ValueError("placeholder mode exchanges BF16; set quantized_comm=False")
        return PlaceholderQuantizer, PlaceholderWire, PlaceholderStrategy, PlaceholderConsumer
    if config.precision == "placeholder_mix":
        if not state.quantized_comm:
            raise ValueError("placeholder_mix requires quantized_comm=True")
        if config.cp_size != 1:
            raise NotImplementedError("placeholder_mix does not exchange CP summaries")
        return PlaceholderMixQuantizer, MixWire, PlaceholderStrategy, PlaceholderMixConsumer
    raise NotImplementedError(
        f"No strategy/quantizer/consumer is registered for {config.precision}, "
        f"U={config.ulysses_size}, CP={config.cp_size}, backend={state.bsa_backend!r}"
    )


def build_chain(config, state, *, device):
    quantizer_cls, wire_cls, strategy_cls, consumer_cls = select_pipeline_components(config, state)
    # The communication-only path also uses the caller's RF-ordered input layout.
    consumer_cls.validate_layout(config)
    transport = Transport(state.group)
    if config.precision != "placeholder":
        mapping = build_pool_mapping(config)
        plan = derive_plan(config, quant_block_size=quantizer_cls.quant_block_size, pool_mapping=mapping)
        layout = derive_packet_layout(
            local_seq_len=config.local_seq_len,
            dim=config.dim,
            num_scale_values=plan.quant_blocks,
            max_live_cells=max(map(len, mapping.cell_ids)),
        )
        quantizer = quantizer_cls(plan)
        if config.precision == "placeholder_mix":
            strategy = strategy_cls()
            consumer = consumer_cls(plan, pool_capacity=layout.pool_capacity, device=device)
        else:
            strategy = (
                strategy_cls(plan, quantizer, state, transport)
                if strategy_cls is RingStrategy
                else strategy_cls(plan, quantizer)
            )
            consumer = consumer_cls.for_attention(
                plan, pool_capacity=layout.pool_capacity, device=device, attention_backend=_layers.eqbsa
            )
        components = PipelineComponents(quantizer, wire_cls(layout), strategy, consumer)
    else:
        plan = derive_plan(config, quant_block_size=quantizer_cls.quant_block_size)
        components = PipelineComponents(quantizer_cls(), wire_cls(), strategy_cls(), consumer_cls())
    return Chain(plan, components, transport)


def run_head_pipeline(*, transport, plan, pack_forward_inputs, compute_head_into_output, output):
    """Reuse one output buffer after each reverse exchange has returned its head."""
    cfg = plan.config
    head_output_buffer = output.new_empty((cfg.ulysses_size, cfg.local_seq_len, cfg.dim))
    for round_id in plan.round_ids:
        packets = pack_forward_inputs(round_id)
        received = transport.a2a_forward(packets)
        compute_head_into_output(round_id, received, head_output_buffer)
        returned = transport.a2a_reverse(head_output_buffer)
        restore_output_heads(output, round_id, cfg.num_rounds, returned)
    return output


class Chain:
    def __init__(self, plan, components, transport):
        self.plan = plan
        self._components = components
        self.transport = transport
        rounds = plan.config.num_rounds
        self.expected_counts = CommunicationCounts(
            components.strategy.expected_max_reductions,
            rounds * components.wire.packets_per_round,
            rounds,
            rounds if components.strategy.hops_per_head else 0,
            rounds * components.strategy.hops_per_head,
        )

    def diagnostics(self):
        return {
            "engine": type(self._components.strategy).__name__,
            "plan": self.plan,
            "mask": self._components.consumer.mask_type,
        }

    def _pack_forward_inputs(self, round_id, quantized, pool_sums):
        heads = get_heads_for_round(round_id, self.plan.config.num_rounds)
        payload = quantized.payload
        scales = quantized.scales_to_send
        q_sum, k_sum = pool_sums

        def select_packet_fields(values, scale, pool_sum=None):
            # BSND payloads and [cells,H,D] sums have H at axis 1 after dropping B.
            # Transmitted scale tables already have H first.
            return PacketFields(
                payload=select_heads_by_destination(values[0], heads, head_dim=1),
                scale=None if scale is None else select_heads_by_destination(scale, heads, head_dim=0),
                pool_sum=None if pool_sum is None else select_heads_by_destination(pool_sum, heads, head_dim=1),
            )

        return self._components.wire.pack_for_a2a(
            q=select_packet_fields(payload.q, scales.q, q_sum),
            k=select_packet_fields(payload.k, scales.k, k_sum),
            v=select_packet_fields(payload.v, scales.v),
        )

    def _restore_head_inputs(self, round_id, received, quantized):
        components = self._components
        head_id = self.plan.owned_head_ids[round_id]
        q, k, v = components.wire.unpack_after_a2a(received)
        received_scales = QKVScales(q=q.scale, k=k.scale, v=v.scale)
        scales = components.quantizer.restore_quant_scales(received_scales, quantized.retained_scales, head_id)
        q_summary, k_summary = components.consumer.reconstruct_pool_means(q.pool_sum, k.pool_sum)
        return HeadInputs(
            format=quantized.format,
            round_id=round_id,
            head_id=head_id,
            q=AttentionTensor(q.payload, scales.q),
            k=AttentionTensor(k.payload, scales.k),
            v=AttentionTensor(v.payload, scales.v),
            q_summary=q_summary,
            k_summary=k_summary,
        )

    def run(self, q, k, v, *, sparsity, scale, inner_precise):
        components = self._components
        counts_before_layer = self.transport.get_communication_counts()
        local = components.quantizer.prepare_local_quantization(q, k, v)
        aligned_quant_stats = components.strategy.align_quant_stats(local.stats, self.transport)
        quantized = components.quantizer.finalize_quantization(local, aligned_quant_stats)
        if quantized.format != self.plan.config.precision:
            raise ValueError("quantizer format differs from the requested format")
        pool_sums = components.consumer.compute_local_pool_sums(q, k)

        def compute_head_into_output(round_id, received, head_output_buffer):
            head = self._restore_head_inputs(round_id, received, quantized)
            head_context = components.strategy.prepare_head_context(head, self.transport)
            mask = components.consumer.build_mask(
                head_context.q_summary, head_context.full_k_summary, sparsity=sparsity, scale=scale
            )
            components.strategy.compute_head(
                head_context,
                mask,
                components.consumer,
                head_output_buffer,
                scale=scale,
                inner_precise=inner_precise,
            )

        output = run_head_pipeline(
            transport=self.transport,
            plan=self.plan,
            pack_forward_inputs=lambda round_id: self._pack_forward_inputs(round_id, quantized, pool_sums),
            compute_head_into_output=compute_head_into_output,
            output=q.new_empty(q.shape),
        )
        layer_counts = self.transport.get_communication_counts().delta(counts_before_layer)
        layer_counts.check(self.expected_counts)
        return output, layer_counts
