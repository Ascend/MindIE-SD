# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""CPU contracts for custom and Ref attention on Ulysses packets."""

import importlib
import sys

import pytest

torch = pytest.importorskip("torch")


def make_inputs():
    shape = (1, 68, 4, 2)
    query = (torch.arange(torch.tensor(shape).prod()).reshape(shape) / 64).to(torch.bfloat16)
    return query, query * 2, query * 0.5


def call(producer, state, **options):
    query, key, value = make_inputs()
    return producer.entry(
        query,
        key,
        value,
        [{"start": 4, "latent_shape": [1, 8, 16]}],
        chunking=2,
        used_len=132,
        state=state,
        return_stats=True,
        **options,
    )


@pytest.mark.parametrize("overlap", [False, True])
def test_post_ulysses_attention_receives_unpadded_packets(producer, fake_npu, monkeypatch, overlap):
    if overlap:
        fake_npu.install(producer.modules["pipeline"], monkeypatch, trace_collectives=True)
    state = producer.modules["state"].ParallelState(quantized_comm=False, group=producer.group, overlap_comm=overlap)
    inputs = make_inputs()
    chunks = []

    def attention(chunk, total, *packets):
        assert total == 2
        chunks.append(chunk)
        for packet, tensor in zip(packets, inputs):
            expected = torch.cat((tensor[:, :, chunk : chunk + 1], tensor[:, :, chunk + 2 : chunk + 3]), dim=1)
            assert packet.dtype == torch.bfloat16 and packet.is_contiguous()
            torch.testing.assert_close(packet, expected[:, :132], rtol=0, atol=0)
        if overlap:
            assert fake_npu.current[0].name == "compute0"
        return packets[2]

    output, stats = call(producer, state, post_ulysses_attention=attention)
    expected = inputs[2].clone()
    expected[:, 64:, 2:] = 0
    torch.testing.assert_close(output, expected, rtol=0, atol=0)
    assert chunks == [0, 1]
    assert [event[0] for event in producer.events] == ["a2a"] * 8
    assert stats["tally"]["allreduce"] == 0
    assert not producer.layers.calls


@pytest.mark.parametrize("pre_rearranged", [False, True])
def test_distributed_ref_attention_restores_packet_order(request, monkeypatch, pre_rearranged):
    sparse_module = importlib.import_module("mindiesd.layers.flash_attn.sparse_flash_attn")
    plan_module = importlib.import_module("mindiesd.rf_attention")
    rf_v2 = importlib.import_module("mindiesd.layers.flash_attn.sparse_flash_attn_rf_v2")
    producer = request.getfixturevalue("producer")
    monkeypatch.setitem(sys.modules, rf_v2.__name__, rf_v2)
    state = producer.modules["state"].ParallelState(quantized_comm=False, group=producer.group)
    video_spans = [{"start": 4, "latent_shape": [1, 8, 16]}]
    image_spans = [{"start": 0, "latent_shape": [2, 2]}]
    plan = plan_module.build_rf_attention_plan(video_spans, 132)
    assert not torch.equal(plan.inverse, torch.arange(132))
    inputs = make_inputs()
    calls = []

    def sparse_attention(*packets, **options):
        chunk = len(calls)
        for packet, tensor in zip(packets, inputs):
            expected = torch.cat((tensor[:, :, chunk : chunk + 1], tensor[:, :, chunk + 2 : chunk + 3]), dim=1)
            expected = expected[:, :132]
            if pre_rearranged:
                expected = expected.index_select(1, plan.inverse)
            torch.testing.assert_close(packet, expected, rtol=0, atol=0)
        assert options["video_spans"] == video_spans
        assert options["image_spans"] == image_spans
        assert options["image_sparsity"] == 0.5
        assert options["head_num"] == 1
        calls.append(options)
        return packets[2]

    monkeypatch.setattr(sparse_module, "sparse_attention", sparse_attention)
    output, stats = call(producer, state, pre_rearranged=pre_rearranged, image_spans=image_spans, image_sparsity=0.5)
    expected = inputs[2].clone()
    expected[:, 64:, 2:] = 0
    torch.testing.assert_close(output, expected, rtol=0, atol=0)
    assert len(calls) == 2 and stats["tally"]["a2a_calls"] == 8


@pytest.mark.parametrize(
    "options,quantized_comm,message",
    [
        ({"image_spans": []}, False, "must be provided together"),
        ({"image_sparsity": 0.5}, False, "must be provided together"),
        ({"image_spans": [], "image_sparsity": True}, False, "must be a number"),
        ({"image_spans": [], "image_sparsity": "0.5"}, False, "must be a number"),
        ({"image_spans": [], "image_sparsity": 1.1}, False, "must be a number"),
        (
            {"image_spans": [{"start": 0}], "image_sparsity": 0.5},
            True,
            "Distributed Ref sparsity requires",
        ),
        (
            {"pre_rearranged": True, "post_ulysses_attention": object()},
            False,
            "Custom packet attention requires",
        ),
    ],
)
def test_packet_attention_rejects_invalid_options_before_exchange(producer, options, quantized_comm, message):
    state = producer.modules["state"].ParallelState(quantized_comm=quantized_comm, group=producer.group)
    with pytest.raises(ValueError, match=message):
        call(producer, state, **options)
    assert not producer.events
    assert state.last_call_stats is None
