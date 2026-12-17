# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All Rights Reserved.
# MindIE-SD is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Public entry compatibility with RF first-frame protection and VSA2 routing."""

import importlib
import inspect
from unittest.mock import patch

import pytest
import torch
from torch.nn import functional

PUBLIC = importlib.import_module("mindiesd.layers.flash_attn.sparse_flash_attn")
DISPATCH = importlib.import_module("mindiesd.layers.flash_attn.vsa2.dispatch")
LEGACY_PARAMETERS = (
    "q k v attn_mask scale is_causal head_num input_layout inner_precise sparse_type "
    "txt_len block_size latent_shape_q latent_shape_k video_spans keep_sink keep_recent "
    "cdf_threshold sparsity precision mxfp4_dst_type_max mxfp4_scale_alg bsa_backend "
    "exec_kernel pre_rearranged image_spans image_sparsity"
).split()


def test_legacy_positional_parameters_and_vsa2_keywords():
    signature = inspect.signature(PUBLIC.sparse_attention)
    positional = [p.name for p in signature.parameters.values() if p.kind == p.POSITIONAL_OR_KEYWORD]
    assert positional[: len(LEGACY_PARAMETERS)] == LEGACY_PARAMETERS
    values = [object() for _ in LEGACY_PARAMETERS]
    options = dict(vsa2_model="wan", vsa2_enabled=False, step_index=0, num_inference_steps=50)
    bound = signature.bind(*values, **options)
    for name, value in zip(LEGACY_PARAMETERS, values):
        assert bound.arguments[name] is value
    assert bound.arguments["kwargs"] == options
    for name in options:
        assert name not in positional
    with pytest.raises(TypeError):
        signature.bind(*[object() for _ in positional], "wan")


@pytest.mark.parametrize("model", ["wan", "qwen"])
@pytest.mark.parametrize("layout", ["BSND", "BNSD"])
@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("protection", [None, True, False])
def test_vsa2_dense_fallback_is_independent_of_rf(model, layout, enabled, protection):
    generator = torch.Generator().manual_seed(42)
    q, k, v = [torch.randn(1, 2, 7, 8, generator=generator) for _ in range(3)]
    mask = torch.ones(7, 7, dtype=torch.bool)
    mask[:, -1] = False
    expected = functional.scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=0.2)
    xs = [x.transpose(1, 2) for x in (q, k, v)] if layout == "BSND" else [q, k, v]
    # RF-only latent metadata must never be inspected on the VSA2 path.
    with (
        patch.object(PUBLIC, "is_a5_device", return_value=True),
        patch.object(PUBLIC, "get_blockwise_mask") as rf2,
        patch.object(PUBLIC, "bsa_sparse_attention_v3") as rf3,
        patch.object(DISPATCH, "dispatch", wraps=DISPATCH.dispatch) as dispatch,
    ):
        actual = PUBLIC.sparse_attention(
            *xs,
            sparse_type="vsa2",
            vsa2_model=model,
            vsa2_enabled=enabled,
            input_layout=layout,
            step_index=0 if enabled else None,
            attn_mask=mask,
            scale=0.2,
            protect_first_frame=protection,
            latent_shape_q=object(),
            latent_shape_k=object(),
        )
    dispatch.assert_called_once()
    assert dispatch.call_args.kwargs["model"] == model
    assert dispatch.call_args.kwargs["enabled"] is enabled
    assert "protect_first_frame" not in dispatch.call_args.kwargs
    rf2.assert_not_called()
    rf3.assert_not_called()
    if layout == "BSND":
        expected = expected.transpose(1, 2)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
