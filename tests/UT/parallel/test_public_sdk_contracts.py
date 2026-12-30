# pylint: disable=R0401
# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Public distributed import and sparse-attention compatibility contracts."""

# pylint: disable=cyclic-import,no-name-in-module,redefined-outer-name

import ast
import importlib
from typing import Optional

import pytest

torch = pytest.importorskip("torch")

from cpu_support import REPO_ROOT, load_functions, load_module


def call(producer, state):
    shape = (1, 68, 4, 2)
    query = (torch.arange(torch.tensor(shape).prod()).reshape(shape) / 64).to(torch.bfloat16)
    return producer.entry(
        query,
        query * 2,
        query * 0.5,
        [{"start": 4, "latent_shape": [1, 8, 16]}],
        chunking=2,
        used_len=132,
        state=state,
        return_stats=True,
    )


@pytest.fixture
def public_sparse():
    calls = []

    def backend(q, k, v, **kwargs):
        calls.append(kwargs)
        return q, None

    namespace = {
        "torch": torch,
        "Optional": Optional,
        "ParametersInvalid": ValueError,
        "check_params": lambda *args: None,
        "_resolve_sparse_type_for_a5": lambda sparse_type, inner, precision="bf16": (
            "rf_v3" if sparse_type == "rf_v2" else sparse_type,
            inner,
        ),
        "bsa_sparse_attention_v3": backend,
    }
    function = load_functions(
        REPO_ROOT / "mindiesd/layers/flash_attn/sparse_flash_attn.py",
        {"sparse_attention"},
        namespace,
    )["sparse_attention"]
    return function, calls


def test_sparse_public_options_validate_and_forward_without_renaming(public_sparse):
    sparse, calls = public_sparse
    query = torch.ones(1, 4, 1, 2, dtype=torch.bfloat16)
    spans = [{"start": 0, "latent_shape": [1, 2, 2]}]
    assert (
        sparse(
            query,
            query,
            query,
            sparse_type="rf_v3",
            precision="bf16",
            video_spans=spans,
            bsa_backend="eagle",
            pre_rearranged=True,
        )
        is query
    )
    assert calls[-1]["bsa_backend"] == "eagle" and calls[-1]["pre_rearranged"] is True
    sparse(
        query,
        query,
        query,
        sparse_type="rf_v3",
        precision="bf16",
        video_spans=spans,
        exec_kernel="eagle_bsa",
    )
    assert calls[-1]["bsa_backend"] == "eagle"
    sparse(query, query, query, sparse_type="rf_v2", precision="bf16", video_spans=spans, bsa_backend="eagle")
    assert calls[-1]["bsa_backend"] == "eagle"
    for options, match in (
        ({"bsa_backend": "bad"}, "bsa_backend"),
        ({"exec_kernel": "bad"}, "exec_kernel"),
        ({"exec_kernel": "eagle_bsa", "bsa_backend": "cann"}, "conflicts"),
        ({"bsa_backend": "eagle", "precision": "fp8"}, "requires precision"),
        ({"pre_rearranged": 1}, "must be a bool"),
        ({"pre_rearranged": True}, "requires video_spans"),
    ):
        with pytest.raises(ValueError, match=match):
            sparse(query, query, query, **{"sparse_type": "rf_v3", "precision": "bf16", **options})


def test_parallel_public_package_and_root_exports_are_explicit(monkeypatch, request):
    # Load the real attention package before producer replaces the RF-v2 module.
    importlib.import_module("mindiesd.layers.flash_attn")
    producer = request.getfixturevalue("producer")
    public = load_module(
        producer.package.__name__,
        REPO_ROOT / "mindiesd/parallel/__init__.py",
        monkeypatch,
    )
    assert callable(public.distributed_mxfp8_attention)
    assert callable(public.supports_mxfp8_usp_reuse)
    assert public.__all__ == [
        "distributed_mxfp8_attention",
        "supports_mxfp8_usp_reuse",
        "distributed_sparse_attention",
        "ParallelState",
    ]
    assert public.QKVLayoutPlan is producer.modules["qkv_layout"].QKVLayoutPlan
    assert callable(public.plan_qkv_layout)
    assert public.distributed_sparse_attention is producer.entry
    assert public.ParallelState is producer.modules["state"].ParallelState
    root = ast.parse((REPO_ROOT / "mindiesd/__init__.py").read_text(encoding="utf-8"))
    exported = next(
        node.value
        for node in root.body
        if isinstance(node, ast.Assign)
        for target in node.targets
        if getattr(target, "id", None) == "__all__"
    )
    names = {element.value for element in exported.elts}
    assert {"RFMultiSpanPlan", "build_rf_attention_plan", "rf_multi_span_permutation"} <= names


def test_requested_head_major_mixed_fallback_is_reported(producer):
    state = producer.modules["state"].ParallelState(quantized_comm=True, group=producer.group, head_major_qkv=True)
    _output, stats = call(producer, state)
    assert stats["tally"]["consumer"] == "quantized"
    assert state.last_call_stats["actual"]["head_major_qkv"] is False
    assert state.last_call_stats["actual"]["qkv_layout_fallback_reason"] == "attention_mode_unsupported"


@pytest.mark.parametrize("precision", ["bf16", "mix", "fp8", "mxfp4", "bad"])
@pytest.mark.parametrize(
    "options", [{}, {"bsa_backend": "cann"}, {"bsa_backend": "eagle"}, {"exec_kernel": "eagle_bsa"}]
)
@pytest.mark.parametrize("pre_rearranged", [False, True])
def test_public_precision_backend_order_matrix(public_sparse, precision, options, pre_rearranged):
    sparse, calls = public_sparse
    query = torch.ones(1, 4, 1, 2, dtype=torch.bfloat16)
    kwargs = dict(
        sparse_type="rf_v3",
        precision=precision,
        video_spans=[{"start": 0, "latent_shape": [1, 2, 2]}],
        pre_rearranged=pre_rearranged,
        **options,
    )
    invalid = precision == "bad" or (pre_rearranged and precision != "bf16")
    invalid |= bool(options and options != {"bsa_backend": "cann"} and precision in ("fp8", "mxfp4"))
    if invalid:
        with pytest.raises(ValueError):
            sparse(query, query, query, **kwargs)
        assert not calls
    else:
        assert sparse(query, query, query, **kwargs) is query
        assert calls[-1]["precision"] == precision and calls[-1]["pre_rearranged"] == pre_rearranged
        expected = "eagle" if "exec_kernel" in options else options.get("bsa_backend", "cann")
        assert calls[-1]["bsa_backend"] == expected


def test_extended_mix_uses_eagle_without_explicit_backend(public_sparse):
    mode = 6
    sparse, calls = public_sparse
    q = torch.ones(1, 1, 4, 128, dtype=torch.bfloat16)
    sparse(q, q, q, sparse_type="rf_v3", precision="mix", inner_precise=mode, latent_shape_q=[1, 2, 2])
    assert calls[-1]["bsa_backend"] == "eagle" and calls[-1]["inner_precise"] == mode


def test_foundation_rejects_cp_before_any_collective(producer):
    if "resolve_cp_rank" in producer.entry.__code__.co_names:
        pytest.skip("CP consumer is enabled; its topology tests apply")
    state = producer.modules["state"].ParallelState(quantized_comm=True, group=producer.group, cp_group=object())
    with pytest.raises(ValueError, match="CP routing requires"):
        call(producer, state)
    assert not producer.events and state._last_chain is None
