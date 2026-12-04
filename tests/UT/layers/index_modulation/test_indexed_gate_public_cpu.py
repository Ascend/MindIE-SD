# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
"""Model-facing indexed gate RMSNorm dispatch contracts."""

from types import SimpleNamespace
from unittest.mock import patch, sentinel

import pytest
import torch

import mindiesd
from mindiesd import fused_ops
from mindiesd.layers import _custom_ops, indexed_gate_rms_norm_scale_shift


@pytest.fixture(scope="module")
def indexed_gate_meta_schema():
    if hasattr(torch.ops.mindiesd, "eagle_indexed_gate_norm_modulate"):
        yield
        return

    # CPU-only wheels do not load the C++ plugin. Register its schema with the
    # production Meta implementation so that the public call uses the dispatcher.
    library = torch.library.Library("mindiesd", "FRAGMENT")
    library.define(
        "eagle_indexed_gate_norm_modulate(Tensor residual, Tensor gate, Tensor branch, "
        "Tensor shift, Tensor scale, Tensor indices, Tensor? weight=None, Tensor? bias=None, "
        "int norm_type=0, float eps=1e-6, ScalarType? output_dtype=None, *, "
        "bool norm_in_fp32=False, bool norm_out_fp32=True, SymInt? gate_col_start=None, SymInt? shift_col_start=None, "
        "SymInt? scale_col_start=None) -> (Tensor, Tensor)"
    )
    library.impl(
        "eagle_indexed_gate_norm_modulate",
        _custom_ops.eagle_indexed_gate_norm_modulate_fake,
        "Meta",
    )
    yield
    del library


@pytest.mark.usefixtures("indexed_gate_meta_schema")
def test_legacy_positional_arguments_and_keyword_only_options():
    x = torch.empty((2, 8), device="meta", dtype=torch.bfloat16)
    coeff = x.new_empty(1, 8)
    indices = x.new_empty(2, dtype=torch.int64)
    legacy_args = (x, coeff, x, coeff, coeff, indices, x[0], None, 0, 1e-5, torch.float16)
    for op in (
        fused_ops.eagle_indexed_gate_norm_modulate,
        _custom_ops.eagle_indexed_gate_norm_modulate,
        torch.ops.mindiesd.eagle_indexed_gate_norm_modulate,
    ):
        outputs = op(*legacy_args, norm_out_fp32=True)
        assert all(out.shape == x.shape and out.dtype == torch.float16 for out in outputs)
        with pytest.raises((TypeError, RuntimeError), match="positional"):
            op(*legacy_args, True)


@pytest.mark.usefixtures("indexed_gate_meta_schema")
@pytest.mark.parametrize("rows,output_dtype", [(3, None), (0, torch.float16)])
def test_public_meta_dispatch(rows, output_dtype):
    assert mindiesd.indexed_gate_rms_norm_scale_shift is indexed_gate_rms_norm_scale_shift
    residual = torch.empty((rows, 65), device="meta", dtype=torch.bfloat16)
    gate = residual.new_empty((2, 65))
    branch = torch.empty_like(residual)
    weight = residual.new_empty(65)
    shift, scale = torch.empty_like(gate), torch.empty_like(gate)
    indices = residual.new_empty((rows,), dtype=torch.int64)
    updated, modulated = mindiesd.indexed_gate_rms_norm_scale_shift(
        residual, gate, branch, weight, shift, scale, indices, 1e-5, output_dtype=output_dtype
    )
    for output in (updated, modulated):
        assert output.device == residual.device
        assert output.shape == residual.shape
        assert output.dtype == (output_dtype or residual.dtype)


@pytest.mark.parametrize("norm_in_fp32,norm_out_fp32", [(False, True), (True, False)])
def test_model_positional_arguments_reach_eagle_wrapper_on_input_device(norm_in_fp32, norm_out_fp32):
    residual = SimpleNamespace(device=SimpleNamespace(type="npu", index=3))
    outputs = (sentinel.updated, sentinel.modulated)
    with patch.object(torch.npu, "device") as select_device:
        context = select_device.return_value

        def dispatch(**kwargs):
            context.__enter__.assert_called_once_with()
            context.__exit__.assert_not_called()
            return outputs

        with patch.object(_custom_ops, "eagle_indexed_gate_norm_modulate", side_effect=dispatch) as eagle:
            result = mindiesd.indexed_gate_rms_norm_scale_shift(
                residual,
                sentinel.gate,
                sentinel.branch,
                sentinel.weight,
                sentinel.shift,
                sentinel.scale,
                sentinel.indices,
                0.01,
                output_dtype=torch.float16,
                norm_in_fp32=norm_in_fp32,
                norm_out_fp32=norm_out_fp32,
            )
    select_device.assert_called_once_with(residual.device)
    context.__exit__.assert_called_once_with(None, None, None)
    eagle.assert_called_once_with(
        residual=residual,
        gate=sentinel.gate,
        branch=sentinel.branch,
        weight=sentinel.weight,
        shift=sentinel.shift,
        scale=sentinel.scale,
        indices=sentinel.indices,
        eps=0.01,
        output_dtype=torch.float16,
        norm_in_fp32=norm_in_fp32,
        norm_out_fp32=norm_out_fp32,
    )
    assert result is outputs


@pytest.mark.usefixtures("indexed_gate_meta_schema")
@pytest.mark.parametrize(
    "cross_block,starts,expected",
    [(False, None, (16, 24, 32)), (True, None, (40, 0, 8)), (True, (9, 7, 2), (9, 7, 2))],
)
def test_packed_dispatch_passes_parent_tables(cross_block, starts, expected):
    x = torch.empty(3, 8, device="meta", dtype=torch.bfloat16)
    coeff = x.new_empty(2, 48)
    previous = torch.empty_like(coeff) if cross_block else None
    ids = x.new_empty(3, dtype=torch.int64)
    with patch.object(
        _custom_ops,
        "eagle_indexed_gate_norm_modulate",
        wraps=_custom_ops.eagle_indexed_gate_norm_modulate,
    ) as op:
        outputs = mindiesd.indexed_gate_rms_norm_scale_shift_packed(
            x,
            coeff,
            x,
            x[0],
            ids,
            previous_adaln=previous,
            column_starts=starts,
            output_dtype=torch.float16,
        )
    assert all(out.shape == x.shape and out.device == x.device and out.dtype == torch.float16 for out in outputs)
    args = op.call_args.kwargs
    assert args["gate"] is (previous if cross_block else coeff)
    assert args["shift"] is args["scale"] is coeff
    assert (args["gate_col_start"], args["shift_col_start"], args["scale_col_start"]) == expected
    assert args["norm_in_fp32"] is False
    assert args["norm_out_fp32"] is True


@pytest.mark.usefixtures("indexed_gate_meta_schema")
@pytest.mark.parametrize("starts", [(-1, 0, 8), (0, 41, 0), (1, 2)])
def test_packed_rejects_invalid_column_starts(starts):
    x = torch.empty(3, 8, device="meta", dtype=torch.bfloat16)
    coeff = x.new_empty(2, 48)
    ids = x.new_empty(3, dtype=torch.int32)
    with pytest.raises((ValueError, TypeError, RuntimeError)):
        mindiesd.indexed_gate_rms_norm_scale_shift_packed(x, coeff, x, x[0], ids, column_starts=starts)


@pytest.mark.usefixtures("indexed_gate_meta_schema")
def test_compact_requires_compact_table_width():
    x = torch.empty(3, 8, device="meta", dtype=torch.bfloat16)
    wide = x.new_empty(2, 48)
    with pytest.raises((ValueError, RuntimeError)):
        mindiesd.indexed_gate_rms_norm_scale_shift(x, wide, x, x[0], wide, wide, x.new_empty(3, dtype=torch.int64))
