"""CPU shape inference and native dispatch contracts for custom operators."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from mindiesd.layers import _custom_ops as ops
from mindiesd.utils import ParametersInvalid


@pytest.mark.parametrize(
    "dim,widths,phase_width",
    [(128, None, 64), (128, [96], 96), (128, [32, 48, 48], 64), (128, [32], 16), (64, [48], 24)],
)
def test_split_v2_rotary_dim(dim, widths, phase_width):
    from mindiesd.fused_ops import eagle_split_norm_rope_concat_v2

    x = torch.empty((3, 3, dim), dtype=torch.bfloat16, device="meta")
    phase = x.new_empty((3, phase_width))
    with patch.object(
        torch.ops.mindiesd, "eagle_split_norm_rope_concat_v2", ops.eagle_split_norm_rope_concat_v2_fake, create=True
    ):
        outputs = eagle_split_norm_rope_concat_v2(
            x, None, None, phase, phase, [1, 1, 1], 2, 1, widths, output_bnsd=False
        )
    assert len(outputs) == 3 and all(y.shape == (3, 1, dim) for y in outputs)


@pytest.mark.parametrize("groups", [1, 3])
def test_indexed_v2_meta(groups):
    x = torch.empty((5, 72, 128), dtype=torch.bfloat16, device="meta")
    phase = x.new_empty((5, 48), dtype=torch.float32)
    gain = phase.new_empty((128,) if groups == 1 else (3, 128))
    tokens = x.new_empty(5, dtype=torch.int64)
    modes = tokens.int() if groups == 3 else None

    def infer(**changes):
        args = dict(
            qkv=x,
            norm_query_weight=gain,
            norm_key_weight=gain,
            rope_cos=phase,
            rope_sin=phase,
            head_counts=[24] * 3,
            norm_type=3,
            rope_type=1,
            rotary_dim=[96],
            output_bnsd=False,
            norm_out_fp32=True,
            token_indices=tokens,
            weight_indices=modes,
        )
        return ops.eagle_split_norm_rope_concat_v2_fake(**{**args, **changes})

    *results, cache = infer()
    assert cache is None and len(results) == 3
    assert all(y.shape == (5, 24, 128) and y.dtype == x.dtype for y in results)
    invalid = [
        dict(token_indices=tokens.float()),
        dict(token_indices=tokens[:4]),
        dict(weight_indices=tokens.float()),
        dict(rotary_dim=[32, 64]),
        dict(rotary_dim=None),
        dict(rope_fused=True),
        dict(norm_out_fp32=False),
        dict(norm_bf16_gain=True),
        dict(k_cache_mode=0),
        dict(output_bnsd=True),
        dict(head_counts=[23, 24, 25]),
        dict(norm_key_weight=gain.bfloat16()),
    ]
    if groups == 1:
        # Omitting the indices selects the packed FP32-weight path.
        *packed, cache = infer(token_indices=None)
        assert cache is None and [y.shape for y in packed] == [y.shape for y in results]
    else:
        invalid.extend([dict(token_indices=None), dict(weight_indices=None), dict(norm_key_weight=gain[0])])
    for changes in invalid:
        with pytest.raises(RuntimeError):
            infer(validate_indices=False, **changes)


@pytest.mark.parametrize("layout,shape", [("TND", (5, 2, 8)), ("BNSD", (2, 3, 5, 8))])
@pytest.mark.parametrize(
    "kind", ["block_sparse_attention", "eagle_block_sparse_attention", "eagle_quant_block_sparse_attention"]
)
@pytest.mark.parametrize("optional", [False, True])
def test_sparse_attention_optional_native_arguments(layout, shape, kind, optional):
    q = torch.ones(shape)
    kwargs = dict(q_input_layout=layout)
    if optional:
        kwargs.update(block_shape=[16, 32], actual_seq_lengths=[5], actual_seq_lengths_kv=[7])
        if kind == "block_sparse_attention":
            kwargs.update(
                q_dequant_scale=q,
                k_dequant_scale=q,
                v_dequant_scale=q,
                quant_mode=2,
                dst_type_max=4.0,
                q_dtype=40,
                k_dtype=40,
                v_dtype=40,
                q_scale_dtype=1,
                k_scale_dtype=1,
                v_scale_dtype=1,
            )
        elif kind == "eagle_quant_block_sparse_attention":
            kwargs.update(
                query_scale=q,
                key_scale=q,
                value_scale=q,
                query_dtype=torch.uint8,
                key_dtype=torch.uint8,
                value_dtype=torch.uint8,
                output_dtype=torch.bfloat16,
            )
    sentinel = (torch.ones(shape), torch.zeros(1))
    with patch.object(torch.ops.mindiesd, kind, return_value=sentinel, create=True) as native:
        assert getattr(ops, kind)(q, q, q, **kwargs) is sentinel
        actual = native.call_args.kwargs
        assert actual["query"] is q
        assert actual["block_shape"] == ([16, 32] if optional else [128, 128])
        assert ("actual_seq_lengths" in actual) == optional
        for name, value in kwargs.items():
            if isinstance(value, torch.Tensor):
                assert actual[name] is value
            else:
                assert actual[name] == value
    output, lse = getattr(ops, kind + "_fake")(q, q, q, **kwargs)
    packed = kind == "block_sparse_attention" and optional
    assert output.shape == (*shape[:-1], shape[-1] * (2 if packed else 1))
    assert lse.shape == (*shape[:-1], 1)
    assert lse.dtype == torch.float32
    expected_dtype = torch.bfloat16 if optional and kind != "eagle_block_sparse_attention" else q.dtype
    assert output.dtype == expected_dtype


def _eqbsa_sink_inputs():
    q = torch.empty((1, 8, 129, 128), dtype=torch.int8)
    kv = torch.empty((1, 1, 129, 128), dtype=torch.int8)
    return dict(
        query=q,
        key=kv,
        value=kv,
        block_sparse_mask=torch.ones((1, 8, 2, 2), dtype=torch.int8),
        query_scale=torch.ones((1, 8, 3)),
        key_scale=torch.ones((1, 1, 3)),
        value_scale=torch.ones((1, 1, 128)),
        learnable_sink=torch.zeros(8),
    )


def test_eqbsa_sink_dispatch_is_opt_in():
    args = _eqbsa_sink_inputs()
    with patch.object(
        torch.ops.mindiesd,
        "eagle_quant_block_sparse_attention",
        side_effect=ops.eagle_quant_block_sparse_attention_fake,
        create=True,
    ) as native:
        out, _ = ops.eagle_quant_block_sparse_attention(**args)
        assert native.call_args.kwargs["learnable_sink"] is args["learnable_sink"]
        assert out.shape == args["query"].shape and out.dtype == torch.bfloat16

        args["learnable_sink"] = None
        _, lse = ops.eagle_quant_block_sparse_attention(**args, softmax_lse_flag=1)
        assert "learnable_sink" not in native.call_args.kwargs
        assert lse.shape == (1, 8, 129, 1) and lse.dtype == torch.float32


@pytest.mark.parametrize(
    "field,replacement",
    [
        ("learnable_sink", torch.zeros(1)),  # KV head count instead of query head count
        ("learnable_sink", torch.zeros(1, 8)),
        ("learnable_sink", torch.zeros(8, dtype=torch.bfloat16)),
        ("learnable_sink", torch.zeros(8, device="meta")),
        ("q_input_layout", "TND"),
        ("kv_input_layout", "TND"),
        ("query", torch.empty((1, 8, 129, 64), dtype=torch.int8)),
        ("query", torch.empty((1, 8, 129, 128), dtype=torch.bfloat16)),
        ("key", torch.empty((1, 1, 129, 128), dtype=torch.float8_e4m3fn)),
        ("value", torch.empty((1, 1, 129, 128), dtype=torch.bfloat16)),
        ("inner_precise", 5),
        ("inner_precise", 6),
        ("inner_precise", 7),
        ("output_dtype", torch.float16),
        ("softmax_lse_flag", 1),
    ],
)
def test_eqbsa_sink_fake_rejects_invalid_input(field, replacement):
    args = _eqbsa_sink_inputs()
    args[field] = replacement
    with pytest.raises(RuntimeError, match="inner_precise" if field == "inner_precise" else "learnable_sink"):
        ops.eagle_quant_block_sparse_attention_fake(**args)


def _eqbsa_mx_inputs(layout, dim=64, value_dtype=torch.int8):
    q_shape = (2, 4, 3, dim) if layout == "BNSD" else (6, 4, dim)
    kv_shape = (2, 2, 65, dim) if layout == "BNSD" else (66, 2, dim)
    v_scale_shape = (2, 2, 2, dim, 2) if layout == "BNSD" else (3, 2, dim, 2)
    return dict(
        query=torch.empty(q_shape, dtype=torch.float8_e4m3fn),
        key=torch.empty(kv_shape, dtype=torch.float8_e4m3fn),
        value=torch.empty(kv_shape, dtype=value_dtype),
        query_scale=torch.empty((*q_shape[:-1], dim // 64, 2), dtype=torch.uint8),
        key_scale=torch.empty((*kv_shape[:-1], dim // 64, 2), dtype=torch.uint8),
        value_scale=torch.empty(v_scale_shape, dtype=torch.uint8),
        q_input_layout=layout,
        kv_input_layout=layout,
        num_key_value_heads=2,
        actual_seq_lengths=[3, 3],
        actual_seq_lengths_kv=[1, 65] if layout == "TND" else [65, 65],
    )


@pytest.mark.parametrize(
    "layout,dim,value_dtype,output_dtype",
    [("BNSD", 128, torch.float8_e4m3fn, torch.float16), ("TND", 64, torch.int8, None)],
)
def test_eqbsa_mx_fake_outputs(layout, dim, value_dtype, output_dtype):
    args = _eqbsa_mx_inputs(layout, dim, value_dtype)
    out, lse = ops.eagle_quant_block_sparse_attention_fake(**args, output_dtype=output_dtype)
    assert out.shape == args["query"].shape and out.dtype == (output_dtype or torch.bfloat16)
    assert lse.shape == (*out.shape[:-1], 1) and lse.dtype == torch.float32


def test_eqbsa_effective_rows_must_cover_both_axes():
    args = _eqbsa_mx_inputs("BNSD")
    # Three queries span two blocks, but all 65 keys fit in one.
    args.update(block_shape=[2, 128], block_sparse_mask=torch.ones(2, 4, 2, 1, dtype=torch.int8))
    rows = torch.ones(2, 4, 2, 2, dtype=torch.int32)
    with patch.object(
        torch.ops.mindiesd,
        "eagle_quant_block_sparse_attention",
        ops.eagle_quant_block_sparse_attention_fake,
        create=True,
    ):
        out, _ = ops.eagle_quant_block_sparse_attention(**args, block_eff_rows=rows)
        assert out.shape == args["query"].shape
        with pytest.raises(RuntimeError, match="covering both axes"):
            ops.eagle_quant_block_sparse_attention(**args, block_eff_rows=rows[:, :, :1])


@pytest.mark.parametrize(
    "field,replacement,error",
    [
        ("softmax_lse_flag", 2, "softmax_lse_flag"),
        ("key", torch.empty(1), "E4M3"),
        ("kv_input_layout", "BNSD", "matching BNSD or TND"),
        ("value", torch.empty((66, 2), dtype=torch.int8), "ranks"),
        ("num_key_value_heads", 1, "head counts"),
        ("value", torch.empty((65, 2, 64), dtype=torch.int8), "token counts"),
        ("query", torch.empty((6, 4, 32), dtype=torch.float8_e4m3fn), "Q/K head dimension"),
        ("value", torch.empty((66, 2, 32), dtype=torch.int8), "V head dimension"),
        ("query_scale", None, "Q/K scale"),
        ("key_scale", torch.empty((66, 2, 1, 2)), "Q/K scale"),
        ("key_scale", torch.empty((66, 2, 2, 1), dtype=torch.uint8), "Q/K scale"),
        ("actual_seq_lengths_kv", None, "actual sequence lengths"),
        ("value_scale", torch.empty((2, 2, 64, 2), dtype=torch.uint8), "V scale"),
        ("inner_precise", 0, "inner_precise"),
        ("output_dtype", torch.float32, "output must"),
    ],
)
def test_eqbsa_mx_fake_rejects_invalid_input(field, replacement, error):
    args = _eqbsa_mx_inputs("TND")
    args[field] = replacement
    with pytest.raises(RuntimeError, match=error):
        ops.eagle_quant_block_sparse_attention_fake(**args)


def _eqbsa_mxfp4_fake_inputs(dtype, head_dim=64, layout="BNSD", block_shape=(128, 128)):
    """Build CPU tensors for the EQBSA MXFP4 FakeTensor contract."""
    shape = (1, 1, 2, head_dim) if layout == "BNSD" else (2, 1, head_dim)
    return dict(
        query=torch.empty(shape, dtype=torch.uint8),
        key=torch.empty(shape, dtype=torch.uint8),
        value=torch.empty(shape, dtype=torch.uint8),
        block_shape=list(block_shape),
        q_input_layout=layout,
        kv_input_layout=layout,
        query_dtype=dtype,
        key_dtype=dtype,
        value_dtype=dtype,
        output_dtype=torch.bfloat16,
    )


@pytest.fixture(name="mxfp4_dtype")
def fixture_mxfp4_dtype():
    """Expose the MXFP4 branch even on CPU images without a real FP4 dtype."""
    dtype = getattr(ops.torch_npu, "float4_e2m1fn_x2", None) or object()
    # Some CPU CI images expose torch_npu as an extension module whose attributes
    # cannot be assigned.  Replace the module binding instead of mutating it.
    with patch.object(ops, "torch_npu", SimpleNamespace(float4_e2m1fn_x2=dtype)):
        yield dtype


def test_eqbsa_mxfp4_fake_restrictions_are_operator_local():
    """Non-MXFP4 EQBSA inputs keep their existing shape contract."""
    query = torch.empty((1, 1, 2, 64), dtype=torch.float16)
    output, lse = ops.eagle_quant_block_sparse_attention_fake(
        query,
        query,
        query,
        block_shape=[64, 128],
        q_input_layout="BNSD",
        kv_input_layout="BNSD",
    )
    assert output.shape == query.shape
    assert output.dtype == query.dtype
    assert lse.shape == (1, 1, 2, 1)
    assert lse.dtype == torch.float32


def test_eqbsa_mxfp4_fake_accepts_bnsd_128(mxfp4_dtype):
    args = _eqbsa_mxfp4_fake_inputs(mxfp4_dtype)
    output, lse = ops.eagle_quant_block_sparse_attention_fake(**args)
    assert output.shape == (1, 1, 2, 128)
    assert output.dtype == torch.bfloat16
    assert lse.shape == (1, 1, 2, 1)
    assert lse.dtype == torch.float32


def test_eqbsa_mxfp4_wrapper_forwards_native_contract(mxfp4_dtype):
    args = _eqbsa_mxfp4_fake_inputs(mxfp4_dtype)
    sentinel = (torch.empty((1, 1, 2, 128), dtype=torch.bfloat16), torch.empty((1, 1, 2, 1)))
    with patch.object(
        torch.ops.mindiesd, "eagle_quant_block_sparse_attention", return_value=sentinel, create=True
    ) as native:
        assert ops.eagle_quant_block_sparse_attention(**args) is sentinel
    actual = native.call_args.kwargs
    assert actual["query"] is args["query"]
    assert actual["key"] is args["key"]
    assert actual["value"] is args["value"]
    assert actual["block_shape"] == [128, 128]
    assert actual["q_input_layout"] == actual["kv_input_layout"] == "BNSD"
    assert actual["query_dtype"] is mxfp4_dtype
    assert actual["key_dtype"] is mxfp4_dtype
    assert actual["value_dtype"] is mxfp4_dtype
    assert actual["output_dtype"] == torch.bfloat16


@pytest.mark.parametrize(
    "kwargs,error",
    [
        ({"head_dim": 32}, "headDim 128"),
        ({"block_shape": (64, 128)}, "block_shape"),
        ({"block_shape": (128, 512)}, "block_shape"),
        ({"layout": "TND"}, "BNSD"),
    ],
)
def test_eqbsa_mxfp4_fake_rejects_unsupported_contract(mxfp4_dtype, kwargs, error):
    args = _eqbsa_mxfp4_fake_inputs(mxfp4_dtype, **kwargs)
    with pytest.raises(RuntimeError, match=error):
        ops.eagle_quant_block_sparse_attention_fake(**args)


@pytest.mark.parametrize("mode", [None, 4, 6])
def test_eqbsa_int8_probability_modes(mode):
    q = torch.empty((1, 8, 129, 128), dtype=torch.int8)
    kv = torch.empty((1, 1, 129, 128), dtype=torch.int8)
    options = {} if mode is None else {"inner_precise": mode}
    with patch.object(
        torch.ops.mindiesd,
        "eagle_quant_block_sparse_attention",
        side_effect=ops.eagle_quant_block_sparse_attention_fake,
        create=True,
    ) as native:
        out, lse = ops.eagle_quant_block_sparse_attention(
            q,
            kv,
            kv,
            block_sparse_mask=torch.ones((1, 8, 2, 2), dtype=torch.int8),
            query_scale=torch.ones((1, 8, 3)),
            key_scale=torch.ones((1, 1, 3)),
            value_scale=torch.ones((1, 1, 128)),
            softmax_lse_flag=1,
            **options,
        )
    assert native.call_args.kwargs["inner_precise"] == (4 if mode is None else mode)
    assert out.shape == q.shape and out.dtype == torch.bfloat16
    assert lse.shape == (1, 8, 129, 1) and lse.dtype == torch.float32


@pytest.mark.parametrize(
    "q_dtype,k_dtype,mode",
    [
        (torch.int8, torch.int8, 0),
        (torch.int8, torch.int8, 5),
        (torch.int8, torch.int8, 7),
        (torch.bfloat16, torch.bfloat16, 6),
        (torch.bfloat16, torch.bfloat16, 7),
        (torch.int8, torch.bfloat16, 6),
        (torch.bfloat16, torch.int8, 7),
    ],
)
def test_eqbsa_int8_rejects_invalid_precision(q_dtype, k_dtype, mode):
    shape = (1, 1, 128, 128)
    query = torch.empty(shape, dtype=q_dtype)
    key = torch.empty(shape, dtype=k_dtype)
    with pytest.raises(RuntimeError, match="inner_precise"):
        ops.eagle_quant_block_sparse_attention_fake(query, key, key, inner_precise=mode)


@pytest.mark.parametrize("shape", [(2, 3, 8), (5, 3, 8)])
def test_adaln_and_layernorm_fake_shapes(shape):
    x = torch.zeros(shape)
    assert ops.adaln_fake(x, x, x).shape == x.shape
    out, mean, rstd = ops.adaln_v2_fake(x, x, x)
    assert out.shape == x.shape and mean.shape == (*shape[:2], 1) and rstd.shape == mean.shape
    for normalized in ([8], [3, 8]):
        output, mean, rstd = ops.layernorm_fake(x, normalized)
        assert output.shape == x.shape
        assert mean.shape == (*shape[: -len(normalized)], *([1] * len(normalized)))
        assert rstd.shape == mean.shape
    with pytest.raises(ParametersInvalid):
        ops.layernorm_fake(x, [2, 2, 2, 2])
    assert ops.layernorm_fake(torch.empty(0, 8), [8])[1].shape == (0,)


@pytest.mark.parametrize("rank", [3, 4])
@pytest.mark.parametrize("output_bnsd", [False, True])
@pytest.mark.parametrize("cache_rank", [2, 3, 4])
@pytest.mark.parametrize("affine", [False, True])
def test_split_norm_rope_shape_contract(rank, output_bnsd, cache_rank, affine):
    shape = (2, 3, 8, 128) if rank == 4 else (3, 8, 128)
    q = torch.zeros(shape, dtype=torch.bfloat16)
    cache = torch.zeros({2: (3, 64), 3: (1, 3, 64), 4: (1, 3, 1, 64)}[cache_rank], dtype=q.dtype)
    weight = torch.ones(128, dtype=q.dtype) if affine else None
    results = ops.eagle_split_norm_rope_concat_fake(
        q, weight, weight, cache, cache, [4, 2, 2], 3 if affine else 2, 0, output_bnsd=output_bnsd
    )
    for result, heads in zip(results, [4, 2, 2]):
        expected = (
            ((2 if rank == 4 else 1), heads, 3, 128)
            if output_bnsd
            else ((2, 3, heads, 128) if rank == 4 else (3, heads, 128))
        )
        assert result.shape == expected and result.dtype == q.dtype


def test_split_norm_rope_partitions_each_head_group():
    qkv = torch.empty(3, 12, 128, dtype=torch.bfloat16)
    cache = torch.empty(3, 64, dtype=qkv.dtype)
    args = (qkv, None, None, cache, cache)
    options = dict(norm_type=2, rope_type=0, output_bnsd=False, num_head_partitions=2)
    with (
        patch("mindiesd.utils.get_platform.is_a5_device", return_value=True),
        patch.object(
            torch.ops.mindiesd, "eagle_split_norm_rope_concat", ops.eagle_split_norm_rope_concat_fake, create=True
        ),
    ):
        outputs = ops.eagle_split_norm_rope_concat(*args, [6, 4, 2], **options)
        assert [t.shape for t in outputs] == [(2, 3, 3, 128), (2, 3, 2, 128), (2, 3, 1, 128)]
        with pytest.raises(RuntimeError, match="divisible"):
            ops.eagle_split_norm_rope_concat(*args, [6, 3, 3], **options)


@pytest.mark.parametrize("eps", [0.0, -1.0, float("nan"), float("inf"), 1e100, 1e-100])
def test_indexed_norm_rejects_nonpositive_fp32_epsilon(eps):
    x = torch.ones(3, 8, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="eps"):
        ops.eagle_indexed_gate_norm_modulate_fake(
            x, x, x, x, x, torch.zeros(3, dtype=torch.int64), weight=x[0], eps=eps
        )


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("rows", [0, 3])
def test_indexed_norm_output_shapes(dtype, rows):
    x = torch.ones(rows, 8, dtype=dtype)
    modulation = torch.ones(2, 8, dtype=dtype)
    output = ops.eagle_indexed_gate_norm_modulate_fake(
        x,
        modulation,
        x,
        modulation,
        modulation,
        torch.zeros(rows, dtype=torch.int32),
        weight=torch.ones(8, dtype=dtype),
    )
    assert all(tensor.shape == x.shape and tensor.dtype == dtype for tensor in output)


@pytest.mark.parametrize("shape", [(2, 64), (2, 3, 96)])
@pytest.mark.parametrize("axis", [-1, 0])
def test_four_over_six_packed_shape(shape, axis):
    x = torch.ones(shape, dtype=torch.bfloat16)
    packed, scales = ops.quant_four_over_six_a5_fake(x, axis=axis)
    assert packed.shape == (*shape[:-1], shape[-1] // 2)
    expected = list(shape)
    expected[axis] = ((shape[axis] + 31) // 32 + 1) // 2
    assert scales.shape == (*expected, 2)
    assert packed.dtype == scales.dtype == torch.uint8
    with pytest.raises(ParametersInvalid):
        ops.quant_four_over_six_a5_fake(x, dst_type=39)


def test_four_over_six_wrapper_kwargs_contract():
    """Fused/sparse selection is internal to host tiling; no path arg is forwarded."""
    x = torch.ones((2, 64), dtype=torch.bfloat16)
    sentinel = (
        torch.zeros((2, 32), dtype=torch.uint8),
        torch.zeros((2, 1, 2), dtype=torch.uint8),
    )
    with patch.object(torch.ops.mindiesd, "quant_four_over_six_a5", return_value=sentinel, create=True) as native:
        assert ops.quant_four_over_six_a5(x) is sentinel
    assert set(native.call_args.kwargs) == {
        "x",
        "axis",
        "round_mode",
        "dst_type",
        "blocksize",
        "scale_alg",
        "dst_type_max",
    }
    native.assert_called_once_with(
        x=x,
        axis=-1,
        round_mode="rint",
        dst_type=40,
        blocksize=32,
        scale_alg=2,
        dst_type_max=4.0,
    )

    packed, scales = ops.quant_four_over_six_a5_fake(x)
    assert packed.shape == (2, 32)
    assert scales.shape == (2, 1, 2)
    assert packed.dtype == scales.dtype == torch.uint8


def test_four_over_six_rejects_impl_mode_argument():
    """The wrapper and fake no longer accept impl_mode (Python signature TypeError)."""
    x = torch.ones((2, 64), dtype=torch.bfloat16)
    with patch.object(torch.ops.mindiesd, "quant_four_over_six_a5", create=True) as native:
        for quant in (ops.quant_four_over_six_a5, ops.quant_four_over_six_a5_fake):
            with pytest.raises(TypeError):
                quant(x, impl_mode=1)
    native.assert_not_called()


@pytest.mark.parametrize("length,padded", [(3, 4), (4, 4), (5, 8)])
def test_laser_preprocess_padding_boundaries(length, padded):
    q = torch.ones(2, length, 3, 128, dtype=torch.float16)
    outputs = ops.attention_preprocess_fake(q, q, q, 4)
    assert all(tensor.shape == (2, 3, padded, 128) for tensor in outputs)


@pytest.mark.parametrize("head_dim", [128, 256])
@pytest.mark.parametrize(
    "input_dtype,kwargs,expected_dtypes",
    [
        (torch.float16, {}, (torch.float16,) * 3),
        (torch.bfloat16, {}, (torch.float16,) * 3),
        (
            torch.bfloat16,
            dict(q_dtype=torch.float16, k_dtype=torch.float16, v_dtype=torch.float16),
            (torch.float16,) * 3,
        ),
        (
            torch.bfloat16,
            dict(q_dtype=torch.bfloat16, k_dtype=torch.bfloat16),
            (torch.bfloat16, torch.bfloat16, torch.float16),
        ),
    ],
)
def test_laser_preprocess_fake_output_dtypes(head_dim, input_dtype, kwargs, expected_dtypes):
    inputs = [torch.empty(2, length, 3, head_dim, dtype=input_dtype, device="meta") for length in (9, 5, 4)]
    outputs = ops.attention_preprocess_fake(*inputs, 4, **kwargs)
    assert [t.shape for t in outputs] == [(2, 3, length, head_dim) for length in (12, 8, 4)]
    assert tuple(t.dtype for t in outputs) == expected_dtypes
    assert all(t.device.type == "meta" and t.is_contiguous() for t in outputs)


@pytest.mark.parametrize(
    "input_dtype,output_dtypes",
    [
        (torch.bfloat16, (torch.bfloat16, None, None)),
        (torch.bfloat16, (None, torch.bfloat16, None)),
        (torch.bfloat16, (torch.bfloat16, torch.bfloat16, torch.bfloat16)),
        (torch.bfloat16, (torch.float32, torch.float32, None)),
        (torch.float16, (torch.bfloat16, torch.bfloat16, None)),
        (torch.float32, (None, None, None)),
    ],
)
def test_laser_preprocess_fake_rejects_invalid_dtypes(input_dtype, output_dtypes):
    q = torch.empty(2, 9, 3, 256, dtype=input_dtype, device="meta")
    with pytest.raises(ParametersInvalid):
        ops.attention_preprocess_fake(q, q, q, 4, *output_dtypes)


def test_laser_preprocess_fake_rejects_mixed_inputs():
    q = torch.empty(2, 9, 3, 256, dtype=torch.bfloat16, device="meta")
    with pytest.raises(ParametersInvalid):
        ops.attention_preprocess_fake(q, q.half(), q, 4)


@pytest.mark.parametrize("batches", [(2, 1, 1), (1, 2, 1), (1, 1, 2)])
def test_laser_preprocess_fake_rejects_mismatched_batches(batches):
    inputs = [torch.empty(batch, 9, 3, 256, dtype=torch.float16, device="meta") for batch in batches]
    with pytest.raises(ValueError, match="batch_size of query/key/value must match"):
        ops.attention_preprocess_fake(*inputs)


@pytest.mark.parametrize("head_dim", [8, 16, 192])
def test_laser_preprocess_fake_rejects_unsupported_head_dim(head_dim):
    q = torch.empty(1, 1, 2, head_dim, dtype=torch.bfloat16, device="meta")
    with pytest.raises(ValueError, match="head_dim must be 128 or 256"):
        ops.attention_preprocess_fake(q, q, q, 256)


@pytest.mark.parametrize("shape,expected", [((1, 3, 2, 128), (1, 2, 4, 128)), ((2, 3, 2, 256), (2, 2, 4, 256))])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_laser_preprocess_padding_contract(shape, expected, dtype):
    q = torch.ones(shape, dtype=dtype)
    outputs = ops.attention_preprocess_fake(q, q, q, 4)
    assert len(outputs) == 3
    assert all(tensor.shape == expected for tensor in outputs)
    assert all(tensor.dtype == torch.float16 and tensor.device == q.device for tensor in outputs)


def test_laser_preprocess_rejects_3d_input():
    q = torch.ones(3, 2, 8)
    with pytest.raises(ValueError, match="4D BSND"):
        ops.attention_preprocess_fake(q, q, q, 4)


@pytest.mark.parametrize("args,expected", [((), 256), ((256,), 256), ((512,), 512)])
def test_laser_preprocess_wrapper_forwards_alignment(args, expected):
    q, k, v = (torch.empty(1, 65, 2, 128, dtype=torch.float16) for _ in range(3))
    with patch.object(torch.ops.mindiesd, "la_preprocess", create=True) as native:
        result = ops.laser_attention_preprocess(q, k, v, *args)
    native.assert_called_once_with(q, k, v, expected)
    assert result is native.return_value


def test_laser_preprocess_defaults_to_schema_alignment():
    q = torch.ones(1, 3, 2, 128, dtype=torch.float16)
    outputs = ops.attention_preprocess_fake(q, q, q)
    assert all(tensor.shape == (1, 2, 256, 128) for tensor in outputs)


@pytest.mark.parametrize(
    "field,shapes",
    [
        ("head_num", ((1, 3, 8, 128), (1, 3, 2, 128), (1, 3, 2, 128))),
        ("head_dim", ((1, 3, 8, 128), (1, 3, 8, 64), (1, 3, 8, 64))),
    ],
)
def test_laser_preprocess_rejects_mismatched_heads(field, shapes):
    query, key, value = (torch.empty(shape) for shape in shapes)
    with pytest.raises(ValueError, match=f"{field} of query/key/value must match"):
        ops.attention_preprocess_fake(query, key, value, 4)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_attention_fake_output_dtype(dtype):
    q = torch.zeros(2, 3, 4, 8, dtype=dtype)
    lse, output = ops.attention_fake(q, q, q)
    assert lse.shape == (2, 3, 4)
    assert output.dtype == (torch.bfloat16 if dtype == torch.bfloat16 else torch.float32)
