# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
"""Small-shape EQBSA scenarios for the real-operator tests."""

from tests.ops.eagle_quant_block_sparse_attention.eagle_quant_block_sparse_attention_accuracy_common import scenario

# Twelve random cases, uniform/normal split 6:6; cross-select instead of a product.
CASES = [
    scenario(
        batch_size=1,
        num_query_heads=2,
        num_kv_heads=2,
        query_seq_len=256 + (i % 2),
        kv_seq_len=256 + (i % 2),
        head_dim=128 if i < 4 else 64,
        layout="BNSD" if i % 4 < 2 else "TND",
        output_dtype="bf16" if i % 2 == 0 else "fp16",
        distribution="uniform" if i % 2 == 0 else "normal",
        seed=20260811 + i,
    )
    for i in range(8)
]
CASES += [
    scenario(
        batch_size=2,
        num_query_heads=4,
        num_kv_heads=1,
        query_seq_len=257,
        kv_seq_len=513,
        head_dim=128,
        layout="BNSD" if i < 2 else "TND",
        output_dtype="fp16" if i % 2 else "bf16",
        distribution="normal" if i % 2 else "uniform",
        seed=20260900 + i,
        **({"query_lengths": [257, 256], "kv_lengths": [513, 512]} if i >= 2 else {}),
    )
    for i in range(4)
]
# Dense 512/513 keys exercise the fused 512-column softmax and online max rescaling.
CASES += [
    scenario(
        batch_size=1,
        num_query_heads=2,
        num_kv_heads=1,
        query_seq_len=256,
        kv_seq_len=513,
        head_dim=128,
        layout=layout,
        output_dtype="bf16",
        special=special,
        distribution="uniform" if layout == "BNSD" else "normal",
    )
    for layout in ("BNSD", "TND")
    for special in ("dense", "zero", "empty", "partial_empty")
]

# Sparse Q blocks can start inside a 64-token quantization group or straddle its boundary.
CASES += [
    scenario(
        batch_size=1,
        num_query_heads=2,
        num_kv_heads=1,
        query_seq_len=q_len,
        kv_seq_len=385,
        head_dim=64,
        layout=layout,
        output_dtype="fp16",
        distribution="uniform",
        special="q_scale_groups",
        q_block_size=q_block,
    )
    for layout in ("BNSD", "TND")
    for q_block, q_len in ((32, 128), (96, 225), (65, 137))
]

# Exercise both sides of every AIV split boundary, with real and empty final tiles.
CASES += [
    scenario(
        batch_size=1,
        num_query_heads=2,
        num_kv_heads=2,
        query_seq_len=256 + tail,
        kv_seq_len=513,
        head_dim=64 if i % 2 == 0 else 128,
        layout=layout,
        output_dtype="fp16" if i % 2 == 0 else "bf16",
        special="empty" if i % 3 == 0 else "dense",
        distribution="uniform" if layout == "BNSD" else "normal",
        seed=20261000 + i,
    )
    for layout in ("BNSD", "TND")
    for i, tail in enumerate((1, 31, 32, 33, 63, 64, 65, 95, 96, 97, 127, 128))
]
# Four gathered KV tiles wrap the three-slot pipeline and exercise middle rescaling at D=64.
CASES += [
    scenario(
        batch_size=1,
        num_query_heads=2,
        num_kv_heads=1,
        query_seq_len=129,
        kv_seq_len=1537,
        head_dim=64,
        layout=layout,
        output_dtype="bf16",
        special="dense",
        distribution="uniform" if layout == "BNSD" else "normal",
    )
    for layout in ("BNSD", "TND")
]

# More than one task per core, with a three-tile period mixing empty and nonempty rows.
CASES += [
    scenario(
        batch_size=1,
        num_query_heads=64,
        num_kv_heads=1,
        query_seq_len=257,
        kv_seq_len=129,
        head_dim=64,
        layout=layout,
        output_dtype="bf16",
        special="partial_empty",
        distribution="uniform" if layout == "BNSD" else "normal",
    )
    for layout in ("BNSD", "TND")
]


# Padded nRound=512 must mask dequantized logits in both DN32 query blocks.
# Reuse the failing negative-logit seed; zero logits independently check valid-key counts.
CASES += [
    scenario(
        batch_size=1,
        num_query_heads=2,
        num_kv_heads=2,
        query_seq_len=288,
        kv_seq_len=497 if special == "dense" else 511,
        head_dim=64 if special == "dense" else 128,
        layout=layout,
        output_dtype="fp16" if special == "dense" else "bf16",
        special=special,
        distribution="normal",
        seed=20261002,
    )
    for layout in ("BNSD", "TND")
    for special in ("dense", "zero")
]


CASES += [
    scenario(
        batch_size=1,
        num_query_heads=1,
        num_kv_heads=1,
        query_seq_len=size,
        kv_seq_len=size,
        head_dim=64,
        special="constant_value",
    )
    for size in (256, 257)
]
# Exercise all layout/output keys, aligned and ragged blocks, and empty rows for fixed-scale P.
CASES += [dict(s, precision="mxfp8") for s in CASES if s["special"] != "q_scale_groups"]
# Identical inputs across modes, both layouts/output types, and LSE off/on.
CASES += [dict(s, inner_precise=6) for s in CASES[:4]]


# Prefix presence must preserve the upstream O identity between LSE modes.
CASES += [
    scenario(
        batch_size=1,
        num_query_heads=2,
        num_kv_heads=1,
        query_seq_len=257,
        kv_seq_len=513,
        head_dim=dim,
        precision="mxfp8",
        layout=layout,
        prefix=prefix,
        eff_rows=mode,
    )
    for layout, dim, prefix, mode in [
        ("BNSD", 64, "full", "preset"),
        ("BNSD", 128, "mixed", "preset"),
        ("TND", 64, "mixed", "uniform1-128"),
        ("TND", 128, "mixed", "q128_kv96"),
    ]
]
