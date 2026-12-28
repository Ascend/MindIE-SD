#!/usr/bin/env python
# coding=utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.


from typing import Optional
import torch
import torch_npu

# pylint: disable=unexpected-keyword-arg  # RF-v3 accepts these after the prerequisite primitives PR
from .sparse_flash_attn_rf_v2 import (
    rain_fusion_attention,
    get_blockwise_mask,
    do_tensor_inv_rearrange,
    do_tensor_rearrange_pooling,
    do_multi_span_tensor_rearrange_pooling,
    get_multi_span_blockwise_mask,
)
from .sparse_flash_attn_ada_bsa import get_estimate_mask, ada_block_sparse_attention
from .sparse_flash_attn_rf_v3 import bsa_sparse_attention_v3
from ...utils.exception import ParametersInvalid
from ...utils.get_platform import NPUDevice, get_npu_device, is_a5_device
from ...utils.logs.logging import logger

MAX_TOKEN = 2147483647
A5_V3_INNER_PRECISE = 4


def check_params(input_layout, sparse_type):
    if input_layout not in ['BSND', 'BNSD']:
        raise ParametersInvalid(f"The input_layout must in ['BSND', 'BNSD'], but got {input_layout}.")
    if sparse_type not in [None, 'rf_v2', 'rf_v3', 'ada_bsa']:
        raise ParametersInvalid(f"sparse_type must be None, 'rf_v2', 'rf_v3' or 'ada_bsa', but got {sparse_type}.")


def _resolve_sparse_type_for_a5(sparse_type, inner_precise, precision="bf16"):
    """Route deprecated sparse types to their A5 replacements.

    Returns the (possibly remapped) ``sparse_type`` together with the
    ``inner_precise`` value that should be forwarded downstream.
    """
    if inner_precise == 6:
        if sparse_type != "rf_v3" or precision != "mix" or not is_a5_device() or not isinstance(inner_precise, int):
            raise ParametersInvalid("inner_precise=6 requires A5 RF-v3 with precision='mix'.")
        # Only the INT8 Q/K path supports this mode. Older native builds reject it at tiling.
        return sparse_type, inner_precise
    if not is_a5_device():
        return sparse_type, inner_precise

    if sparse_type == "ada_bsa":
        raise ParametersInvalid(
            "sparse_type='ada_bsa' is not supported on A5 devices. "
            "Please wait for the v2 (next generation) operator; "
            "in the meantime use sparse_type='rf_v3' or fall back to the dense path (sparse_type=None)."
        )

    if sparse_type == "rf_v2":
        if inner_precise != A5_V3_INNER_PRECISE:
            logger.debug(
                "[MindIE-SD/flash_attn] Sparse attention type remapped for A5. "
                "sparse_type=rf_v2, actual_sparse_type=rf_v3, expected_inner_precise=%s, actual_inner_precise=%s. "
                "possible_cause=rf_v2 is deprecated on A5 and rf_v3 requires a fixed inner_precise value. "
                "Troubleshooting: set sparse_type='rf_v3' and inner_precise=%s explicitly.",
                A5_V3_INNER_PRECISE,
                inner_precise,
                A5_V3_INNER_PRECISE,
            )
        else:
            logger.debug(
                "[MindIE-SD/flash_attn] Sparse attention type remapped for A5. "
                "sparse_type=rf_v2, actual_sparse_type=rf_v3. possible_cause=rf_v2 is deprecated on A5. "
                "Troubleshooting: set sparse_type='rf_v3' explicitly."
            )
        return "rf_v3", A5_V3_INNER_PRECISE

    if sparse_type == "rf_v3" and inner_precise != A5_V3_INNER_PRECISE:
        raise ParametersInvalid(
            f"A5 devices require inner_precise={A5_V3_INNER_PRECISE} for "
            f"sparse_type='rf_v3'; got {inner_precise}. "
            "Troubleshooting: pass inner_precise=4 explicitly, or use "
            "sparse_type='rf_v2' which is remapped to rf_v3 automatically."
        )

    return sparse_type, inner_precise


def _rf_kv_heads(q, k, v, head_axis, head_num, num_key_value_heads, precision, inner_precise):
    """Validate the unpadded RF self-attention contract before constructing a block mask."""
    device = get_npu_device()
    if isinstance(inner_precise, bool) or not isinstance(inner_precise, int):
        raise ParametersInvalid("inner_precise must be an integer.")
    if device == NPUDevice.A5:
        if precision != "mix" or inner_precise not in (4, 6):
            raise ParametersInvalid("RF GQA/LSE on A5 requires precision='mix' and inner_precise=4 or 6.")
    elif device not in (NPUDevice.A2, NPUDevice.A3) or precision != "bf16" or inner_precise != 0:
        raise ParametersInvalid("RF GQA/LSE requires A2/A3 BF16 with inner_precise=0 or A5 mix.")
    if any(not isinstance(x, torch.Tensor) or x.ndim != 4 or x.dtype != torch.bfloat16 for x in (q, k, v)):
        raise ParametersInvalid("RF GQA/LSE requires rank-4 BF16 Q/K/V.")
    if q.device != k.device or q.device != v.device or k.shape != v.shape:
        raise ParametersInvalid("Q/K/V must share a device and K/V must have matching shapes.")
    seq_axis = 3 - head_axis
    if q.shape[seq_axis] != k.shape[seq_axis] or any(x.shape[0] != 1 or x.shape[-1] != 128 for x in (q, k)):
        raise ParametersInvalid("RF GQA/LSE requires one unpadded self-attention sequence with head dim 128.")
    if not q.numel() or not k.numel():
        raise ParametersInvalid("Q/K/V must be nonempty.")
    kv_heads = k.shape[head_axis]
    for arg, actual in ((head_num, q.shape[head_axis]), (num_key_value_heads, kv_heads)):
        if arg is not None and (isinstance(arg, bool) or not isinstance(arg, int) or arg != actual):
            raise ParametersInvalid("head_num and num_key_value_heads must match Q and K/V respectively.")
    if head_num is None or head_num % kv_heads:
        raise ParametersInvalid("head_num must be a positive multiple of the K/V head count.")
    return kv_heads


def sparse_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    attn_mask: Optional[torch.Tensor] = None,
    scale: Optional[float] = None,
    is_causal: Optional[bool] = False,
    head_num: int = 1,
    input_layout: str = "BNSD",
    inner_precise: int = 0,
    # 稀疏参数
    sparse_type: Optional[str] = None,
    txt_len: int = 0,
    block_size: int = 128,
    latent_shape_q: Optional[list] = None,
    latent_shape_k: Optional[list] = None,
    video_spans: Optional[list] = None,
    keep_sink: Optional[bool] = True,
    keep_recent: Optional[bool] = True,
    cdf_threshold: float = 1.0,
    sparsity: float = 0.0,
    precision: str = "bf16",
    mxfp4_dst_type_max: float = 0.0,
    mxfp4_scale_alg: Optional[int] = None,
    bsa_backend: Optional[str] = None,
    exec_kernel: Optional[str] = None,
    pre_rearranged: bool = False,
    image_spans: Optional[list] = None,
    image_sparsity: Optional[float] = None,
    *,
    num_key_value_heads: Optional[int] = None,
    return_lse: bool = False,
    **kwargs,
):
    """
    Args:
        q ('torch.Tensor'):
            If 'input_layout' is 'BNSD', the shape of q is [batch, head, qseqlen, headdim];
            If 'input_layout' is 'BSND', the shape of q is [batch, qseqlen, head, headdim];
        k ('torch.Tensor'):
            If 'input_layout' is 'BNSD', the shape of k is [batch, head, kseqlen, headdim];
            If 'input_layout' is 'BSND', the shape of k is [batch, kseqlen, head, headdim];
        v ('torch.Tensor'):
            If 'input_layout' is 'BNSD', the shape of v is [batch, head, vseqlen, headdim];
            If 'input_layout' is 'BSND', the shape of v is [batch, vseqlen, head, headdim];
        attn_mask ('torch.Tensor', *optional*, defaults to `None`):
            Reserved for future use (planned for regularization).
        scale ('float', *optional*, defaults to `None`):
            The input scale of attention calculation formula, if not provided, will be set to 'headdim ** -0.5'.
        is_causal (bool, default to False):
            Whether to apply causal mask to the attention matrix.
        head_num (int, default to 1):
            Number of query heads.
        input_layout (str, default to 'BNSD'):
            The tensor layout, either 'BSND' or 'BNSD'.
        inner_precise (int, default to 0):
            0 represents high-precision; 1 represents high-performance.
            On A5 devices, when sparse_type='rf_v2' is routed to 'rf_v3', this value is forced to 4
            to preserve its original behavior. Explicit A5 RF-v3 mix also accepts 6
            with matching INT8 EagleQBSA plugin, host and kernel support.
        sparse_type (str, default to None):
            Sparse type: 'rf_v2', 'rf_v3', 'ada_bsa', or opt-in 'vsa2'.
            VSA2 requires vsa2_model='wan' or 'qwen'. vsa2_enabled=False
            selects dense attention; both models require explicit zero-based step_index.
            Validated 50-step presets use 97% fine sparsity for Wan (10120 tokens),
            and 95% for Qwen (2304 image tokens plus a positive text prefix).
            These fixed presets include compensation; the generic sparsity and
            block_size arguments do not configure VSA2. Dense text edges count
            toward the Qwen budget. Shapes or text lengths outside that budget
            use dense SDPA, preserving mask and scale.
            On A5 devices:
              - 'rf_v2' is automatically routed to 'rf_v3' (higher-performance equivalent).
              - 'ada_bsa' raises ParametersInvalid; a successor operator is planned for the next release.
        txt_len:
            Number of leading text tokens in the single-video layout for 'rf_v2' and 'rf_v3'.
        block_size (int, default to 128):
            Only supports 128.
        latent_shape_q (list, default to None):
            Grid (t, h, w) for the legacy single-video layout of 'rf_v2' and 'rf_v3'.
            The sequence contains txt_len + t*h*w tokens. Omit both grids for
            RF GQA, explicit num_key_value_heads (even for equal heads), or LSE.
        latent_shape_k (list, default to None):
            Optional key grid for the single-video layout. Native 'rf_v2' uses latent_shape_q
            for Q, K, and V. Legacy 'rf_v3' defaults to latent_shape_q. Omit this
            grid for RF GQA, explicit num_key_value_heads, or LSE.
        video_spans (list, default to None):
            RF GQA, explicit num_key_value_heads (even for equal heads), and LSE each require
            spans for nonzero sparsity.
            At zero sparsity, omit spans to keep all blocks in original token order.
            Spans describe one unpadded sequence. Each span is ``{"start": int, "latent_shape": [T, H, W]}``.
            For example, reference and target videos in one packed sequence use::

                video_spans = [
                    {"start": 5527, "latent_shape": [32, 24, 42]},  # reference
                    {"start": 38197, "latent_shape": [37, 24, 42]},  # target
                ]

            ``start`` is the physical token offset in Q/K/V, and a span covers
            ``[start, start + T * H * W)``. Spans must be ordered by ``start``,
            non-overlapping, and within the unpadded Q/K/V sequence. Text,
            images, audio, and other non-video rows may occur before, between,
            or after spans; they are kept as dense context.
            When supplied, it is mutually exclusive with ``txt_len`` and
            ``latent_shape_q``/``latent_shape_k``. Non-video query rows always remain dense.
            Only unprotected video queries can drop reference-image key blocks via image_sparsity.
            On A5, legacy RF-v2 calls use RF-v3 while preserving this layout.
        keep_sink (bool, default to True):
            Only takes effect when sparse_type ims 'ada_bsa'.
        keep_recent (bool, default to True):
            Only takes effect when sparse_type is 'ada_bsa'.
        cdf_threshold (float, default to 1.0):
            Only takes effect when sparse_type is 'ada_bsa'.
        sparsity:
            Target drop ratio for top-k KV block selection, in [0, 1). Zero keeps all video blocks.
            Text and protected first-frame KV blocks are additionally kept dense after top-k
            selection, so the realized drop ratio can be lower than this value.
        precision (str, default to 'bf16'):
            Kernel precision mode for sparse_type='rf_v3':
              - 'mix': EagleQBSA mixed precision (Q/K per-block INT8 + V per-channel FP8).
              - 'fp8': BSA FP8 path (Hadamard rotation + full FP8 block quantization of Q/K/V).
              - 'mxfp4': BSA MXFP4 path via aclnnBlockSparseAttentionV3 (Q/K Hadamard
                rotation retained, then FP4 E2M1 data + E8M0 scales; Q/K rowwise along
                the head dim, V columnwise along the sequence dim).
              - 'mxfp8': rotate Q/K, then quantize Q/K/V to FP8 E4M3 with a power-of-two FP32
                scale per sequence block. Requires Ascend 950PR/950DT.
              - 'bf16' (default) and 'fp16': unquantized attention with the corresponding input dtype.
        mxfp4_dst_type_max (float, default to 0.0):
            MXFP4 quantization range (dstTypeMax). 0 selects OCP scaling (quantMode=2);
            a positive value (typically in [6, 12]) selects CX scaling (quantMode=3).
        image_spans: Independent reference-image regions, each with start and latent_shape=[H,W].
            Requires video_spans; images must not overlap video regions.
            Also supported with grouped queries. Omit both image arguments to keep images dense.
        image_sparsity: Fraction of each reference image's key blocks dropped for queries in video_spans.
            Must be provided together with image_spans; both default to None.
            Protected first-frame query blocks remain dense.
        mxfp4_scale_alg (int, *optional*, defaults to `None`):
            Optional scale_alg forwarded to npu_dynamic_mx_quant on the MXFP4 path.
        bsa_backend (str, optional):
            Optional RF-v3 override. GQA, explicit K/V heads, LSE and full blocks use CANN
            for BF16 and Eagle for mix. Legacy calls retain their original dispatch.
        exec_kernel (str, optional):
            Compatibility selection 'eagle_bsa' maps to bsa_backend='eagle'.
        vsa2_model (str, keyword argument):
            Fixed VSA2 policy: 'wan' or 'qwen'. Passed through kwargs.
        vsa2_enabled (bool, keyword argument, default to True):
            False selects dense SDPA when sparse_type='vsa2'.
        step_index (int, keyword argument):
            Explicit zero-based denoising step for enabled VSA2.
        num_inference_steps (int, keyword argument, default to 50):
            Total denoising steps; validated VSA2 policies require 50.
        pre_rearranged (bool):
            BF16 RF-v3 inputs already follow RF order; preserve that output order.
        num_key_value_heads (int, keyword-only):
            RF K/V head count, inferred from K if omitted. Must divide head_num.
            Explicit values use the GQA layout rules even when equal to head_num.
        return_lse (bool, keyword-only):
            Return (out, lse) instead of out. LSE is the same kernel's FP32 natural-log
            normalizer [1, head_num, sequence] in original token order. GQA and LSE require
            unpadded BF16 self-attention (B=1, D=128). RF-v2 and RF-v3 use CANN BSA on
            A2/A3 (BF16, inner_precise=0). Use RF-v3 Eagle mix (4/6) on A5.
            Omitting both spans and grids at sparsity=0 keeps token order and uses all blocks.
    """
    if "learnable_sink" in kwargs:
        raise ParametersInvalid("sparse_attention does not support learnable_sink.")
    if not isinstance(return_lse, bool):
        raise ParametersInvalid("return_lse must be a bool.")
    rf_request = return_lse or num_key_value_heads is not None
    explicit_rf_v3 = sparse_type == "rf_v3"
    if rf_request and sparse_type not in ("rf_v2", "rf_v3"):
        raise ParametersInvalid("GQA and LSE require explicit RF-v2 or RF-v3.")
    if inner_precise == 7:
        raise ParametersInvalid("inner_precise=7 is unsupported.")
    if inner_precise == 6 and not explicit_rf_v3:
        raise ParametersInvalid("inner_precise=6 requires sparse_type='rf_v3'.")
    if sparse_type == "vsa2":
        from .vsa2.dispatch import dispatch

        if any(x is not None for x in (video_spans, image_spans, image_sparsity)) or pre_rearranged:
            raise ParametersInvalid("VSA2 does not accept explicit span layouts or pre_rearranged inputs")
        if bsa_backend not in (None, "cann") or exec_kernel is not None or precision != "bf16":
            raise ParametersInvalid("VSA2 requires BF16 with the CANN backend")
        return dispatch(
            q,
            k,
            v,
            model=kwargs.get("vsa2_model"),
            enabled=kwargs.get("vsa2_enabled", True),
            input_layout=input_layout,
            text_length=txt_len,
            step_index=kwargs.get("step_index"),
            num_inference_steps=kwargs.get("num_inference_steps", 50),
            attn_mask=attn_mask,
            scale=scale,
            is_causal=is_causal,
            supported_device=is_a5_device(),
        )
    check_params(input_layout, sparse_type)
    sparse_type, inner_precise = _resolve_sparse_type_for_a5(sparse_type, inner_precise, precision)
    if sparse_type == "rf_v3" and precision not in ("bf16", "fp16", "mix", "fp8", "mxfp8", "mxfp4"):
        raise ParametersInvalid("precision must be 'bf16', 'fp16', 'mix', 'fp8', 'mxfp8' or 'mxfp4'")
    if bsa_backend not in (None, "cann", "eagle"):
        raise ParametersInvalid("bsa_backend must be 'cann' or 'eagle'")
    if exec_kernel not in (None, "eagle_bsa"):
        raise ParametersInvalid("exec_kernel must be None or 'eagle_bsa'")
    if exec_kernel is not None and bsa_backend not in (None, "eagle"):
        raise ParametersInvalid("exec_kernel conflicts with bsa_backend")
    if (bsa_backend is not None or exec_kernel is not None) and sparse_type != "rf_v3":
        raise ParametersInvalid("backend selection requires sparse_type='rf_v3'")
    backend = bsa_backend or ("eagle" if exec_kernel or inner_precise == 6 else "cann")
    if inner_precise == 6 and backend != "eagle":
        raise ParametersInvalid("inner_precise=6 does not accept bsa_backend='cann'.")
    if backend == "eagle" and precision not in ("bf16", "fp16", "mix"):
        raise ParametersInvalid("bsa_backend='eagle' requires precision='bf16', 'fp16' or 'mix'")
    if not isinstance(pre_rearranged, bool):
        raise ParametersInvalid("pre_rearranged must be a bool")
    if pre_rearranged and (sparse_type != "rf_v3" or precision != "bf16"):
        raise ParametersInvalid("pre_rearranged requires BF16 RF-v3")
    if pre_rearranged and video_spans is None:
        raise ParametersInvalid("pre_rearranged requires video_spans")
    if (image_spans is None) != (image_sparsity is None):
        raise ParametersInvalid("image_spans and image_sparsity must be provided together or both omitted.")
    if image_sparsity is not None:
        if (
            isinstance(image_sparsity, bool)
            or not isinstance(image_sparsity, (int, float))
            or not 0 <= image_sparsity <= 1
        ):
            raise ParametersInvalid("image_sparsity must be a number within [0, 1].")
    if image_spans is not None and video_spans is None:
        raise ParametersInvalid("image_spans requires an explicit video_spans layout.")
    if video_spans is not None:
        if sparse_type not in ("rf_v2", "rf_v3"):
            raise ParametersInvalid("video_spans requires sparse_type='rf_v2' or sparse_type='rf_v3'.")
        if txt_len != 0 or latent_shape_q is not None or latent_shape_k is not None:
            raise ParametersInvalid("video_spans cannot be combined with txt_len, latent_shape_q, or latent_shape_k.")
    # RF-v2 GQA/LSE uses the binary-mask CANN BSA path. Legacy equal-head calls keep RF-v2 indices.
    use_bsa = sparse_type == "rf_v3"
    if sparse_type in ("rf_v2", "rf_v3"):
        head_axis = 1 if input_layout == "BNSD" else 2
        no_layout = video_spans is None and latent_shape_q is None
        gqa = (
            isinstance(q, torch.Tensor)
            and isinstance(k, torch.Tensor)
            and q.ndim == k.ndim == 4
            and q.shape[head_axis] != k.shape[head_axis]
        )
        if rf_request or gqa or (use_bsa and no_layout):
            if use_bsa and not explicit_rf_v3:
                raise ParametersInvalid("RF GQA/LSE on A5 requires explicit RF-v3.")
            required = "eagle" if precision == "mix" else "cann"
            if (bsa_backend or exec_kernel) and backend != required:
                raise ParametersInvalid(f"RF GQA/LSE with {precision} requires bsa_backend={required!r}.")
            backend = required
            use_bsa = True
            if block_size != 128 or attn_mask is not None or is_causal:
                raise ParametersInvalid(
                    "RF GQA/LSE requires non-causal attention with 128x128 blocks and no attn_mask."
                )
            if pre_rearranged or txt_len != 0 or latent_shape_q is not None or latent_shape_k is not None:
                raise ParametersInvalid("RF GQA/LSE supports only original-order inputs and optional span layouts.")
            if isinstance(sparsity, bool) or not isinstance(sparsity, (int, float)) or not 0 <= sparsity < 1:
                raise ParametersInvalid("sparsity must be a number in [0, 1).")
            if no_layout and sparsity != 0:
                raise ParametersInvalid("Nonzero RF sparsity requires video_spans.")
            num_key_value_heads = _rf_kv_heads(
                q, k, v, head_axis, head_num, num_key_value_heads, precision, inner_precise
            )
    batch, head_dim = q.shape[0], q.shape[-1]
    scale = head_dim**-0.5 if scale is None else scale

    if sparse_type == "rf_v2" and not use_bsa:
        if video_spans is not None:
            q_rf, k_rf, v_rf, qkv_pool, inverse, dense_blocks, first_frame_blocks, reference_plan = (
                do_multi_span_tensor_rearrange_pooling(
                    q, k, v, video_spans, block_size, input_layout, image_spans=image_spans, return_reference_plan=True
                )
            )
            select_idx, select_num_idx = get_multi_span_blockwise_mask(
                qkv_pool,
                sparsity,
                scale,
                dense_blocks,
                first_frame_blocks,
                input_layout,
                reference_plan=reference_plan,
                image_sparsity=image_sparsity,
            )
        else:
            q_rf, k_rf, v_rf, qkv_pool = do_tensor_rearrange_pooling(
                q, k, v, txt_len, block_size, latent_shape_q, latent_shape_k, input_layout
            )
            select_idx, select_num_idx = get_blockwise_mask(
                qkv_pool, txt_len, sparsity, scale, block_size, latent_shape_q, latent_shape_k, input_layout
            )

        if input_layout == "BSND":
            q_seq, kv_seq = q_rf.shape[1], k_rf.shape[1]
            layout = "TND"
            q_rf = q_rf.reshape(-1, head_num, head_dim)
            k_rf = k_rf.reshape(-1, head_num, head_dim)
            v_rf = v_rf.reshape(-1, head_num, head_dim)
        else:
            q_seq, kv_seq = q_rf.shape[2], k_rf.shape[2]
            layout = input_layout
        actual_seq_lengths = [q_seq for _ in range(batch)]
        actual_seq_lengths_kv = [kv_seq for _ in range(batch)]

        out = rain_fusion_attention(
            q_rf,
            k_rf,
            v_rf,
            scale=scale,
            head_num=head_num,
            input_layout=layout,
            select_idx=select_idx,
            select_num_idx=select_num_idx,
            blockshape=[block_size, block_size],
            actual_seq_lengths=actual_seq_lengths,
            actual_seq_lengths_kv=actual_seq_lengths_kv,
            inner_precise=inner_precise,
        )
        if layout == "TND":
            out = out.reshape(batch, q_seq, head_num, head_dim)
        if video_spans is not None:
            out = out.index_select(1 if input_layout == "BSND" else 2, inverse)
        else:
            out = do_tensor_inv_rearrange(out, txt_len, latent_shape_q, latent_shape_k, input_layout)
    elif use_bsa:
        out, _ = bsa_sparse_attention_v3(
            q,
            k,
            v,
            latent_shape_q=latent_shape_q,
            latent_shape_k=latent_shape_k,
            txt_len=txt_len,
            block_size=block_size,
            sparsity=sparsity,
            input_layout=input_layout,
            head_num=head_num,
            scale=scale,
            inner_precise=inner_precise,
            video_spans=video_spans,
            image_spans=image_spans,
            image_sparsity=image_sparsity,
            precision=precision,
            mxfp4_dst_type_max=mxfp4_dst_type_max,
            mxfp4_scale_alg=mxfp4_scale_alg,
            bsa_backend=backend,
            pre_rearranged=pre_rearranged,
            num_key_value_heads=num_key_value_heads,
            return_lse=return_lse,
        )
    elif sparse_type == "ada_bsa":
        smask, sct = get_estimate_mask(
            q,
            k,
            v,
            scale=scale,
            head_num=head_num,
            is_causal=is_causal,
            input_layout=input_layout,
            keep_sink=keep_sink,
            keep_recent=keep_recent,
            sparsity=sparsity,
            cdf_threshold=cdf_threshold,
            sparse_size=block_size,
        )
        out = ada_block_sparse_attention(
            q,
            k,
            v,
            smask,
            sct,
            scale=scale,
            head_num=head_num,
            is_causal=is_causal,
            input_layout=input_layout,
            sparse_size=block_size,
        )
    elif sparse_type is None:
        out = torch_npu.npu_fusion_attention(  # pylint: disable=no-member
            q,
            k,
            v,
            input_layout=input_layout,
            scale=scale,
            pre_tockens=MAX_TOKEN,
            next_tockens=MAX_TOKEN,
            head_num=head_num,
        )[0]
    else:
        raise ParametersInvalid(f"sparse_type must be None, 'rf_v2' or 'ada_bsa', but got {sparse_type}.")
    return out
