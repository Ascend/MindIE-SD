# Version Compatibility Notes

## Product Version Information

| Item | Content |
| -------- | ------ |
| Product Name | MindIE SD |
| Product Version | 3.3.0 |
| Version Type | Release |
| Maintenance Cycle | Three months |

## Related Product Version Compatibility

| Product Name | Version |
| -------- | ------ |
| CANN | 9.3.0 |
| TorchNPU | 26.2.0 |
| Ascend HDK | See the [CANN version compatibility notes](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/latest/softwareinst/releasenote/9.3.0-beta.2/release-notes.md) for compatible driver and firmware versions. |

## Version Compatibility

Use matching versions of MindIE components.

**Table 1** Software Version Compatibility

`Y` indicates a supported combination. `/` indicates that no compatibility entry is available.

| MindIE SD Version | CANN 9.3.0 | CANN 9.2.0 | CANN 9.1.0 | CANN 9.0.1 | CANN 9.0.0 | CANN 8.5.1 | CANN 8.5.0 |
| ----------------- | ---------- | ---------- | ---------- | ---------- | ---------- | ---------- | ---------- |
| 3.3.0 | Y | Y | Y | / | / | / | / |
| 3.2.0 | / | Y | Y | Y | Y | / | / |
| 3.1.0 | / | / | Y | Y | Y | / | / |
| 3.0.0 | / | / | / | / | Y | Y | Y |
| 2.3.0 | / | / | / | / | / | / | Y |

| MindIE SD Version | TorchNPU 26.2.0 | TorchNPU 26.1.0 | TorchNPU 26.0.0 | TorchNPU 7.3.0 |
| ----------------- | ---------- | ---------- | ---------- | ---------- |
| 3.3.0 | Y | Y | Y | / |
| 3.2.0 | Y | Y | Y | Y |
| 3.1.0 | / | Y | Y | Y |
| 3.0.0 | / | / | Y | Y |
| 2.3.0 | / | / | / | Y |

## Version Usage Notes

- Ascend 950PR and 950DT are the only products that support the linear and attention layers for 4/6 adaptive quantization, the `qbmm_swiglu_mxquant` fused operator, the `eagle_hadamard_quant`, `sigmoid_mul_dynamic_mx_quant`, and `ada_relu2_block_estimate` operators, the `sparse_block_estimate` fused kernel, and the Flex backend for `block_causal_attention`.
- The `eagle_indexed_gate_norm_modulate` and `eagle_quant_batch_matmul_swiglu` operators are available only on Atlas 800I A2 inference servers.
- The Flex backend for `block_causal_attention` requires FP16 or BF16 inputs with a head dimension of 128 and runs in eager inference outside graph capture. Selecting `flex` explicitly raises an error if the device, inputs, or prebuilt dependencies fail to meet its requirements. The default backend is `piecewise`.
- `transpose_dynamic_quant` depends on Triton-Ascend and requires NPU inputs.
- The native MXFP8 path for distributed sparse attention requires Ascend 950PR or 950DT products, CANN 9.2.0 beta.2 or later, and the native attention and metadata extensions on every rank. Combining Ulysses and CP requires input shards already rearranged in global RainFusion order, a batch size of 1, and a head dimension of 128.

## 3.3.0 Release Notes

### New Features

| No. | Details |
| :--- | :----------------------------------------------------------------------------------------------------------- |
| 1 | Distributed sparse attention. The new `mindiesd.parallel` module exports `distributed_sparse_attention` and the `ParallelState` class. It runs RainFusion rf_v2/rf_v3 sparse attention across devices with Ulysses or CP sequence-parallel shards. Collective communication can run serially or overlap with computation. Atlas 800I A2 inference servers and Atlas 800I A3 SuperPoD servers support the BF16/FP16 path. Ascend 950PR and 950DT products support the mixed-precision path (INT8 Q/K and FP8 V) and the native MXFP8 path with `rf_v3`. `ParallelState.quantized_comm` controls whether the mixed-precision and MXFP8 paths transfer data in quantized form and defaults to disabled. `sparse_attention` also adds `bsa_backend`, `exec_kernel`, and `pre_rearranged`. |
| 2 | Block-causal attention. The public API `mindiesd.block_causal_attention` accepts bidirectional token ranges through `spans`. Attention is causal across ranges and bidirectional within each range, without requiring callers to build a dense mask or split and concatenate Q/K/V. Backends include `piecewise` (segmented FA Score, the default), `flex` (prebuilt CATLASS DSL kernels), and `auto`. Auto tries Flex when the sequence has at least 28,000 tokens and at least eight causal or bidirectional segments, and the device, inputs, and execution mode meet the requirements. Otherwise it uses `piecewise`. The release branch supports bundling Flex dependencies and prebuilt NPU kernels in the wheel. This API targets multimodal prefill in models such as Qwen-Image-2.1. |
| 3 | Fused indexed modulation operators. `mindiesd.rms_norm_indexed_scale_shift` fuses weighted RMSNorm with per-row indexed scale and shift. It uses AscendC when the native operator is available on Ascend 950PR or 950DT products and Triton on other supported configurations. `mindiesd.layernorm_scale_shift_indexed` fuses parameter-table lookup and AdaLayerNorm in one kernel for FLUX.3 without materializing an intermediate gather. The native `eagle_indexed_gate_norm_modulate` operator fuses an indexed gated residual update, RMSNorm, and affine modulation. `mindiesd.fused_ops` adds Python wrappers for indexed normalization, indexed gating, and related Eagle fused operators. |
| 4 | Fused MX quantization operators. `mindiesd.rms_norm_indexed_scale_shift_dynamic_mx_quant` fuses RMSNorm, indexed AdaLN affine modulation, and dynamic MX quantization in blocks of 32 elements. `mindiesd.indexed_gate_rms_norm_scale_shift_dynamic_mx_quant` also includes a gated residual update. Both public APIs return quantized activations and E8M0 block scales and support FP8 E4M3/E5M2 and MXFP4 E2M1/E1M2 outputs. |
| 5 | Fused QKV split, normalization, and rotation. The public Triton API `mindiesd.split_qkv_norm_rope_concat` fuses packed QKV splitting, per-head Q/K RMSNorm, partial NeoX RoPE, and concatenation, with an optional copy of V. The native `eagle_split_norm_rope_concat` operator fuses packed QKV splitting, Q/K RMSNorm, RoPE, and output layout conversion on Atlas 800I A2 inference servers, Atlas 800I A3 SuperPoD servers, and Ascend 950PR and 950DT products. `mindiesd.norm_rope_concat` adds a Python API with independently configurable input and output layouts (BSND/BNSD). |
| 6 | Fused quantized matrix multiplication. The public CATLASS Python DSL API `mindiesd.qbmm_swiglu_mxquant` fuses QuantBatchMatmulV3, SwiGLU, and DynamicMxQuant with MXFP8/MXFP4 inputs and outputs. The native `eagle_quant_batch_matmul_swiglu` operator fuses INT8 matrix multiplication, FP32 dequantization, and SwiGLU, with ND and FRACTAL_NZ weight layouts. The public `mindiesd.transpose_dynamic_quant` API replaces the transpose, dynamic quantization, and transpose sequence with one kernel. |
| 7 | Fused MX quantization and gating. The native `eagle_hadamard_quant` operator applies blockwise Hadamard rotation to BF16 input and produces MXFP4 or MXFP8 values and E8M0 scales. The native `sigmoid_mul_dynamic_mx_quant` operator fuses sigmoid gating with dynamic grouped MX quantization. Both operators run only on Ascend 950PR and 950DT products. |
| 8 | FIR 1D resampling. The public `mindiesd.fir_resample1d` API accepts contiguous FP32 `[B, C, T]` inputs and uses a shared 12-tap filter, 2× upsampling, and replicate padding. It uses a polyphase Triton-Ascend kernel on supported Ascend NPUs and falls back to the PyTorch reference implementation otherwise. `mindiesd.is_fir_resample1d_supported` checks whether the optimized path is available. |
| 9 | MXFP4 Rotate-Hadamard Linear. `mindiesd.layers.quant.block_quant` adds `generate_hadamard_matrix` and `apply_hadamard_weight` for rotating linear layers with random Hadamard matrices before MXFP4 quantization. |
| 10 | 4/6 adaptive quantization. The quantization algorithm enum adds `MXFP4_FOUROVERSIX_DYNAMIC` and `W4A4_MXFP4_FOUROVERSIX_DYNAMIC`, with corresponding linear and attention layers. On the MXFP4 path, `quant_four_over_six_a5` quantizes linear activations and attention Q/K. Attention V uses dynamic MX quantization along the sequence axis. |
| 11 | Quantized attention enhancements. `quant_attention` adds `rotation_mode="hadamard"` to generate Q/K Hadamard rotation matrices at runtime. On Ascend 950DT, the native MXFP4 operator `torch.ops.mindiesd.quant_flash_attn` adds direct-call support for asymmetric head dimensions of 192 for Q/K and 128 for V. Eagle QBSA supports 4-bit Q/K/V inputs and adds optional LSE output via `softmax_lse_flag` on the qmode1 path for Ascend 950PR and 950DT products. |
| 12 | Independent block sparsity for reference images. `sparse_attention` adds `image_spans` and `image_sparsity`. RF-v2/RF-v3 multi-segment video attention uses these parameters to select the top-k reference-image KV blocks independently for video queries. Dense regions such as text and the first frame of every video segment retain dense attention. Both parameters default to `None` and must be supplied together. |
| 13 | Sparse block prediction. Adds `ada_relu2_block_estimate` for Ascend 950PR and 950DT products. `sparse_block_estimate` adds a fused kernel on the same products with support for BNSD layout, FP16/BF16 input, GQA, and partial Q/K sequence blocks. |
| 14 | Compilation backend extensions. Adds the `BackendMode` enum and `backend_mode` as the unified backend selector. Adds the npugraph_ex backend and `npugraph_ex_options`. Breakable Graph splits a graph at `aclgraph_breakpoints` and captures each segment as a static graph. Adds automatic fusion passes for GELU quantization (`enable_gelu_quant_fusion`) and RoPE casts (`enable_rope_cast_fusion`), along with FIA v2 custom operator metadata inference and Dynamo compatibility patches (`MINDIE_SD_DYNAMO_COMPAT_PATCHES`). If `backend_mode` is unset, the existing Boolean flags determine the route. GELU quantization fusion, RoPE cast fusion, and ACLGraph patterns are disabled by default. Residual Add + LayerNorm fusion and Dynamo compatibility patches are enabled by default. |
| 15 | Compilation fusion patterns. Adds a GroupNorm-to-SiLU fusion pattern and the public `mindiesd.group_norm_silu` API. Adds a Residual Add + LayerNorm pattern for BF16, FP32, and autocast, including residuals shared by multiple nodes and multiple hidden sizes. Wan2.2 TI2V-5B adds fused mixed-precision modulation with a Triton-Ascend kernel. |
| 16 | Forward hooks on cache hits. AttentionCache and DiTBlockCache run the model's forward pre-hooks and forward hooks on cache hits, following PyTorch Module call semantics. Hooks receive a copy of the cached result. Backward hooks, `always_call` hooks, or tracing trigger the native forward path without caching. |
| 17 | EPLB in MoE forward. `fused_moe()` and `moe()` add `eplb_hook` to apply expert layout updates from expert parallel load balancing during forward execution. In EP mode, updateable layers with EPLB enabled use the dynamic dispatcher, including when `top_k >= ep_size`. |
| 18 | Performance optimizations. A native BF16 Laser Attention path consumes BF16 Q/K and returns BF16, reducing input and output casts. FIA FP8 attention on Ascend 950PR and 950DT products groups long-sequence scheduling by KV head to improve cache locality across parallel KV heads. `eagle_split_norm_rope_concat` combines writeback for pairs of tokens. Distributed sparse attention streamlines quantization and packing for mixed-precision Ulysses. |
| 19 | Build support. The multi-Torch wheel build adds plugins for PyTorch 2.11, 2.12, and 2.13, bringing its build range to PyTorch 2.7–2.13. The build can bundle `block_causal_attention` Flex dependencies and prebuilt NPU kernels in the wheel. Check the released package for its plugin list and installation requirements. |
| 20 | Documentation and ecosystem. Upstream SGLang integrates MindIE SD quantized attention for MiniMax-H3. The vLLM-Omni joint image build scripts for Atlas 800I A2, Atlas 800I A3, and Ascend 950PR and 950DT update the PyPI dependency to `mindiesd==3.3.0` and add a daily image workflow. The model support matrix is organized by model type, hardware, and framework, with more detail on vLLM-Omni parallelism, sparsity, quantization, caching, and compilation, and entries such as MiniMax H3-Image. Adds a MiniMax-H3-Image inference guide and a Rotate-Hadamard Linear example. The existing MiniMax-H3 guide adds FlashGen four-step T2VA, SLA and native C7 W4A4 QAT, an offline FlashGen LoRA merge script, A3 Lite three-stage YAML deployment, and Atlas 800I A3 SuperPoD server test data. The existing Qwen-Image-2.1 guide expands deployment configurations and benchmark data. Quick Start now uses MiniMax-H3 in place of Wan2.1. The documentation adds a communication matrix appendix and a cache-hook design note and updates the architecture overview diagram. |
| 21 | Operator benchmarks. `mindie_bench` adds tests and reports for Eagle quantized block sparse attention (`eqbsa`) and sparse block prediction (`sbe`). |

### Modified Features

| No. | Details |
| :--- | :----------------------------------------------------------------------------------------------------------- |
| 1 | Residual gating implementation. `residual_gate_add` and `qwen_residual_gate_add` use native `torch.addcmul` to add the gated branch to the residual. |
| 2 | Quantized Flash Attention backend names. The `QuantFlashAttn` and `QuantFlashAttnMetadata` backend operator and ACLNN names gain the Eagle prefix to avoid conflicts with CANN operator names. The Python and PyTorch APIs continue to use `quant_flash_attn` and `quant_flash_attn_metadata` with their existing signatures. |
| 3 | EPLB authentication. The worker's `auth_key` argument is optional. When omitted, the worker reads `EPLB_AUTH_KEY`. If neither is provided, it generates a random key and logs a warning. The worker and scheduler need the same key to connect. |
| 4 | Frequency regulator API loading. The loader first looks for both the execution and workspace APIs in OAM and uses them as a pair when both are available. Otherwise it loads both APIs from the legacy library. |
| 5 | Release metadata. The root `version.py` supplies the version, which is normalized according to Python packaging rules for consistent wheel metadata, wheel filenames, and release archive names. |
| 6 | Dependencies. `requirements.txt` switches from exact Torch and TorchNPU pins to minimum versions (`torch>=2.9.0` and `torch_npu>=2.9.0`). It updates `triton-ascend` from 3.2.1 to 3.2.2.post2, corrects the ZeroMQ Python package name to `pyzmq`, and removes the unused `decorator` and `attrs` dependencies. |
| 7 | Test framework. `tests/UT` contains CPU tests, and `tests/ops` contains operator tests that require Ascend hardware. Use `tests/scripts/run_suites.py` to run tests. The full CPU suite checks 80% branch coverage for each file in `mindiesd/`. |

### Removed Features

| No. | Details |
| :--- | :----------------------------------------------------------------------------------------------------------- |
| 1 | Removes the `torch26` plugin variant from the release branch. If you use a multi-Torch wheel with PyTorch 2.6, switch to a PyTorch and TorchNPU combination supported by your 3.3.0 package before upgrading. |
| 2 | Removes `tests/run.py`, `tests/UT/run.py`, `tests/run_incremental.py`, `tests/run_incremental_test.sh`, and `tests/run_test.sh`. Use `tests/scripts/run_suites.py` with `--incremental` for incremental runs. |

### API Change Notes

This section covers API additions, modifications, deprecations, and removals at the code level. Editorial changes to documentation are outside its scope.

- New. The API was introduced in this version.
- Modified. The API changed since the previous version.
- Deprecated. The API stops evolving from the version that declares it deprecated and may be removed one year after the declaration.
- Removed. The API was removed in this version.

| Class Name / API Signature | Change Type | Description |
| :----------- | :------- | :------- |
| def mindiesd.block_causal_attention | New | Block-causal attention with `piecewise`, `flex`, and `auto` backends |
| class mindiesd.parallel.ParallelState | New | State for distributed attention. `quantized_comm` selects the transfer format for the mixed-precision and MXFP8 paths |
| def mindiesd.parallel.distributed_sparse_attention | New | Distributed sparse attention API exported from `mindiesd.parallel` |
| class mindiesd.RFMultiSpanPlan | New | RainFusion multi-span plan |
| def mindiesd.build_rf_attention_plan | New | Builds a RainFusion attention plan |
| def mindiesd.rf_multi_span_permutation | New | Computes the RainFusion multi-span permutation |
| def mindiesd.rms_norm_indexed_scale_shift | New | Fuses RMSNorm and indexed modulation |
| def mindiesd.rms_norm_indexed_scale_shift_dynamic_mx_quant | New | Fuses RMSNorm, indexed AdaLN affine modulation, and dynamic MX quantization with FP8 E4M3/E5M2 or MXFP4 E2M1/E1M2 outputs and E8M0 block scales |
| def mindiesd.indexed_gate_rms_norm_scale_shift_dynamic_mx_quant | New | Fuses indexed gated residual update, RMSNorm, indexed AdaLN affine modulation, and dynamic MX quantization with FP8 E4M3/E5M2 or MXFP4 E2M1/E1M2 outputs and E8M0 block scales |
| def mindiesd.layernorm_scale_shift_indexed | New | Fuses indexed parameter-table lookup with AdaLayerNorm |
| def mindiesd.group_norm_silu | New | Fuses GroupNorm and SiLU |
| def mindiesd.norm_rope_concat | New | Python API for fused LayerNorm/RMSNorm, RoPE, and KV Concat with independently configurable input and output layouts |
| def mindiesd.split_qkv_norm_rope_concat | New | Fuses packed QKV splitting, per-head Q/K RMSNorm, RoPE, and concatenation using Triton |
| def mindiesd.triton_split_qkv_norm_rope_concat | New | Direct Triton entry point for `split_qkv_norm_rope_concat` |
| def mindiesd.validate_split_qkv_norm_rope_concat_inputs | New | Validates inputs to `split_qkv_norm_rope_concat` |
| def mindiesd.qbmm_swiglu_mxquant | New | Fuses quantized matrix multiplication, SwiGLU, and dynamic MX quantization |
| def mindiesd.transpose_dynamic_quant | New | Fuses transpose with dynamic quantization |
| def mindiesd.fir_resample1d | New | FP32 FIR 1D resampling with a shared 12-tap filter and 2× upsampling. Uses Triton-Ascend when supported and PyTorch otherwise |
| def mindiesd.is_fir_resample1d_supported | New | Checks whether the input supports the Triton-Ascend FIR resampling path |
| def mindiesd.prepare_mxfp4_attention_metadata | New | Prepares metadata for MXFP4 quantized Flash Attention |
| def mindiesd.layers.quant.block_quant.generate_hadamard_matrix | New | Generates a random Hadamard matrix |
| def mindiesd.layers.quant.block_quant.apply_hadamard_weight | New | Applies Hadamard matrix multiplication |
| New torch.ops.mindiesd operators | New | indexed_adaln, eagle_split_norm_rope_concat, eagle_indexed_gate_norm_modulate, eagle_quant_batch_matmul_swiglu, eagle_rms_norm_indexed_scale_shift, eagle_hadamard_quant, sigmoid_mul_dynamic_mx_quant, ada_relu2_block_estimate, rms_norm_indexed_scale_shift_dynamic_mx_quant, indexed_gate_rms_norm_scale_shift_dynamic_mx_quant, split_qkv_norm_rope_concat (including no_v and out variants), transpose_dynamic_quant, and mixed_precision_modulation |
| Python wrappers in mindiesd.fused_ops | New | `eagle_split_norm_rope_concat`, `eagle_indexed_gate_norm_modulate`, `eagle_quant_batch_matmul_swiglu`, `rms_norm_indexed_scale_shift`, and `indexed_gate` |
| enum mindiesd.compilation.BackendMode | New | Compilation backend mode enum |
| class mindiesd.compilation.CompilationConfig | Modified | Adds `backend_mode`, `npugraph_ex_options`, `aclgraph_breakpoints`, and `aclgraph_enable_patterns` |
| mindiesd.compilation.CompilationConfig.fusion_patterns | Modified | Adds `enable_gelu_quant_fusion`, `gelu_quant_approximate`, `enable_rope_cast_fusion`, and `enable_add_layer_norm` |
| torch.ops.mindiesd.eagle_quant_block_sparse_attention | Modified | Supports 4-bit Q/K/V inputs and qmode1 LSE output on the supported devices via `softmax_lse_flag` |
| def mindiesd.attention_forward | Modified | Disables Dynamo tracing by default. To restore tracing, set `MINDIE_SD_ATTENTION_DYNAMO_DISABLE=0` before importing `mindiesd` |
| def mindiesd.quant_attention | Modified | Adds `rotation_mode` for runtime Hadamard rotation. When setting it, omit `q_rot` and `k_rot`. The MXFP4 path adds `qk_quant_fn` and `v_quant_fn` to override the Q/K and V quantizers |
| def mindiesd.sparse_attention | Modified | Adds `image_spans`, `image_sparsity`, `bsa_backend`, `exec_kernel`, and `pre_rearranged` |
| def mindiesd.fused_moe | Modified | Adds `eplb_hook` |
| def mindiesd.layers.moe.moe | Modified | Adds `eplb_hook` |
| class mindiesd.layers.moe.MoEEplbHook / EplbWeightUpdate | New | EPLB forward hook and expert weight update object |
| `from mindiesd.layers.moe.moe import resolve_dispatcher_class` | Modified | Adds `eplb` and rejects using EPLB with a static dispatcher in EP mode |
| class mindiesd.quantization.mode.QuantAlgorithm | Modified | Adds `MXFP4_FOUROVERSIX_DYNAMIC` and `W4A4_MXFP4_FOUROVERSIX_DYNAMIC` |
| def mindiesd.layers.residual_gate_add / qwen_residual_gate_add | Modified | Uses native `torch.addcmul` with the existing API signatures |
| Test entry scripts | Removed | Removes `tests/run.py`, `tests/UT/run.py`, `tests/run_incremental.py`, `tests/run_incremental_test.sh`, and `tests/run_test.sh` |

### Resolved Issues

| No. | Category | Issue Description |
| :--- | :--- | :------- |
| 1 | Operators and compilation | Some CANN versions place `prof_common.h` in `pkg_inc/profiling/`, causing the opapi build target to fail to find the header. |
| 2 | Operators and compilation | The build script removed write permissions from files and directories after a build. Non-root users could not overwrite the files when rebuilding in the same source directory. |
| 3 | Stability and precision | MXFP4 quantized Flash Attention computed incorrect results when physical and logical sequence lengths differed and had precision issues with the BSND layout. |
| 4 | Stability and precision | Dense MXFP4 attention computed the exponential in FP16, causing numerical error. The softmax denominator included padded KV positions, and large scores could cause overflow. |
| 5 | Stability and precision | `norm_rope_concat` lacked cross-pipeline synchronization when initializing the RoPE offset table, producing incorrect Q/K values when integrating Qwen-Image-2.1. |
| 6 | Stability and precision | The Wan AdaLayerNorm compilation pattern incorrectly matched graphs with mixed FP32 and BF16 dtypes. |
| 7 | Stability and precision | AttentionCache failed to invalidate the cache when computation raised an exception. Subsequent cache hits could reuse stale results. |
| 8 | Stability and precision | `ShareMemoryManager` failed to close its ZMQ socket during cleanup. Repeated calls to `init_share_memory()` leaked sockets. |
| 9 | Compatibility | FIA v2 custom operator metadata inference differed from the C++ plugin rules, causing graph breaks on the FP8 attention path. |
| 10 | Compatibility | Some TorchNPU environments wrapped `os.getenv`, causing Dynamo graph breaks when reading environment variables. |
| 11 | Usability | The EPLB worker raised `KeyError` when its authentication key was omitted. It now resolves the key in the same order as the scheduler. |
| 12 | Compatibility | A non-root user in an unprivileged container could fail to load a plugin because its owner or group differed even when the user had the necessary permissions. Plugin loading now checks actual access permissions. |

### Known Issues

| No. | Category | Issue Description |
| :--- | :--- | :------- |
| 1 | Usage restriction | SLA prefix KV protection is unavailable for the MiniMax-H3 Ref2VA task. Keep `protect_prefix_kv=false`. |

## Upgrade Impact

### Impact on Running Systems During Upgrade

- Business impact

  The software upgrade interrupts service.

- Network communication impact

  The upgrade has no impact on network communication.

### Impact on Running Systems After Upgrade

- If your application calls MindIE SD's ACLNN APIs directly, update both stages of `aclnnQuantFlashAttn` and `aclnnQuantFlashAttnMetadata` to the Eagle-prefixed names. Update both execution entry points (`aclnnEagleQuantFlashAttn` and `aclnnEagleQuantFlashAttnMetadata`) and their corresponding `GetWorkspaceSize` APIs.
- If your model uses AttentionCache or DiTBlockCache and registers forward pre-hooks or forward hooks, those hooks now run on cache hits. Remove any manual calls that run the same hooks on cache hits and verify the output.
- If your application uses `torch.compile(fullgraph=True)` with `mindiesd.attention_forward` inside the graph, verify that full-graph compilation works after upgrading. Version 3.3.0 disables Dynamo tracing for this API by default. To use it inside the graph, set `MINDIE_SD_ATTENTION_DYNAMO_DISABLE=0` before importing `mindiesd` and verify the result in your target environment.
- When compiling with `MindieSDBackend`, the compiler now attempts to fuse eligible Residual Add and LayerNorm operations by default. To use the 3.2.0 execution path, set `CompilationConfig.fusion_patterns.enable_add_layer_norm` to `False` before compiling.

## Virus Scan Results and Vulnerability Patch List

### Virus Scan Results

|Antivirus Software Name|Antivirus Software Version|Scan Time|Scan Result|
|---|---|---|---|
|QiAnXin|8.0.5.5260|2026-12-10 10:09:51|No viruses or malware.|
|Kaspersky|12.0.0.6672|2026-12-10 10:09:51|No viruses or malware.|
|Bitdefender|7.5.1.200224|2026-12-10 10:09:51|No viruses or malware.|

### Vulnerability Patch List

No new vulnerability patches in this version.

## Revision History

| Document Version | Release Date | Description |
| -------- | -------- | -------- |
| 01 | 2026-12-15 | First official release. |
