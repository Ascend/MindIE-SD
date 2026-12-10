# Video VAE QBMM + SwiGLU

`mindiesd.layers._custom_ops.eagle_quant_batch_matmul_swiglu_vae` 将 INT8 矩阵乘、FP32 反量化与 bias、FP16 投影舍入和 FP32 SwiGLU 融为一个算子，输出 FP16，通道数为原投影的一半。已有 `eagle_quant_batch_matmul_swiglu` 入口继续拒绝 bias。

Ascend 910B 的输入契约如下：

| 输入 | 契约 |
| --- | --- |
| `x1` | 连续 INT8 ND 激活，有效形状 `[batch, M, K]` |
| `x2` | 连续 INT8 ND 或 FRACTAL_NZ 权重，有效形状 `[batch, K, N]` |
| `scale` | FP32 `[N]` 每通道 scale |
| `bias` | 必需的 FP32 `[N]` bias |
| `pertoken_scale` | 必需的 FP32 `[M]` 激活 scale |
| `output_dtype` | FP16；`None` 也选择 FP16 |
| `offset`、`group_size` | `None`、`0` |

所有输入必须在同一张 NPU。N 必须为正偶数；NZ 权重还要求 N/2 对齐到 16。NZ 权重采用物理 `[N,K]` 维度和 `transpose_x2=True`，在 NPU 上用 `torch_npu.npu_format_cast(weight, 29)` 一次性打包。CPU 驻留恢复 ND 权重后，需要在复用前重新打包。batch 维度支持相等 batch 或整矩阵广播。

算子保留 `npu_quant_matmul(..., bias=bias, output_dtype=torch.float16)` 后接 `npu_swiglu(..., dim=-1)` 的数值边界：先乘通道和 token scale，再加 bias；每个投影通道舍入到 FP16，提升到 FP32 计算 SwiGLU，最后输出舍入到 FP16。去掉中间舍入会改变计算。这是已量化投影的融合契约，INT8 量化本身与原浮点 linear 并不等价。

M 不超过 256 时，入口调用原生量化矩阵乘和 SwiGLU，保留 CANN 的 scale 相乘顺序。更大的 M 使用融合内核。设备回归用例覆盖小 M 及边界形状。

必须从同一版本重新构建 plugin 和 `eagle_quant_batch_matmul_swiglu` OPP。仅更新 plugin 不会更新已安装 kernel。用物理卡号执行独立设备测试：

```shell
MINDIE_TEST_DEVICE_ID=15 python -m pytest --test-mode NPU -q tests/ops/qbmm_swiglu_vae/test_qbmm_swiglu_vae.py
```

测试将融合结果与拆开的原生算子逐位比较，覆盖 ND/NZ 权重、M 尾块、不同通道 scale 和 Video VAE 投影形状。CPU shape 和输入契约由 `tests/UT/layers/test_qbmm_swiglu_vae_fake.py` 覆盖。
