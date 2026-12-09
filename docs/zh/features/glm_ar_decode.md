# GLM-Image-2 单 token 解码

`mindiesd.glm_ar_decode` 为 Ascend 950 上的自回归解码器提供 7 个 Triton 算子，每次处理一个 token。调用方负责专家网络计算、注意力矩阵乘法和压缩 KV 缓存的分配。集成时用可用性检查选择这条路径，其他设备沿用模型已有实现。

```python
from mindiesd import glm_ar_decode

if glm_ar_decode.is_npu_triton_ar_available():
    logits = glm_ar_decode.npu_triton_router_m1_gemv(x, router_weight)
    expanded, counts, weights = glm_ar_decode.npu_triton_moe_m1_route(
        logits, expert_bias, x, top_k=4, scaling_factor=routed_scaling_factor
    )
```

所有输入张量须在同一张 NPU 上。下表中的函数名均省略了 `npu_triton_` 前缀。

| 函数 | 输入与结果 |
| --- | --- |
| `router_m1_gemv` | 将 `[1, H]` 隐状态与 `[E, H]` 路由权重相乘，返回 `[1, E]` 的 FP32 路由分数。 |
| `moe_m1_route` | 用 sigmoid 分数加偏置选择专家。返回复制了 `K` 份的隐状态、每个专家接收的 token 数（int64，值为 0 或 1），以及按专家编号升序排列的 FP32 权重。权重由加偏置前的 sigmoid 分数计算。 |
| `moe_m1_finalize` | 对 `[K, H]` 专家输出加权，在 FP32 下加上共享专家输出，再以专家输出的数据类型返回 `[1, H]`。 |
| `masked_softmax` | 将同一个长度为 `L` 的加性掩码应用于 `[heads, L]` 的各个头，在 FP32 下计算 softmax 并转回输入分数的数据类型。整行被屏蔽时输出 NaN。 |
| `mla_m1_qkv_norm_krope_scatter` | 从拼接投影中分离 Q、KV 和旋转部分，分别对 Q 和 KV 做 RMSNorm，对 K 应用交错 RoPE，原位写入一行压缩缓存并返回归一化后的 Q。 |
| `mla_m1_extract_qnope` | 取各查询头投影中不参与旋转的前缀，生成连续的 `[1, heads, nope_dim]` 张量。 |
| `mla_m1_pack_qfull_rope` | 拼接经过吸收投影的查询和经过交错 RoPE 的查询尾部，返回 `[heads, kv_rank + rope_dim]`。 |

写缓存时，传入连续的 `[capacity, kv_rank + rope_dim]` 缓存，以及保存在设备上的单个 int32 或 int64 槽位索引。槽位超出容量时，算子保留所有缓存行并返回归一化后的查询。旋转维度须为偶数。捕获 NPU 图之前，先用目标形状完成预热。
