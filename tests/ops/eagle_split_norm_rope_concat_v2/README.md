# EagleSplitNormRopeConcat V2 调用与测试

[公开接口 `mindiesd.fused_ops.eagle_split_norm_rope_concat_v2`](../../../mindiesd/fused_ops.py) 将 QKV 拆成三路，对 Q、K 的完整头维做 RMSNorm，再对指定通道做 RoPE。V 只随布局和行顺序搬运。
V2 仅支持 Ascend 950。

## 按操作选择调用方式

| 需要的操作 | QKV 形状 | 关键参数 | 返回值 |
| --- | --- | --- | --- |
| [按头拆分](#按头拆分) | `[S,N,D]` 或 `[B,S,N,D]` | `split_sizes=[Hq,Hk,Hv]`，三者之和为 N | `q, k, v` |
| [交错拆分与分组旋转](#交错拆分与分组旋转) | `[S,H,3,D]` 或 `[B,H,S,3,D]` | `split_sizes=None`，用 `rotary_dim` 指定各段宽度 | `q, k, v` |
| [旋转前 K 缓存](#旋转前-k-缓存) | `[S,H,3,128]` | 在交错拆分的基础上显式传 `k_cache_mode=0/1/2` | `q, k, v, k_cache` |
| [按索引重排](#按索引重排) | `[S,72,128]` | `token_indices` 选源行，`weight_indices` 选权重组 | `q, k, v` |

示例中的输入均为同一张 NPU 上的连续张量。B 为批次大小，S 为序列长度，H 为头数，D 为每头维度。
先导入函数，再按需选择示例。完整参数见[接口](#接口)，各路输入输出形状见[输入输出布局](#输入输出布局)。

```python
from mindiesd.fused_ops import eagle_split_norm_rope_concat_v2
```

### 按头拆分

当输入沿头轴依次存放全部 Q 头、K 头、V 头时，传入各自的头数。
下面将 SND `[S,12,128]` 拆成 8、2、2 个头。权重各为 `[128]`，相位表各为 `[S,64]`，所有输入均为 BF16，默认旋转完整的 128 维。

```python
q, k, v = eagle_split_norm_rope_concat_v2(
    qkv, q_weight, k_weight, rope_cos, rope_sin,
    split_sizes=[8, 2, 2], norm_type=3, rope_mode=1, output_bnsd=True,
)
# q: BNSD [1, 8, S, 128]    k, v: BNSD [1, 2, S, 128]
```

同一输入传 `output_bnsd=False` 时，Q 为 SND `[S,8,128]`，K、V 各为 SND `[S,2,128]`。只做无权重 RMSNorm 时，传 `q_weight=None`、`k_weight=None` 和 `norm_type=2`。

### 交错拆分与分组旋转

当每个头内依次存放 Q、K、V 时，显式传 `split_sizes=None`。
下例使用 BF16 输入 SH3D `[S,H,3,128]` 和两份 BF16 权重 `[128]`，两张 FP32 相位表各为 `[S,64]`。

```python
q, k, v = eagle_split_norm_rope_concat_v2(
    qkv, q_weight, k_weight, rope_cos, rope_sin,
    split_sizes=None, norm_type=3, rope_mode=1,
    epsilon=1e-6, output_bnsd=False,
    rotary_dim=[32, 48, 48], rope_fused=False, norm_bf16_gain=True,
)
# q, k, v: SND [S, H, 128]
```

- **分组旋转**时，各段独立配对前后两半。上例的三段依次使用 16、24、24 列相位。按头拼接的输入也可以使用 `rotary_dim`。
- **只旋转前 32 维**时，改用 `rotary_dim=[32]` 和两张 `[S,16]` 半宽表。仍对 128 维归一化，后 96 维保留乘权结果。
- **乘权精度**由 `norm_bf16_gain` 控制。设为 `True` 时在乘权前后各舍入一次到 BF16，优先于 `norm_out_fp32`。
- **旋转精度**由 `rope_fused` 独立控制，默认分步计算，设为 `True` 使用 FP32 FMA。

### 旋转前 K 缓存

需要额外保留 K 时，沿用上例的 BF16 交错输入、权重和 FP32 半宽表。下例使用 FMA 旋转，额外返回乘权后、旋转前的 K。

```python
q, k, v, k_cache = eagle_split_norm_rope_concat_v2(
    qkv, q_weight, k_weight, rope_cos, rope_sin,
    split_sizes=None, norm_type=3, rope_mode=1,
    epsilon=1e-6, output_bnsd=False,
    rotary_dim=[32, 48, 48], rope_fused=True, norm_bf16_gain=True,
    k_cache_mode=2,
)
# q, k, v, k_cache: SND [S, H, 128]
```

| `k_cache_mode` | 公开接口返回 | 第四项的内容 |
| --- | --- | --- |
| 省略或 `None` | 三项 | 无第四项 |
| `0` | 四项 | `None`，不分配缓存 |
| `1` | 四项 | 拆分后、归一化前的原始 K |
| `2` | 四项 | 乘权并完成第二次 BF16 舍入后、旋转前的 K |

三个整数模式都要求 BF16 `[S,H,3,128]` 输入、`split_sizes=None`、`norm_type=3`、`norm_bf16_gain=True`、`rope_mode=1` 和 `output_bnsd=False`。
只支持 `rotary_dim=[32,48,48]` 或 `[32]`，相位表宽度分别为 64 或 16。`rope_fused` 可独立切换。
实际输出张量均为连续 BF16 `[S,H,128]`。S 为 0 时直接返回空张量，跳过设备计算。

### 按索引重排

仅 Ascend 950 支持，序列长度满足 `1 <= S <= 233016`。传入 `token_indices` 后，输出第 `t` 行读取 `qkv[token_indices[t]]`，
使用第 `t` 行的 cos、sin 和权重组。V 只做相同的行重排。
例如索引值为 `[2,0,1]` 时，输出的第 0 行取自输入第 2 行，使用相位表第 0 行。

**所有行共享权重**时，输入为 BF16 SND `[S,72,128]`，Q/K 权重各为 FP32 `[128]`，cos、sin 各为连续 FP32 `[S,48]`。
Q、K 的前 96 维按 48 对通道旋转，后 32 维保留归一化乘权结果。

```python
q, k, v = eagle_split_norm_rope_concat_v2(
    qkv, q_weight, k_weight, rope_cos, rope_sin,
    split_sizes=[24, 24, 24], norm_type=3, rope_mode=1,
    rotary_dim=[96], epsilon=1e-6, output_bnsd=False, norm_out_fp32=True,
    token_indices=token_indices,
)
# q, k, v: SND [S, 24, 128]，均为 BF16
```

**按行选择三组权重**时，Q/K 权重各为 FP32 `[3,128]`，`weight_indices[t]` 取 0、1 或 2。
算子直接乘传入的权重。若输入是增量权重 `[384]`、按 `[sin, cos]` 拼接的 FP32 相位表 `[S,96]` 和展平的 BF16 QKV `[S,9216]`，可按下例准备。

```python
# 仅增量权重需要加 1，加载权重时转换一次
q_weight = (q_delta.float() + 1).view(3, 128)
k_weight = (k_delta.float() + 1).view(3, 128)

# 相位表更新时拆分一次，调用顺序为 cos、sin
rope_sin, rope_cos = (part.contiguous() for part in rope.split(48, dim=-1))

q, k, v = eagle_split_norm_rope_concat_v2(
    qkv_flat.view(-1, 72, 128), q_weight, k_weight, rope_cos, rope_sin,
    split_sizes=[24, 24, 24], norm_type=3, rope_mode=1,
    rotary_dim=[96], epsilon=1e-6, output_bnsd=False, norm_out_fp32=True,
    token_indices=token_indices, weight_indices=weight_indices,
)
# q, k, v: SND [S, 24, 128]
```

- 索引张量均为连续的 INT32 或 INT64 `[S]`，可以混用位宽。`token_indices` 必须是 `0` 到 `S-1` 的排列。共享权重可省略 `weight_indices`，三组权重必须提供。
- 默认 `validate_indices=True` 在 CPU 校验排列及组号。只有上游已完成校验时才设为 `False`，以跳过每次调用时的索引回读。
- 索引重排只支持单段 Half 旋转，须传 `rotary_dim=[96]`。`[48,48]` 会改变配对，无法用于索引重排。
- 保持 `rope_fused=False`、`norm_bf16_gain=False`，省略 `k_cache_mode`。显式传 `k_cache_mode=0` 也会报错。

## 接口

| 参数 | 约束与默认值 |
| --- | --- |
| `qkv` | FP16 或 BF16，连续 ND，输入形状见下方布局表。各分量头数为 1 到 128 |
| `q_weight`、`k_weight` | 普通调用默认与 QKV 同类型，形状为 `[D]`。`norm_type=3` 时必填，`2` 时可传 `None`。按头拆分的 BF16 QKV 在 D=128、FP32 相位表、`norm_type=3`、`norm_out_fp32=True`、`norm_bf16_gain=False` 时也可传两份 FP32 `[128]`。索引重排使用两份同形状的 FP32 `[128]` 或 `[3,128]` |
| `rope_cos`、`rope_sin` | 同形状、同类型。支持 `[S,W]`、`[Bc,S,W]` 或 `[Bc,S,1,W]`，Bc 为 1 或 B，W 为 R 或 R/2。与 QKV 同类型，BF16 QKV 也可使用 FP32 表 |
| `split_sizes` | 必填。`[Hq,Hk,Hv]` 指定按头拼接的布局，`None` 指定交错布局 |
| `norm_type` | 必填。2 为 RMSNorm，3 为带权重的 RMSNorm，均沿完整 D 归一化 |
| `rope_mode` | 必填。0 在组内配对相邻通道，1 在组内配对前后两半 |
| `rotary_dim` | 1 至 64 个正偶数构成的列表，按顺序指定各段宽度。旋转前缀长度 R 为各段宽度之和。D=128 时 R 取 32、64、96、128，默认 `None` 等效于 `[128]`。D=64 时须显式传入合计 48 的列表，仅模式 0 支持多段 |
| `epsilon` | 转为 FP32 后为有限正数，默认 `1e-5` |
| `output_bnsd` | 默认 `True`，输出 BNSD。设为 `False` 时，输入含批次维则输出 BSND，否则输出 SND |
| `norm_out_fp32` | 默认 `False`，先将 RMSNorm 结果舍入到输入类型。设为 `True` 时保留 FP32 进入 RoPE |
| `rope_fused` | 默认 `False`，FP32 分步乘加。设为 `True` 启用 FP32 FMA |
| `norm_bf16_gain` | 默认 `False`。开启时在乘权前后各舍入一次到 BF16，优先于 `norm_out_fp32`。D=128 时先用 FP32 开平方，再做高精度除法求倒数 |
| `k_cache_mode` | 默认 `None`，返回 `(q, k, v)`。显式传 0、1、2 时返回 `(q, k, v, k_cache)`，详见[旋转前 K 缓存](#旋转前-k-缓存) |
| `token_indices` | 默认 `None`。传入时启用[按索引重排](#按索引重排)，每个输出位置指定一个输入行号 |
| `weight_indices` | 默认 `None`。与 `token_indices` 一起使用，三组权重时为每个输出位置指定权重组 |
| `validate_indices` | 默认 `True`。控制索引值校验，不影响形状、类型及设备校验 |

从 V1 迁移时，将标量宽度改为单元素列表，例如将 `rotary_dim=96` 改为 `rotary_dim=[96]`。多段旋转直接传入各段宽度，无需另传总宽度。
从 `norm_out_fp32` 起均为仅限关键字参数。所有输入张量须连续且位于同一张 NPU，输出张量连续且与 QKV 同类型。
直接调用 `torch.ops.mindiesd.eagle_split_norm_rope_concat_v2` 时，底层固定返回四项，未启用缓存时第四项为 `None`。
底层的 `norm_query_weight`、`norm_key_weight`、`head_counts`、`rope_type`、`eps` 分别对应公开接口的
`q_weight`、`k_weight`、`split_sizes`、`rope_mode`、`epsilon`。直接解包底层调用的代码需接收第四项，或改用上面的公开接口。

## 输入输出布局

`output_bnsd=True` 时，Q、K、V 统一输出 BNSD，无批次维的输入会补一个大小为 1 的批次维。
`output_bnsd=False` 时，是否保留批次维由输入布局决定。即使 B=1，BSND 和 BHS3D 输入也会输出四维 BSND。

表中 `N=Hq+Hk+Hv`。对 Q、K、V 三路，`Hx` 分别取 `Hq`、`Hk`、`Hv`。交错输入的三路头数均为 H。

| `qkv` 输入布局与形状 | `split_sizes` | `output_bnsd=False` 每路输出 | `output_bnsd=True` 每路输出 |
| --- | --- | --- | --- |
| SND `[S,N,D]` | `[Hq,Hk,Hv]` | SND `[S,Hx,D]` | BNSD `[1,Hx,S,D]` |
| BSND `[B,S,N,D]` | `[Hq,Hk,Hv]` | BSND `[B,S,Hx,D]` | BNSD `[B,Hx,S,D]` |
| SH3D `[S,H,3,D]` | `None` | SND `[S,H,D]` | BNSD `[1,H,S,D]` |
| BHS3D `[B,H,S,3,D]` | `None` | BSND `[B,S,H,D]` | BNSD `[B,H,S,D]` |

按索引重排和显式指定 `k_cache_mode=0/1/2` 的调用都要求 `output_bnsd=False`。按索引重排时，SND `[S,72,128]` 拆成三个 SND `[S,24,128]`。
使用 SH3D `[S,H,3,128]` 生成 K 缓存时，Q、K、V 和实际返回的 `k_cache` 都是 SND `[S,H,128]`。

所有输入张量均须连续。交错输入显式传 `split_sizes=None`，空列表无效。
交错维按 Q、K、V 排列。四维输入给出头数列表时始终是 BSND，即使 N 为 3。
各核继续分担连续 Token，SH3D 跨步搬入，BHS3D 沿同一 Head 的序列方向搬入。
Q/K 在 UB 内按 Token、Head 排列，V 直接按输出顺序搬入。

## 测试入口

在仓根执行。Ascend 950 上请使用匹配的 CANN、PyTorch、torch_npu、插件与算子包。索引重排新增了可选 ACLNN 输入。
设置 `ASCEND_COMPUTE_UNIT=ascend950`，构建精度套件时同时启用 `ASCEND_OP_NAME='eagle_split_norm_rope_concat;eagle_split_norm_rope_concat_v2'`，用于逐位验证按头拆分的结果。

```bash
op=eagle_split_norm_rope_concat_v2
dir=tests/ops/$op
accuracy="$dir/run_${op}_prod_accuracy.sh"
perf="$dir/run_${op}_msprof_op.sh"
profile="$dir/profile_${op}_prod.py"

# CPU 计划与推导检查
c++ -std=c++17 -I"csrc/ops/$op/op_host" "$dir/host_ut/test_fp32_gamma_plan.cpp" -o /tmp/test_fp32_gamma_plan
/tmp/test_fp32_gamma_plan
python -m pytest -q tests/UT/test_eagle_split_v2_pro.py
python -m pytest -q tests/UT/layers/test_custom_ops_cpu.py -k indexed_v2_meta

# 小规模精度、边界、真实注册接口和图捕获
python -m pytest --test-mode=NPU -q "$dir"
python -m pytest --test-mode=NPU -q "$dir/test_$op.py" -k indexed
python tests/scripts/run_suites.py --npu_only "$dir"

# 预览只解析计划
bash "$accuracy" --help
bash "$accuracy" --dry-run
bash "$perf" --dry-run
```

`python tests/scripts/run_suites.py --all` 分开运行 CPU、NPU 的 pytest 集合。大规模精度、压测、性能均需显式启动。
小规模测试使用仓库的设备分配，可用 `MINDIE_TEST_DEVICE_ID` 选择可见序号。其他芯片跳过 V2，小规模之外的脚本要求 Ascend 950。

## 生产输入和筛选

[场景定义](cases.py) 共 6 种 QKV 形状、10 个配置。大规模精度和压测复用这 10 个配置，性能逐个使用相同形状、布局、类型和属性。
输入 `qkv` 与实际输出张量均为连续 BF16，D=128，`norm_type=3`，`rope_mode=1`。
这 10 组配置的 Q、K、V 头数相等，表中输出形状分别适用于每一路。权重和相位表的形状与类型也分别适用于列中的两个输入。

| `qkv` 输入布局与形状 | `output_bnsd` | Q、K、V 各自输出布局与形状 | `k_cache_mode` | `k_cache` 布局与形状 | `q_weight` / `k_weight` | `rope_cos` / `rope_sin` | `rotary_dim` | `norm_out_fp32` | `rope_fused` | `norm_bf16_gain` | 精度分布 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| BSND [1,5672,168,128] | True | BNSD [1,56,5672,128] | None | 无第四项 | [128] BF16 | [1,5672,1,128] BF16 | [128] | False | False | False | 正态 |
| BSND [1,5672,168,128] | True | BNSD [1,56,5672,128] | None | 无第四项 | [128] BF16 | [1,5672,1,96] BF16 | [96] | True | False | False | 均匀 |
| BSND [1,5672,168,128] | True | BNSD [1,56,5672,128] | None | 无第四项 | [128] BF16 | [1,5672,1,96] BF16 | [48,48] | True | False | False | 正态 |
| BHS3D [1,32,16512,3,128] | True | BNSD [1,32,16512,128] | None | 无第四项 | [128] BF16 | [16512,64] FP32 | [32,48,48] | True | False | False | 均匀 |
| SH3D [3096,8,3,128] | False | SND [3096,8,128] | 0 | None | [128] BF16 | [3096,64] FP32 | [32,48,48] | False | False | True | 正态 |
| SH3D [3096,8,3,128] | False | SND [3096,8,128] | 2 | SND [3096,8,128] | [128] BF16 | [3096,64] FP32 | [32,48,48] | False | True | True | 均匀 |
| SH3D [25,8,3,128] | False | SND [25,8,128] | 1 | SND [25,8,128] | [128] BF16 | [25,16] FP32 | [32] | False | False | True | 正态 |
| SH3D [3096,32,3,128] | False | SND [3096,32,128] | 0 | None | [128] BF16 | [3096,64] FP32 | [32,48,48] | False | True | True | 均匀 |
| SND [28908,72,128] | False | SND [28908,24,128] | None | 无第四项 | [128] FP32 | [28908,48] FP32 | [96] | True | False | False | 均匀 |
| SND [28908,72,128] | False | SND [28908,24,128] | None | 无第四项 | [3,128] FP32 | [28908,48] FP32 | [96] | True | False | False | 正态 |

`k_cache_mode=None` 时只返回 Q、K、V。传 `0` 时第四项为 `None`，传 `1` 或 `2` 时分别返回原始 K 或归一化后、旋转前的 K，布局和形状与 K 相同。

- `--suite v2` 选前四行。BSND 的 Q/K/V 各 56 头，`epsilon=1e-5`。BHS3D 按 32 头交错拆分。
- `--suite pro` 选四行 SH3D。仅这四行开启 `norm_bf16_gain`，覆盖不写缓存、原始 K、归一化 K。32 头复用长度 3096 作为代表值。
  除 BSND 外均使用 `epsilon=1e-6`。
- `--suite indexed` 选最后两行。使用 `rotary_dim=[96]`。Q/K/V 各 24 头，权重为 FP32 [128] 或 [3,128]。按 28644、250、14 构造三类标记并打乱，
  由稳定排序的逆置换生成 INT64 源行号，INT32 组号按输出位置读取。固定生成的合法索引使用 `validate_indices=False`，严格校验由 pytest 覆盖。

省略筛选项时执行全部匹配项，多项取交集。无匹配组合在选卡前报错。单配置信息也可从 `--help` 中逐行复制。
下面两条命令选中同一组按索引重排的输入。

```bash
bash "$accuracy" --qkv-shape 28908 72 128 --weight-groups 3 --dry-run
bash "$perf" --suite indexed --weight-groups 3 --dry-run
bash "$perf" --qkv-shape 3096 8 3 128 --k-cache-mode 2 --dry-run
```

## 精度和固定输入压测

- 在 950 上按目录收集 276 项，包括[主文件](test_eagle_split_norm_rope_concat_v2.py)的 262 项和[普通路径 FP32 gamma](test_plain_fp32_gamma.py) 的 14 项。主文件含 10 项 Indexed，随机精度中基础路径 58 项、FMA 24 项、Indexed 6 项，每类正态和均匀各半。
  另有 4 项用 5 个头同时覆盖多头和尾头的 RMSNorm 舍入边界，分别验证单段、分组及两种乘加模式。
  交叉覆盖 FP16/BF16、全宽与半宽表、两种旋转方式、不等宽段、合法尾块、独立头数、空序列、索引位宽及缓存切换。
  接口负例覆盖原生算子、FakeTensor 和 Meta。CPU 另有两项 Indexed 推导测试。独立参数组合按分支和后端展开，等价表达与重复调用放在同一项核对。
- 小规模计算由 [CPU 参考](accuracy_common.py) 按归一化、乘权舍入、分段旋转和输出布局计算。FMA 先舍入带符号的正弦乘积再做融合乘加。
  [Indexed 参考](indexed_common.py) 独立选取源行和权重，再计算完整头的 RMSNorm 与前 96 维旋转，额外对照分组 NPU RMSNorm 和 RoPE。
- 大规模在同卡上用 NPU 小算子组合对照。Q、K 和归一化 K 的硬要求为 cosine ≥ 0.99 且模长比在 [0.9,1.1]。
  误差统计分块使用 FP64。按实际输出格式，FP16、BF16 的 atol 与 rtol 分别取 2⁻¹⁰、2⁻⁷。
  满足 `abs(a-g) <= atol + rtol * abs(g)` 的比例至少 99%，最大误差不超过 `max(0.1, 32 × ULP)`，ULP 取最大误差点参考值对应的间距。
  这两项混合容差在小规模为硬门禁，在大规模报告实测值和是否达标。V、原始 K 和固定输入复跑检查位模式，包括正负零。
- 大规模使用种子 20261017。每份普通浮点输入在 CPU 独立采样，均匀分布为 U[-5,5]，正态分布逐输入抽取均值 U[-5,5] 和标准差 U[0.1,2]，不钳位。
  Indexed 先生成两份增量权重，V2 输入为 FP32 的 `1 + delta`。日志记录参数及设备张量的实际形状、类型和步长。

```bash
# 默认先做全部精度，再用每组独立基线以外的 1000 次调用验证稳定性
bash "$accuracy" --device-id 1 2
bash "$accuracy" --device-id 1 --suite indexed --mode accuracy
bash "$accuracy" --device-id 1 --mode stress --weight-groups 3 --stress-runs 10
```

`--mode` 支持 `all`、`accuracy`、`stress`。多卡按场景分配，每卡一个工作进程。压测复用固定输入、索引和基线，每轮同步、校验输入和全部输出、保存结果。
首轮、每 10 轮、末轮或距上次报告已满 30 秒的轮末输出进度。DUT 与同步、校验、落盘的累计时间均为主机墙钟时间。单独压测只检查稳定性。

## 完整调用性能对照

从仓库根目录运行下列命令，指定空闲的 Ascend 950 设备和新的 JSON 文件路径。

```bash
unset ASCEND_RT_VISIBLE_DEVICES
python -m tests.ops.eagle_split_norm_rope_concat_v2.compare_performance \
    --device-id 2 --warmup 20 --rounds 6 --iterations 30 --output comparison.json
```

使用同一份已在卡上的 BF16 输入，QKV 为 BSND `[1,5672,168,128]`，各路输出为连续 BNSD `[1,56,5672,128]`。
单段 Half `[128]`、`[96]` 和分组 Interleave `[48,48]` 与 V1 按总宽逐位对照。
分组 Half `[48,48]` 与 [逐段参考](accuracy_common.py) 对照，按生产精度标准检查 Q/K，逐位检查 V。
逐段参考包含 QKV 拆分、完整 128 维 RMSNorm 与乘权、各段独立旋转、保留尾部、拼接和输出布局转换。

两条路径各自预热后轮换先后顺序，使用同一流上的 NPU Event 逐次测量完整调用，排除造数、主机传输和精度校验。
JSON 保存每轮每次耗时（微秒）、各轮中位数的中位数及独立测量的新增峰值分配字节数（含输出）。
下文 `msprof op` 的单内核最短耗时仅用于分析目标内核，不能与完整调用耗时直接比较。

## 性能采集

从仓根执行以下命令，设备号按实际空闲情况替换。脚本先清除 `ASCEND_RT_VISIBLE_DEVICES`，直接运行 Python 前也须取消该变量。
独立脚本未指定设备时，性能优先读取 `DEVICE_ID`，其余情况用 [公共选卡脚本](../../tools/select_npu_device.py) 自动选一张物理卡。

```bash
unset ASCEND_RT_VISIBLE_DEVICES
bash "$perf" --device-id 2
bash "$perf" --device-id 2 --suite indexed --weight-groups 1
```

每批固定一张 Ascend 950 物理卡，默认测量表中的 10 个配置。每个配置独立采集 3 轮，每轮由 `msprof op` 预热 20 次，
使用 `--launch-count=1 --kill=off`。命令行 `--warmup` 和 `--runs` 优先于 `MSPROF_WARMUP` 和 `TEST_COUNT`。

`final_summary.csv` 每个配置一行，列出 `qkv` 的输入布局与形状、权重和相位表、旋转与归一化参数、索引及 `output_bnsd`。
`output_layout` 适用于 Q、K、V，各自的形状分列记录。只有返回缓存张量时才填写 `k_cache` 的布局与形状。
唯一的耗时列 `Task Duration(us)` 是该配置在同卡上测得的最短 kernel 耗时，不含造数、拷贝和 Python 下发。
形状相同但分段、权重组数或缓存模式不同的配置分别统计。留空的可选参数表示调用时省略。

逐轮明细和选中轮次保存在文本与 JSON 记录中。若 `(最大值−最小值)/最小值` 超过 10%，可检查频率并增加预热后另开批次复测。

### 手动 profile

```bash
python3 "$profile" --suite indexed --weight-groups 3 --dry-run
python3 "$profile" --suite v2 --qkv-shape 1 5672 168 128 --heads 56 56 56 \
    --rotary-dim 48,48 --cache-shape 1 5672 1 96 --norm-out-fp32 1 --dry-run
```

[单次入口](profile_eagle_split_norm_rope_concat_v2_prod.py) 可直接交给采集工具，实测须传 `--device-id`。普通自定义输入默认 BF16、Half、全宽表、BNSD 输出，
`norm_out_fp32=0`。`--rotary-dim` 使用逗号分隔的分段宽度，单段时直接传宽度。按头拼接须传 `--heads`，交错输入省略。Indexed 按预设选择，显式传 `--weight-groups` 区分两种权重。
每个进程从 CPU 拷贝已准备好的输入，同步后只调用一次目标算子，再同步并检查输出元数据。

## 中断与恢复

默认在仓根 `logs/eagle_split_norm_rope_concat_v2/` 新建 `small_YYYYMMDD_HHMMSS`、`accuracy_YYYYMMDD_HHMMSS` 或 `perf_YYYYMMDD_HHMMSS`。
独立入口可用 `--output` 指定新目录。批次内保留 `plan.json`、各段设备分配、逐单元原子记录、日志及 `final_summary.txt`。
大规模精度与压测额外保存 `accuracy.log`、各卡日志、输入摘要、基线及 `final_summary.csv`。
性能额外保存逐轮路径、`task_duration_summary.txt`、`final_summary.csv` 和 `final_summary.json`。

```bash
python -m pytest --test-mode=NPU -q "$dir" --resume /path/to/small_batch
bash "$accuracy" --resume /path/to/accuracy_batch --device-id 1 2
bash "$perf" --resume /path/to/perf_batch
```

中断时已完成结果标记在 PARTIAL 报告中。显式续跑读取原计划，复核测试代码、算子、环境、输入和基线，跳过已提交单元，合并历史报告。
已有硬失败、文件损坏或参数冲突时拒绝混用。强制终止时以最后成功提交的结果为准。已完成的批次只重建汇总。
小规模和性能保持原设备。大规模精度和压测允许显式改变卡数与卡号，跨进程累计轮数按分段记录。

## Ascend 950 定向验证

`test_950_kernel_signatures` 核对 FP16 输入配 FP16 相位表、BF16 输入配 BF16 或 FP32 相位表这三种编译签名，并检查索引重排所需的实现是否已打包。此检查要求当前包内包含 950 的编译元数据。

- Host 按相位表元素字节数和每核在单个批次中处理的最长区间分配 UB。
  区间能放入一个窗口时使用单缓冲，否则使用两个槽交替预取。QKV 分核、计算和输出流水复用原有实现。
  56 核下 SH3D 输入 `[3096,8,3,128]` 每核处理 55 或 56 个 token。
  R=128 时 FP32 半宽表使用单缓冲，全宽表使用双缓冲。严格模式同时核对 `cacheSlots` 和 `phaseBytes`。
- 950 以 B=1、S=2049、Q/K/V=82/3/123、分组 [16,56,56] 检查独立分块、一次 K 处理中的多次 V 搬运和两个相位缓存槽。
  UB 查询容量为 248 或 256 KiB 时，预计 Tq/Tk/Tv 均为 2/43/1。全宽和半宽表的每槽容量在 248 KiB 下分别为 2 和 4 个 token，
  在 256 KiB 下分别为 10 和 20 个 token。56 核下每核处理 36 或 37 个 token，均会跨越首个窗口。
  保留 B=1、S=1025、Q/K/V=85/3/124 的全宽和半宽数值回归，此时 248 KiB 下 Q 和 V 的分块大小可以相同。
  另用 BF16 边界输入对照 `torch_npu.npu_rms_norm` 和固定值 0.8203125。

默认执行数值检查，汇总中的 `Host=UNVERIFIED` 表示未核实实际分块。
需要核实分块时，在新进程中运行以下命令。严格模式会校验 Host 日志中的队列、分块和 blockDim，
缺少日志或未命中目标分支均会失败。恢复批次时沿用原模式。

```bash
EAGLE_CHECK_HOST_ROUTE=1 ASCEND_GLOBAL_LOG_LEVEL=0 ASCEND_SLOG_PRINT_TO_STDOUT=1 \
  python -m pytest --test-mode=NPU -q "$dir/test_$op.py" -k 'test_950_grouped_cache or test_fp32_phase_cache_slots'
```
