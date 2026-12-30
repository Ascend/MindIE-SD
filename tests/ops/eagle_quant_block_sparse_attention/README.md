# EQBSA 测试

## MXFP4 BNSD

本轮精度和稳定性结果见[测试报告](eagle_quant_block_sparse_attention_test_report.md)。

从仓库根目录运行。CPU 用例无需 NPU。真机用例需要 Ascend 950、CANN、torch_npu 和对应版本的 MindIE-SD 算子包。
示例假定未设置 `ASCEND_RT_VISIBLE_DEVICES`，使用 6 号卡。仅 pytest 入口支持按可见设备的逻辑编号选择设备。

```bash
python -m pytest -q --test-mode=CPU tests/UT/ops_reference/test_eagle_quant_block_sparse_attention_small_shape.py
MINDIE_TEST_DEVICE_ID=6 python -m pytest -q --test-mode=NPU \
    tests/ops/eagle_quant_block_sparse_attention/test_eagle_quant_block_sparse_attention.py \
    -k 'mxfp4'
D=tests/ops/eagle_quant_block_sparse_attention
bash "$D/run_eagle_quant_block_sparse_attention_prod_accuracy.sh" --precision mxfp4 --device-id 6
bash "$D/run_eagle_quant_block_sparse_attention_msprof_op.sh" --precision mxfp4 --device-id 6 \
    --test-count 20 --warm-up 2
```

- CPU 独立校验零 logits 下 1、129、257 个可见 KV 的 O 和 LSE，以及全掩码输出。
  固定 QK 点积为 -412，验证 APPROX 和 EXP 的 FP4 权重分别为 4 和 6。另检查 V Scale 每 32 个 Token 一组、相邻两组配对及尾组补齐。
- NPU 小用例复用本目录的设备选择和断点续跑。覆盖 FP16/BF16 输出、GQA、历史最大值更新、全掩码行及稀疏索引表。
  `test_mxfp4_v_scale_tail` 使用稠密输入，覆盖四个 PV 缓冲区、1/64/65 个 Token 的尾块及 Sk=10753。
  `test_mxfp4_masked_kv_invariance` 只翻转被屏蔽块中 K/V 的符号位，要求 O 和 LSE 逐字节不变。
  可按 pytest 节点名回放单例，例如 `-k 'mxfp4_v_scale_tail and 513'`。
- 小用例由 `mxfp4_attention_common.py` 构造，seed 为 42。均匀分布为 U[-5,5]，正态分布对 Q/K/V 分别抽取
  μ~U[-5,5]、σ~U[0.1,2]，先转 BF16，再量化为 MXFP4。Golden 使用同一份量化输入。
- 小用例两种模式都检查 LSE 开关前后 O 逐字节一致，且 O 全部有限。O 相对目标类型的参考值误差超过
  `0.001 + 0.001 × |Golden|` 的比例不得超过 0.1%。LSE 为 FP32，atol=0.005、rtol=0.0001。
  全掩码行要求 O=0、LSE=-Inf。关闭 LSE 时不读取其内容。
- MXFP4 仅支持 Q、KV 均为 BNSD、D=128、稀疏块 [128,128]。Q/K/V 每字节存放两个 E2M1 值，末维为 64。
  真机与注册的 FakeTensor 入口均覆盖 D=64、块 [64,128]、[128,512] 和 TND 拒绝用例。
- 生产测试默认 Q=[1,32,2304,128]、K/V=[1,4,30757,128]，输出 BF16，seed=20260811。
  精度入口将 normal、uniform 两种分布与 APPROX、EXP 和 LSE 关、开组合为 8 个场景。
  用 `--distribution normal`、`--inner-precise 4`（APPROX）或 `5`（EXP）、`--softmax-lse-flag 0` 或 `1` 筛选。
  大尺寸 Golden 在同卡解码实际量化输入，按 32 个元素计算 P 的 E2M1 权重，再分别计算 O 和 LSE。
  两者的逐元素阈值均按 FP4 记录，atol=rtol=0.5，最大误差下限为 1。大尺寸硬门禁见下文。
  每组另做 1000 轮固定输入逐位压测。性能入口仅使用 normal，共 4 个场景，以 msprof op 的 Task Duration 为准。
- 两个入口每次自动新建批次目录。指定 `--output-dir` 时路径必须尚不存在，续跑用 `--resume 原批次目录`。
  改变算法、分布或 LSE 开关时请新建批次。可加 `--dry-run` 预览。

## INT8 和 MXFP8 测试

测试直接调用注册算子 `torch.ops.mindiesd.eagle_quant_block_sparse_attention`。
需要 Linux、Ascend 950、与当前源码匹配的 CANN / torch_npu / MindIE-SD 构建。
两种输入均默认使用 `inner_precise=4`，支持 `softmax_lse_flag=0/1`。
INT8 Q/K 搭配 FP8 E4M3 V 时，`inner_precise` 选择 Softmax 权重 P 的编码方式。

- `4` 保留原有近似编码，最小码为 1。
- `6` 用两次 FP16 乘法模拟先以 FP16 乘 448 再按 E4M3 就近舍入，中点远离零，保留零和次正规数。

测试另用双 Cast 作数值参考，先转为 FP32 再乘 448，随后转换为 E4M3，中点取偶。该参考不参与算子分派。

全 MXFP8 Q/K/V 将 P 乘 448 后量化，Cube 的 P scale 固定为 1，输出除以行和的 448 倍。MXFP8 输入仅支持 `inner_precise=4`，传入 `6` 会报错。

## 场景及输入

- 小 shape 覆盖两种精度的数值、真实算子参数校验及注册算子 FakeTensor 检查。
  FakeTensor 对 0/1 核对 O、LSE 的元数据，对 -1/2 核对报错。两种输入均验证省略或传错 `inner_precise`。
  INT8 另用相同输入对比两种编码下的 O 和 LSE，检查舍入中点、次正规数和长序列中不同峰值位置。
  覆盖 BNSD/TND、D=64/128、O=FP16/BF16、256/257 尾块、KV=512+1、
  多 batch/GQA、dense、全空/部分空稀疏行及零 logits。
  通用参数化用例 `test_small_cpu_golden_and_lse_identity` 对同一输入分别调用 LSE=0/1，按字节比较 O（含正负零）。
  块内稀疏专项用例分别检查前缀共享、打包后的 512 列 tile 边界、无效 KV 和缓冲区复用。
  其中块位图与索引表的对照固定使用 LSE=0，检查两种写法得到的 O 完全相同。
  TND 多 batch 使用实际长度 Q=[257,256]、KV=[513,512]，检查非对齐前序 batch 的 scale 偏移；
  长度列表是各 batch 长度，不是累计长度。
  增加 Q 尾行 1/31/32/33/63/64/65/95/96/97/127/128、空尾块、
  D=64 下四轮 KV tile 的流水回绕，以及 64 个 Q head 下空行/非空行交替的多任务覆盖。
  KV=497/511 覆盖补齐到 512 列的 Softmax 尾块，分别使用负 logits 回归种子和零 logits。
  两种布局各覆盖 3 组稀疏 Q 块高与 Q 长度组合，即 (32,128)、(96,225)、(65,137)。
  偶数量化组的 Q 源数据乘以 1/8，分别检验从组内起步、跨组和尾行的 O 与 LSE。
- 大 shape：Q=[1,32,2304,128]，K/V=[1,4,30757,128]，BNSD，O=BF16。
  默认精度及压测覆盖 17 条场景，含上述 8 条 MXFP4 场景。INT8 和 MXFP8 各有两条无前缀对照，分别使用 LSE=0 的 uniform 输入和 LSE=1 的 normal 输入。
  MXFP8 另有 full（uniform 输入）和四种 mixed 前缀（normal 输入），默认均关闭 LSE。
  默认性能采集 INT8、MXFP8 的 9 条路径、MXFP4 的 4 条路径以及 CANN FP8 BSA，输入均为 normal。
- EQBSA 默认稀疏块为 [128,128]，scale_value=1/sqrt(D)。INT8 的 Q scale 寻址回归使用上述三种块高。
  Q/K 每 64 token 做对称 absmax/127、RNE INT8 编码；V 按通道 absmax/448、
  RNE FP8 E4M3 编码，以 INT8 位模式存储。三个 scale 均为 FP32。
  全零量化分组使用 scale=1，编码值为 0。
  O 保持 Q 的 shape；LSE 的 shape 为 Q.shape[:-1]+[1]，dtype=FP32。
- MXFP8 的 Q/K 沿 D、V 沿 KV 每 32 个元素共享一个 E8M0 scale。P 编码前乘 448，
  PV 矩阵乘使用固定 P scale 1，输出归一化的分母为行和的 448 倍。LSE 由量化前的行最大值和指数和计算。
- BF16 源数据在目标物理 layout 上直接生成，随后在 CPU 完成上述输入编码。
  整个 uniform 用例采用 U[-5,5]；normal 用例为 Q/K/V 分别抽取
  μ~U[-5,5]、σ~U[0.1,2]，生成整个张量，不钳位正态样本。
  固定 seed（默认 20260811）复现参数和位模式，日志记录每个输入实际 μ/σ。
  稀疏 mask 约半数块可见，按每个 batch 的实际长度强制首末有效 KV 块和末有效 Q 块连通；
  超出该 batch 有效块数的物理 mask 行、列必须为 0，dense 等特殊用例也仅在有效区域生成。
  例如 TND KV=[513,512] 的 mask 有 5 列，但第二个 batch 的第 5 列必须为 0；
  Mask2Idx 会扫描整个物理 mask，非零填充列会产生越界的 KV 索引。
- 调用日志从实际 Tensor 读取 shape/dtype/device/stride/contiguous，并记录全部语义属性。
  无隐藏 pad/transpose/cast；reference 内部的逻辑视图不改变 DUT 输入。

## Golden 和判定

小 shape 在 CPU 上分阶段模拟算子，使用传给算子的量化输入。

| 路径 | QK 与 logits | PV 与输出归一化 |
| --- | --- | --- |
| INT8 Q/K、FP8 V | QK 按 INT32 累加，乘 Fixpipe 系数并饱和转 FP16，再乘 FP16 的 Q/K scale 乘积。 | 使用按通道编码的 V 计算 PV，最终乘 V scale 并除以 `448 × gl`。 |
| 全 MXFP8 | 用每组 E8M0 scale 解码 E4M3 Q/K/V，计算 QK，乘 Fixpipe 系数并转 FP16。 | 使用已解码的 V 计算 PV，最终除以 `448 × gl`。 |

两条路径都按 tile 计算 FP16 行最大值、指数和 DN32 分组归约，在线累计 FP32 行和 `gl`。
PV 使用按所选模式缩放并编码为 E4M3 的 P，并按行最大值的变化重缩放此前的累加结果。
块内稀疏用例在归约前屏蔽无效 KV，PV 中对应列的 P 取零。
开启 LSE 时，参考值为最终行最大值 `gm + log(gl)`。空行期望 O=0、LSE=-inf。
零 logits 用例另用 `log(有效 key 数)` 校验非空行的 LSE。

大小 shape 的参考均先按 Arch3510 QUANT_PRE 编码处理 Fixpipe 系数：
FP32 位模式只保留 bits 13..31，低 13 位无效，即 1 位符号、8 位指数、10 位尾数。
例如 D=128 时，传入约 0.0883883476，实际参与计算的系数为 0.08837890625；
D=64 的 0.125 可精确表示。Q/K scale 乘积的 FP16 转换不采用这条位截断规则。
依据见 [Ascend C 随路量化的 Arch3510 编码表](https://asc.gitcode.com/api/SIMD-API/c_api/cube_datamove/cube_store_key_features/accompanying_quantization.html)。
此修正仅使参考对齐硬件系数，不修改 DUT 输入、kernel 或精度门禁。

Fixpipe DEQF16 使用饱和 FP16 转换，而不是普通 IEEE 溢出得到 Inf 的 cast。
接口说明见 [Ascend 950 asc_copy_l0c2ub](https://www.hiascend.com/document/detail/en/CANNCommunityEdition/910/API/ascendcopapi/docs/en/api/SIMD-API/C-API/cube_datamove/asc_copy_l0c2ub.md)，
饱和模式含义见 [CANN 环境变量参考](https://www.hiascend.com/doc_center/source/zh/canncommercial/700/reference/envvar/CANN%207.0.0%20%E7%8E%AF%E5%A2%83%E5%8F%98%E9%87%8F%E5%8F%82%E8%80%83%2001.pdf)。
CPU 采用软件 exp/log 模拟数值阶段，不声称复刻设备指令每一个 bit。

大 shape 的 golden 在运行算子的同一张 NPU 上组合计算。INT8 路径先将实际 Q/K 编码值转为 FP32 做矩阵乘，
乘 Fixpipe 系数并饱和转 FP16，再应用 Q/K scale。MXFP8 路径先按 E8M0 scale 解码 Q/K/V，
再计算 QK、乘 Fixpipe 系数并饱和转 FP16。两条路径都按二维块掩码选取可见位置。
传入 `block_eff_rows` 时，再分别限制 Q、KV 的块内前缀。最后用 FP32 masked softmax 和 PV 计算 O，
用 `logsumexp` 计算 LSE。这一参考直接使用 FP32 的 P，便于衡量算子中 P 量化引入的误差。

| 输出 | 验收档位及原因 | atol=rtol | 最大误差兜底 |
| --- | --- | --- | --- |
| O | FP8 E4M3：P 再量化及 FP8 PV 路径 | 2^-3 | 1 |
| LSE | FP16：logits、exp、局部归约舍入；不经过 P/V 量化 | 2^-10 | 0.1 |
| 零 logits 解析 LSE | FP32 log(整数计数) | 2^-13 | 0.01 |

逐输出匹配率要求 0.99；最大误差上限为 max(兜底,32×ULP)。
ULP 取最大有限误差点 golden 收窄到**实际输出格式**后在该值域的间距。
cosine 在 FP64 统计，要求 ≥0.99，模长比要求 [0.9,1.1]。
小 shape 三项均为硬门禁；大 shape 匹配率/最大误差为明确标注的软约束，
cosine/模长比和原始输出契约是硬门禁。NaN 不通过，合法同号 -inf 单独校验。
每个输出分别记录阈值、实测值、最大误差坐标、ULP 和各门禁状态。

LSE=0 的返回 LSE 缓冲区未写入：检查其数量/shape/dtype/连续性，
数值及压测 baseline 只包含 O；LSE=1 同时验收和逐位压测 O、LSE。
这不是 LSE=0 数值正确性的声明。

本轮 kernel 复核同时修正了旧路径中影响上述验收的错误：TND 的 O 行间距、
TND scale 的逐 batch 向上取整偏移和 K scale head stride、D=64 的 rescale 列数，
以及空稀疏行 O 未写入的问题。这些修复在两个 LSE 分支一致生效；
开关逐位对比针对修复后的同一输入，不能将旧路径的错误或未初始化输出作为正确基线。
原有 D=128 的三个 rescale VF 算术函数保持不变；性能仍以实机对比为准。

KV 尾块在反量化后、Max/Exp 之前将无效 DN32 lane 选为 `-inf`，避免原始 `-60000`
填充值乘 scale 后高于真实负 logits，污染 gm/gl。该修复同时用于 LSE=0/1。
有 padding 的 tile 使用带编译期 `HAS_PADDING` 的通用 VF，包括补齐到 512 列的尾块；
无 padding 的通用 VF 裁剪掩码逻辑，完整 512 列仍使用原有 fused VF。
不增加 UB 分区、同步事件或 pingpong 缓冲；尾块路径的性能需重新上板测量。

LSE 仅在最后一次 rescale 中计算。BNSD 读取尾块 Softmax 暂存的连续 FP16 行最大值，
并从相邻重复的 FP32 gl 提取每行的和。TND 读取当前 AIV 的 gm[4*i]（FP16）和 gl[2*i]（FP32）。
TND 写回偏移为 `(此前 batch 的 Q token 总数 + q) * N + h`；
BNSD 写回偏移为 `(b * N + h) * S + q`，均以 FP32 元素计。
LSE UB 位于字节偏移 243200，最大占用 2048 字节，不与 O、gm/gl 或 scale 重叠。
单份缓冲区使用原 MTE3_V(EVENT_ID4) 保护复用、V_MTE3(EVENT_ID1) 保护写出，
最终退出仍等待 EVENT_ID4。关闭模式下 kernel 内 LSE 的 UB 绑定、计算、
有效地址构造和拷贝受 if constexpr 裁剪；接口仍返回前述未写入的 LSE 输出缓冲区。

## 入口

在仓根执行以下命令。两个 sh 也可以从任意目录按路径调用。
性能批次由 `run_eagle_quant_block_sparse_attention_msprof_op.sh` 调度，负责选卡、逐轮采集、续跑和汇总。
每次采集由 `msprof op` 调用 `profile_eagle_quant_block_sparse_attention_prod.py` 执行一次前向。
先 source 正确的 CANN 环境，或通过 ASCEND_ENV_SH 显式指定 set_env.sh。

```bash
# 仅真实 NPU 小用例；仓库 pytest 默认 CPU 模式会排除 tests/ops
python -m pytest --test-mode=NPU tests/ops/eagle_quant_block_sparse_attention/test_eagle_quant_block_sparse_attention.py -s

# 预览不访问 NPU，不产生正式结果；--help 列出完整默认 tuple 和可复制筛选参数
bash tests/ops/eagle_quant_block_sparse_attention/run_eagle_quant_block_sparse_attention_prod_accuracy.sh --dry-run --device-id 1 3
bash tests/ops/eagle_quant_block_sparse_attention/run_eagle_quant_block_sparse_attention_msprof_op.sh --help

# 全部大精度通过后，每场景固定输入重复 1000 次；baseline 不计入
bash tests/ops/eagle_quant_block_sparse_attention/run_eagle_quant_block_sparse_attention_prod_accuracy.sh --device-id 1 3 --mode all

# 可以只选一个阶段或直接按实际参数筛选
bash tests/ops/eagle_quant_block_sparse_attention/run_eagle_quant_block_sparse_attention_prod_accuracy.sh --device-id 3 --mode accuracy --softmax-lse-flag 1 --distribution normal
bash tests/ops/eagle_quant_block_sparse_attention/run_eagle_quant_block_sparse_attention_prod_accuracy.sh --precision mxfp8 --softmax-lse-flag 1 --mode accuracy
bash tests/ops/eagle_quant_block_sparse_attention/run_eagle_quant_block_sparse_attention_prod_accuracy.sh --device-id 3 --mode stress --stress-runs 1000

# 比较 CANN 与 INT8 EQBSA，同时测量 INT8 EQBSA 的 LSE 开销
bash tests/ops/eagle_quant_block_sparse_attention/run_eagle_quant_block_sparse_attention_msprof_op.sh --device-id 3 --impls cann_fp8_bsa,eqbsa
# 只采 INT8 EQBSA 开关对照
bash tests/ops/eagle_quant_block_sparse_attention/run_eagle_quant_block_sparse_attention_msprof_op.sh --device-id 3 --impls eqbsa

# MXFP8 默认 7 个场景，含 none 的 LSE 关、开两条路径
bash tests/ops/eagle_quant_block_sparse_attention/run_eagle_quant_block_sparse_attention_msprof_op.sh --precision mxfp8

# 复现 MXFP8 六种前缀配置的性能对比，统一关闭 LSE，每场景独立采集 3 次
bash tests/ops/eagle_quant_block_sparse_attention/run_eagle_quant_block_sparse_attention_msprof_op.sh \
  --precision mxfp8 --softmax-lse-flag 0 --test-count 3

# 对四种 mixed 分布额外开启 LSE，检查 O 和 LSE 的精度
bash tests/ops/eagle_quant_block_sparse_attention/run_eagle_quant_block_sparse_attention_prod_accuracy.sh \
  --precision mxfp8 --prefix mixed --softmax-lse-flag 1 --mode accuracy
```

小用例通过公共 device_support 选择可见逻辑卡，默认选 0，可由 MINDIE_TEST_DEVICE_ID 指定。
支持 ASCEND_RT_VISIBLE_DEVICES 映射，批次记录主机、对应板卡和芯片身份。
已支持设备上缺依赖/执行失败不得变为 skip。
大精度支持多个互异物理卡号，每卡一个进程，按完整场景分配；父进程不初始化 NPU。
同一场景本次的精度、golden、压测使用同一卡。
大 shape 的两个入口新建批次时，优先使用显式 `--device-id`，其次使用环境变量 `DEVICE_ID`。
两者均未指定时，调用 `tests/tools/select_npu_device.py` 自动选一张卡。
Python worker 先 set_device，再导入 MindIE-SD。sh 清除 ASCEND_RT_VISIBLE_DEVICES；
独立大精度和性能 Python 入口发现该变量非空会报错。性能只接受一张卡。

NPU 小形状用例覆盖 INT8 和 MXFP8 的常量 V 场景。Q、K 全零，V 全一，稠密掩码下分别取 256、257 个有效 key，直接校验算子输出 O 全一、LSE 等于有效 key 数的自然对数。
仓库 `tests/scripts/run_suites.py --npu_only` 只收集唯一 test 文件，
不会自动启动独立大精度、1000 轮压测或 msprof。
目录中的 `test_eff_rows_cursor.cpp` 和 `test_packed_v_scale.cpp` 是独立的 C++ 主机测试，
分别检查有效前缀分段和打包后 V scale 的搬运位置。`eagle_quant_block_sparse_attention_fp4_golden.py`
是 qmode2 的独立 FP4 对照脚本，使用 `mxfp4_fa_npu_input_align.py` 准备输入和参考结果。
这几个文件均在本页三个 INT8/MXFP8 正式入口之外。

## 性能口径

默认生产 shape 采集 14 条路径，使用相同 seed、BF16 原始 Q/K/V 和起始稀疏 mask。
EQBSA 的开、关两路使用相同的编码输入，目标 kernel 为 `EagleQuantBlockSparseAttention`。
CANN 基线适用于 B=1、BNSD、BF16 输出，复用原有的旋转、FP8 量化及 `BlockSparseAttention` 路径。
它将相邻两列 [128,128] 稀疏块取并集，生成 [128,256] 的 mask。默认 shape 的 241 列变为
121 列，因此 CANN 与 EQBSA 实际可见的 KV token 数可能不同。
每轮在输入准备后同步，以目标 kernel 名及 `--launch-count=1 --kill=off` 采集一次前向。

所有场景都报告 kernel Task Duration。对于 `none`（省略前缀输入），相应场景的计划样本齐全后，脚本另计算两项指标。

- 跨实现加速比为 CANN 最小耗时 / INT8 EQBSA 关闭 LSE 的最小耗时。
- INT8 EQBSA 的 LSE 开销为开启减去关闭的最小耗时差，以及该差值占关闭耗时的百分比。

单测六种 MXFP8 前缀时，从汇总表读取各场景的最小耗时。计算某场景相对 `none` 的耗时降幅，
使用同批次、同一 LSE 设置下的 `(T_none - T_scene) / T_none × 100%`。

Ascend 950 上每个场景默认 **3 轮独立采集**（`--test-count 3`）。预热按 Q、KV 长度乘积的平方根分档，
小于 20000 为 20 次，[20000,30000) 为 10 次，[30000,50000) 为 2 次，达到 50000 为 1 次。
当前 2304 × 30757 对应 **20 次**。`--warm-up` 可覆盖，包括 0；`--test-count` 可指定任意正整数轮数。
全部采集完成后集中连续打印逐轮 Task Duration 表，再打印各场景最小值。
同时保存最大值与 (max-min)/min×100%；严格 >10% 时提示考虑增加预热，
固定卡及输入配置，在新目录按所选 `--test-count` 完整复测。最小值仅是当前条件下观测的最佳值，
不代表消除了波动；没有实测数据时不作性能结论。

## 产物、中断及续跑

默认在仓根 `logs/eagle_quant_block_sparse_attention/accuracy_时间戳/` 或
`perf_时间戳/` 新建独立批次，重名加唯一后缀；显式 `--output-dir` 拒绝覆盖旧目录。
计划记录源码/算子产物摘要、软件版本、场景/seed/门禁/目标轮数；
执行分段记录物理卡、主机、设备稳定标识和场景分配。
输入参数及位模式摘要、baseline、失败 Tensor、日志均保存在同一批次内。

每个小用例/大精度场景/压测轮次/性能轮次完成校验后立即 fsync 并原子提交；
排他锁及采集进程组记录阻止另一个执行者接管活任务。
Ctrl+C、SIGTERM、可处理错误会停止子任务，非零退出并打印/保存部分汇总，
零结果也保留表头。SIGKILL 无法当场汇总，下次从已提交记录恢复。
提交前被终止的单元可重做；已提交单元（包括 FAIL）不重测、不覆盖。

```bash
python -m pytest --test-mode=NPU tests/ops/eagle_quant_block_sparse_attention/test_eagle_quant_block_sparse_attention.py --resume /absolute/old/accuracy_batch -s
bash tests/ops/eagle_quant_block_sparse_attention/run_eagle_quant_block_sparse_attention_prod_accuracy.sh --resume /absolute/old/accuracy_batch
# 大精度/压测允许显式换卡，原输入/baseline/历史设备记录保留
bash tests/ops/eagle_quant_block_sparse_attention/run_eagle_quant_block_sparse_attention_prod_accuracy.sh --resume /absolute/old/accuracy_batch --device-id 1 5
bash tests/ops/eagle_quant_block_sparse_attention/run_eagle_quant_block_sparse_attention_msprof_op.sh --resume /absolute/old/perf_batch
```

未指定参数从旧计划恢复；冲突参数、损坏记录/产物、源码/软件/算子变更均拒绝合并。
性能恢复原物理卡和设备身份，小用例核对逻辑卡和对应主机、板卡、芯片身份。大精度未指定卡时沿用上一分段卡列表。
已完成批次只重建汇总，不重复 DUT。小用例续跑请单独指定本算子的 test 文件；
全仓 pytest 的公共 NPU 可用性检查仍会执行。

大精度日志为 accuracy.log；压测在首轮、每 10 轮、末轮，以及轮末距上次报告
≥30 秒时刷新已提交进度。每个长阶段提前提示，计时拆成 DUT+同步、校验、提交主机时间，
不把它们当作 kernel 性能。没有单轮内部的定时心跳。
baseline 全部有效输出独立保存，恢复时核对 baseline 和重建输入摘要；
每轮均检查输出位模式及输入未改变。跨进程续跑是累计稳定性，不称单进程连续压测。

性能各轮/重试目录为 attempts/<场景_轮次_唯一后缀>/，保留 msprof.log、
OpBasicInfo*.csv、dump 数据及摘要；仅唯一有效 Task Duration 和目标产物校验通过才提交。
所有入口保存 final_summary.txt；性能另存 task_duration_summary.txt。
日志/目录存在或子进程返回 0 本身不算采集成功。

## 验收记录

提交 `3b5da02` 在 Ascend 950 上重新编译后，按三个正式入口完成了以下验证。[PR #1077 测试报告](https://gitcode.com/Ascend/MindIE-SD/pull/1077)

| 入口 | 实测结果 |
| --- | --- |
| 小 shape 精度与接口 | 169 项通过。 |
| 大 shape 精度与压测 | 默认 9 个场景精度全部通过，每个场景完成 1000 轮固定输入逐位检查。四种 MXFP8 mixed 分布额外开启 LSE，4 个精度场景全部通过。 |
| 大 shape 性能 | 默认 10 个场景各预热 2 次、独立采集 1 次，全部取得有效计时。六场景 MXFP8 性能对比在 PR 中单独列出，每场景取 3 次采样的最小值。 |

### 历史 INT8 本地验证

早期 INT8 版本在 Windows 上完成语法、静态规则、CPU 造数/参考预检及调度状态验证。
以下历史验证数据对应 INT8 方案的 68 条小用例。58 条数值场景通过 CPU 造数和参考输出契约检查，
其中原有 52 条的输入位模式与参考输出均与本次检视前一致。注册 FakeTensor 在 CPU 调度验证中覆盖 8 个组合。
尾块修复的 CPU 分阶段复现精确重现服务器失败坐标的 O 和 LSE；屏蔽无效 logits 后
该 Q 分块与原 golden 逐位一致，并枚举检查了 KV tile 长度 1～512 的 DN32 掩码边界。
另将实际 epilogue 源码放入宿主 API 逻辑模型，检查 24576 次调用，覆盖 1～128 行、
D=64/128、BNSD/TND、空行及多轮 rescale，验证写回边界、gm/gl 只读和开关 O 一致。
额外注入 gm/gl 步长、TND 连续写回、旧 D=64 VF、空行不写 O 五类错误，模型均检出。
该模型不模拟设备 FP16/BF16 舍入或异步执行时序，不是 CANN 编译或 NPU 精度验收。
本地调度替身覆盖 pytest 中断/续跑/完成后不重跑，性能 30→40 轮接续、零结果中断、
强制终止后保留 10 条提交记录，以及压测原 baseline 恢复、换卡分段、损坏产物和 FAIL 拒绝覆盖。
这些中断与续跑结果来自本地调度替身。上表单独记录了真实算子的精度、压测和性能入口验收。

## MXFP8 块内稀疏

可选的 INT32 `block_eff_rows[B,Nq,L,2]` 与块位图或索引表配合使用，L 至少覆盖 Q/KV 两个轴的块数。
块 (x,y) 保留左上前缀，Q 长度取 [b,h,x,0]，KV 长度取 [b,h,y,1]，裁剪到实际序列和块边界。
无有效 KV 的 Q 行输出 O=0，开启 LSE 时输出负无穷。P 仍按上游 mode 4 的 448 倍量化约定计算。

两个大 shape 入口均支持 `--precision mxfp8`。省略前缀筛选会覆盖下表六种配置。
传入 `--prefix mixed` 会选择其中四种 mixed 分布，可用 `--eff-rows` 单选。

| `--prefix` | `--eff-rows` | Q 块有效行数 | KV 块有效列数 |
| --- | --- | --- | --- |
| `none` | 省略 | 省略整个前缀输入，使用块内全部实际 Q 行 | 使用块内全部实际 KV 列 |
| `full` | 省略 | 显式传 128 | 显式传 128 |
| `mixed` | `uniform1-128` | 在 [1, 128] 均匀抽取整数 | 在同一闭区间独立抽取 |
| `mixed` | `uniform64-128` | 在 [64, 128] 均匀抽取整数 | 在同一闭区间独立抽取 |
| `mixed` | `q128_kv96` | 128 | 96 |
| `mixed` | `q128_kv64-128` | 128 | 按原始 KV 块编号交替，偶数块取 64，奇数块取 128，从 0 编号 |

随机前缀使用固定 seed 复现。显式传 `--prefix mixed --eff-rows preset` 可额外测试含零和边界值的前缀组合。
性能场景中的 `normal` 表示 Q/K/V 的造数分布，前缀长度由上表独立指定。
