# HiDream MoE 组件测试

本测试覆盖 HiDream 场景需要的专家路由、专家前向、TP/EP 两类并行和异常参数。测试直接调用 MindIE-SD MoE API，使用真实 torch_npu 和 HCCL。输入与权重由固定随机种子生成。

本测试没有加载 HiDream checkpoint。16/17 token、128 hidden dimension 是小规模组件边界。结果不代表完整模型的图像质量或性能。

## 复现

从仓库根目录执行。先加载正式 CANN 环境，并选择两张空闲逻辑卡。

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export ASCEND_RT_VISIBLE_DEVICES=2,3
export PYTHONPATH=$PWD
python -m torch.distributed.run --nproc_per_node=2 --master_port=29583 \
  research/multicard/issue-265-hidream-moe/hidream_moe_multicard.py --mode ep --tokens 16
python -m torch.distributed.run --nproc_per_node=2 --master_port=29583 \
  research/multicard/issue-265-hidream-moe/hidream_moe_multicard.py --mode tp --tokens 17
```

## 验证范围

- TP 按专家中间维切分权重。
- EP 按专家维切分权重。
- 真实路由和 GMM 前向与 float32 参考比较，阈值为 atol=0.01、rtol=0.02。
- 两卡或 EP 模式下同配置重复调用必须逐位一致；超过两卡的 TP-static 允许受控规约顺序差异，需满足 atol=0.01、rtol=0.02。
- 非法 top_k=0、top_k=5 与非法 dispatcher 必须触发 ParametersInvalid。

## 本轮结果

两卡 910B4，CANN 9.1.0，torch 2.10 环境。EP16、EP17、TP16、TP17 全部退出码 0。tokens=16 最大绝对误差 0.00016684；tokens=17 为 0.00008603。重复逐位一致，异常路径通过。

适用 pre-commit hooks 全部通过，包括真实 Gitleaks8.18.4。Markdown 专项通过。C++ hooks 因本轮没有 C++ 文件不适用。
