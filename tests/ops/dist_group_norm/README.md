# 空间分片 DistGN

Ascend 910B3（Atlas A2）和 Ascend 950DT 共用 Ascend Triton 实现。历史 910B3 双卡测试覆盖 BF16 NCHW、32 组、C128/C256、本地 1024×2048 分片以及仿射和 SiLU。950DT 上复测了双卡 HCCL，并验证了 2048 图像四卡对应的本地分片形状。统计归并融合在符合形状条件的双卡 950 上启用，已有 1024、1536、2048 的 GLM-Image-2 VAE 回放记录。

CPU 端以原生 PyTorch GroupNorm 校验完整输入，并以未替换 GroupNorm 的 Diffusers FLUX.2 VAE 解码器输出作为端到端 golden。解码器对拍使用相同权重和 latent，测试无需下载模型权重。NPU 用例覆盖本地 GroupNorm 和双卡 HCCL 的非等高分片。

在仓库根目录运行。FLUX.2 对拍需要提供 `AutoencoderKLFlux2` 的 Diffusers 版本。将命令中的设备编号替换为已预留的设备。

```bash
python -m pytest tests/UT/layers/test_dist_group_norm.py
ASCEND_RT_VISIBLE_DEVICES=0 python -m pytest --test-mode=NPU \
  tests/ops/dist_group_norm/test_dist_group_norm_accuracy.py -k 'not hccl_unequal_shards'
ASCEND_RT_VISIBLE_DEVICES=0,1 torchrun --standalone --nproc-per-node=2 -m pytest --test-mode=NPU \
  tests/ops/dist_group_norm/test_dist_group_norm_accuracy.py -k hccl_unequal_shards
```
