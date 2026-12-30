# Spatial-Partitioned DistGN

Ascend 910B3 (Atlas A2) and Ascend 950DT share the Ascend Triton implementation. Historical 910B3 dual-card tests covered BF16 NCHW, 32 groups, C128/C256, local 1024x2048 shards, and affine and SiLU. Dual-card HCCL was retested on 950DT, and the local shard shapes corresponding to the 2048-image four-card setup were verified. Statistical allreduce fusion is enabled on dual-card 950 setups that meet the shape conditions, with existing GLM-Image-2 VAE replay records for 1024, 1536, and 2048.

The CPU side validates the complete input against the native PyTorch GroupNorm and uses the Diffusers FLUX.2 VAE decoder output with GroupNorm unreplaced as the end-to-end golden. The decoder comparison uses the same weights and latent, so the test needs no model weight download. The NPU cases cover local GroupNorm and non-equal-height shards over dual-card HCCL.

Run from the repository root. The FLUX.2 comparison requires a Diffusers version that provides `AutoencoderKLFlux2`. Replace the device IDs in the commands with the reserved devices.

```bash
python -m pytest tests/UT/layers/test_dist_group_norm.py
ASCEND_RT_VISIBLE_DEVICES=0 python -m pytest --test-mode=NPU \
  tests/ops/dist_group_norm/test_dist_group_norm_accuracy.py -k 'not hccl_unequal_shards'
ASCEND_RT_VISIBLE_DEVICES=0,1 torchrun --standalone --nproc-per-node=2 -m pytest --test-mode=NPU \
  tests/ops/dist_group_norm/test_dist_group_norm_accuracy.py -k hccl_unequal_shards
```
