# -*- coding: utf-8 -*-
"""#250 Linear+Activation 融合——正确性与性能验证(首验 910B3 / 复验 910B4-1, 单卡 64G)
覆盖:
  A. 数值: F.gelu(none/tanh) vs npu_fast_gelu,在代表性分布输入上(bf16 randn;量化链端到端构造受阻说明见报告 §6.2)
  B. 性能: quant_mm+F.gelu 两算子 vs quant_mm+npu_fast_gelu(1000 次中位)
  C. mindiesd quantize API 冒烟(import 与 QuantConfig 构造)
"""
import torch, torch_npu, statistics, time
import torch_npu
torch.npu.set_device(0)

M, K, N = 4096, 3584, 3584
dtype = torch.bfloat16
iters = 1000

def quant_matmul_dyn(x, w, w_scale):
    """复现 mindiesd W8A8QuantLinear.quant_matmul 动态分支(layer.py:274)"""
    x_int8, pertoken_scale = torch_npu.npu_dynamic_quant(x)
    return torch_npu.npu_quant_matmul(
        x_int8, w, w_scale, pertoken_scale=pertoken_scale, output_dtype=dtype)

def bench(fn, x_args, iters=iters):
    for _ in range(20):
        fn(*x_args)
    torch.npu.synchronize()
    ts = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn(*x_args)
        torch.npu.synchronize()
        ts.append((time.perf_counter() - t0) * 1e6)
    return statistics.median(ts)

def main():
    torch.manual_seed(0)
    x = (torch.randn(M, K, dtype=torch.float32) * 0.5).to(dtype).npu()
    w = torch.randint(-64, 64, (N, K), dtype=torch.int8).npu()  # 非零 int8 权重(randn*0.05→int8 取整全 0 的构造缺陷已修)
    w_scale = torch.rand(N, dtype=torch.float32).npu() * 0.05 + 0.02

    y = (torch.randn(M, N, dtype=torch.float32) * 1.5).to(dtype).npu()  # [A] 激活数值对比只需代表性分布(bf16, σ=1.5);量化链端到端构造受阻说明见报告 §6.2
    qm = quant_matmul_dyn(x, w, w_scale)  # [chain] 真实 npu_quant_matmul 输出统计(动态量化分支, layer.py:274 同构)
    print(f"[chain] npu_quant_matmul out: dtype={qm.dtype} shape={tuple(qm.shape)} mean={qm.float().mean().item():.4f} absmax={qm.float().abs().max().item():.4f}")

    ref_none = torch.nn.functional.gelu(y.float(), approximate="none")
    ref_tanh = torch.nn.functional.gelu(y.float(), approximate="tanh")
    fast = torch_npu.npu_fast_gelu(y).float()
    for name, ref in [("none", ref_none), ("tanh", ref_tanh)]:
        diff = (fast - ref).abs()
        denom = ref.abs().clamp_min(1e-3)
        print(f"[A] npu_fast_gelu vs gelu({name}): max_abs={diff.max().item():.3e} "
              f"mean_abs={diff.mean().item():.3e} max_rel={(diff/denom).max().item():.3e}")

    t_two_op = bench(lambda a, b, c: torch.nn.functional.gelu(quant_matmul_dyn(a, b, c)), (x, w, w_scale))
    t_fast = bench(lambda a, b, c: torch_npu.npu_fast_gelu(quant_matmul_dyn(a, b, c)), (x, w, w_scale))
    print(f"[B] median us over {iters}: quant_mm+F.gelu={t_two_op:.1f}  quant_mm+npu_fast_gelu={t_fast:.1f}  "
          f"delta={t_two_op - t_fast:.1f} ({(t_two_op-t_fast)/t_two_op*100:.1f}%)")

    try:
        from mindiesd import QuantConfig
        qc = QuantConfig()
        print(f"[C] mindiesd QuantConfig OK: {qc}")
    except Exception as e:
        print(f"[C] mindiesd QuantConfig: {type(e).__name__}: {e}")

if __name__ == "__main__":
    main()
