# 以存代算

扩散模型在推理过程中会循环迭代多个时间步，每个时间步内所有 block 都参与计算，相邻步之间 latent 的相似性导致大量冗余计算。MindIE SD 提供以下缓存加速手段来减少重复计算：

- **DiTCache**：在 block 粒度上缓存和复用中间结果，适用于 block 数较多的模型。
- **AttentionCache**：在 Attention 层粒度上缓存和复用注意力计算结果，适用于 Attention 计算占比较高的模型。
- **时间步优化**：减少或跳过扩散过程中的部分时间步，适用于需要对推理步数进行精细控制的场景。

各缓存策略可以独立使用，也可以根据模型特点选择最合适的方案。

- **DiTCache 优先**：block 粒度缓存，通用性最强，推荐首先尝试。
- **AttentionCache 备选**：Attention 计算占比较高的模型可选用，比 DiTCache 粒度更细。
- **时间步优化辅助**：与其他缓存策略互补，可在开启 DiTCache 或 AttentionCache 基础上进一步减少步数。

## 接口说明

### CacheConfig

缓存配置类，定义缓存方法、block 数、步数等参数。

```python
from mindiesd import CacheConfig
```

| 参数 | 类型 | 必选 | 默认值 | 说明 |
|------|------|------|--------|------|
|method| `str` | 是 | - | 缓存方法，`"attention_cache"` 或 `"dit_block_cache"` |
|blocks_count| `int` | 是 | - | 每个推理步中，同一个 `CacheAgent.apply` 处理的 block 调用次数。启用缓存时，每完成这么多次调用，缓存的内部步号加一。配置使缓存旁路时（例如 `step_interval=1`），`apply` 直接执行原函数，内部步号保持不变。 |
|steps_count| `int` | 是 | - | 总迭代步数 |
|step_start| `int` | 否 | `0` | 开始缓存步数 |
|step_interval| `int` | 否 | `1` | 缓存间隔步数 |
|step_end| `int` | 否 | `10000` | 结束缓存步数 |
|block_start| `int` | 否 | `0` | 开始缓存 block 索引 |
|block_end| `int` | 否 | `10000` | 结束缓存 block 索引 |

### CacheAgent

缓存代理类，根据配置管理缓存的应用。

```python
from mindiesd import CacheAgent
```

**构造参数**：

| 参数 | 类型 | 必选 | 默认值 | 说明 |
|------|------|------|--------|------|
|config| `CacheConfig` | 是 | - | 缓存配置对象 |

**apply 方法**：

```python
apply(function: callable, *args, **kwargs) -> Any
```

| 参数 | 类型 | 必选 | 说明 |
|------|------|------|------|
|function| `callable` | 是 | 要执行的函数（block 或 attn 模块） |
|*args| - | 否 | 函数位置参数 |
|**kwargs| - | 否 | 函数关键字参数 |

> **说明**：缓存命中时不会调用 `function` 的真实前向，而是复用缓存结果。对使用
> 标准 PyTorch 调用链的可缓存模块，命中时仍会触发 `function` 上的 forward
> pre-hook / forward hook（模块级 hook 支持 `with_kwargs`；全局 forward hook 也可
> 触发，但全局 pre-hook 不支持 `with_kwargs`），且每个 hook 在每次
> 逻辑前向中恰好触发一次。
> hook 收到的输出为缓存模拟输出（即未经 forward hook 处理的原始输出），且交付的
> 是该输出的副本，原地修改型 hook（如 `out.mul_(2)`）不会改写缓存。命中时
> pre-hook 对输入的修改不影响缓存输出（输出为缓存模拟结果）。当 `function` 为
> 非 `nn.Module` 或未注册任何 hook 时，调用方收到缓存结果的独立副本，因此调用方
> 原地修改返回值不会改写后续缓存命中结果。
>
> 注册了 backward hook 或 `always_call` forward hook 的模块，以及处于 TorchScript
> tracing 状态时，将始终使用 PyTorch 原生调用链且不缓存。对在类或实例上重写了
> `__call__` / `_call_impl`，或设置了 `_compiled_call_impl` 的模块，保留其自定义
> 调用语义的方式是每次执行原生调用且不缓存。副本隔离会保留 Tensor 别名和共享
> storage、容器子类、循环引用以及 `torch.return_types.*` 类型；无法安全复制时，
> CacheAgent 会抛出 `ModelExecError`。缓存复用面向推理；隔离后的 Tensor 不保留
> 原 autograd 图。命中时全局 hook 仅对被包装的 `function` 触发（其子模块未执行）。
> `CacheAgent` 是有状态对象，不支持并发或重入调用；每个执行流应使用独立实例。

---

## DiTCache

- **背景**

  DiT模型在推理过程中会循环迭代T个步骤，每个步骤t都会完整地计算所有的block，而每个block都包含大量的计算操作（如下图所示）。但相邻步骤之间的latent很相似，导致推理过程中反复计算几乎相同的中间结果，造成计算冗余，推理速度慢。

  ![DiT推理多时间步下重复计算全部block的示意图，相邻步latent相似导致冗余计算](../../figures/dit_cache_image_1.png)

<br>

- **原理**

  基于相邻迭代采样步骤间、或相邻block间的激活相似性，复用模型局部特征，跳过指定的DiTBlock，减少冗余计算，实现模型推理加速。

<br>

- **优化方法**

  通过搜索脚本，根据加速比计算需要跳过的最少block数，然后从起止block开始遍历，在所有可能的组合中，找到MSE损失最小的配置作为最优解。其核心优化点在于：当缓存命中时，直接复用stepN中特定block区间的计算结果到stepM，从而将整个DiTBlock序列的正向传播计算变成一次简单的张量读取操作。

    ![DiTCache按block_start与block_end区间跳过计算的示意图，缓存命中时复用stepN的区间结果](../../figures/dit_cache_image_2.png)
  1. 根据加速比计算最小需要cache的block数。
  2. 在每个step中，由于block0需要计算，所以从block1开始遍历，通过计算找到最小的三组block start和block end。
  3. 遍历上一步骤中得到的所有可能的组合，计算模型cache前和cache后的MSE，找到MSE损失最小的配置作为最优解。
  4. 将上述步骤得到的参数配置在模型中，并在执行推理时开启cache完成加速。

<br>

- **优化流程**
  1. 调用CacheConfig和CacheAgent接口。

      ```python
      from mindiesd import CacheConfig, CacheAgent
      ```

  2. 在模型初始化的方法中初始化CacheConfig。

      ```python
      config = CacheConfig(
              method="dit_block_cache",
              blocks_count=len(transformer.transformer_blocks), # 每步通过 self.cache.apply 的 block 数
              steps_count=args.infer_steps,                # 模型推理的总迭代步数
              step_start=args.cache_start_steps,           # 开始进行cache的步数索引
              step_interval=args.cache_interval,           # 强制重新计算的间隔步数
              step_end=args.infer_steps-1,                 # 停止cache的步数索引
              block_start=args.single_block_start,         # 每一步中，开始进行cache的block索引
              block_end=args.single_block_end              # 每一步中，停止cache的block索引
          )
      ```

  3. 在Transformer的init方法中初始化cache变量。

      ```python
      self.cache = None
      ```

  4. 将一个 `CacheAgent` 赋给 transformer 的 `cache` 属性，供其前向循环中的各个 block 共用。

      ```python
      pipeline.transformer.cache = CacheAgent(config)
      ```

  5. 在Transformer的forward方法中使用apply方法使能cache进行推理，其中apply方法第一个入参为block，`hidden_states` 必须以关键字传入，存在 `encoder_hidden_states` 时也以关键字传入；DiT block 缓存将这两个张量按位置传给原 block

      ```python
      for index_block, block in enumerate(self.transformer_blocks):
        # 使能ditcache
        hidden_states, encoder_hidden_states = self.cache.apply(
            block,
            hidden_states=hidden_states,
            encoder_hidden_states=encoder_hidden_states,
            encoder_hidden_states_mask=encoder_hidden_states_mask,
            temb=temb,
            image_rotary_emb=image_rotary_emb,
            joint_attention_kwargs=attention_kwargs,
            txt_pad_len=txt_pad_len
        )
      ```

<br>

- **示例**

  具体示例详情请参见examples下的[cache目录](../../../examples/cache/cache.py)。

## AttentionCache

- **背景**

  模型在推理过程中会循环迭代T个步骤，每个步骤中包含多个block，而每个block都包含大量的计算操作，比如STA（如下图所示）。但相邻步骤之间的block中的Attention层比较相似，导致推理过程中反复计算几乎相同的中间结果，造成计算冗余，推理速度慢。

  ![DiT单个block内attention（STA）计算在相邻时间步重复进行的示意图](../../figures/attention_cache_image_1.png)

<br>

- **原理**

  基于相邻时间步的特性相似性，与DiTCache不同，AttentionCache通过复用block里的Attention计算结果，从而跳过部分Attention层，减少冗余计算，实现模型推理加速。

<br>

- **优化方法**

  通过搜索脚本，根据加速比计算需要跳过的最小Attention次数，然后遍历起止step，在所有可能的组合中，找到MSE损失最小的配置作为最优解。其核心优化点在于：利用以空间换时间的原理，直接复用stepN的block的Attention层的计算缓存结果到stepM，显著减少Attention层的计算量。

    ![AttentionCache跳过部分Attention层的示意图，按min_interval与step_end复用stepN的缓存结果](../../figures/attention_cache_image_2.png)
  1. 根据加速比ratio，计算最小需要跳过的Attention次数。
  2. 根据开始step和min_skip_attention计算出min_interval与step_end，并遍历所有可能的结果，计算模型cache前和cache后的MSE，找到MSE损失最小的配置作为最优解。
  3. 将上述步骤中得到的参数配置在模型中，并在执行推理时开启cache完成加速。

<br>

- **优化流程**

  1. 调用CacheConfig和CacheAgent接口。

      ```python
      from mindiesd import CacheConfig, CacheAgent
      ```

  2. 初始化CacheConfig，对于attention_cache、block_start和block_end，可采用默认值。

      ```python
      config = CacheConfig(
                  method="attention_cache",
                  blocks_count=len(transformer.transformer_blocks), # 每步调用共享 CacheAgent 的 attention block 数
                  steps_count=args.infer_steps,                # 模型推理的总迭代步数
                  step_start=args.start_step,                  # 开始进行cache的步数索引
                  step_interval=args.attentioncache_interval,  # 强制重新计算的间隔步数
                  step_end=args.end_step                       # 停止cache的步数索引
              )
      ```

  3. 在Transformer的block模块的init方法中初始化cache变量

      ```python
      self.cache = None
      ```

  4. 初始化CacheAgent并赋值给block

      ```python
      cache_agent = CacheAgent(config)
      # 对block里的attention部分进行cache
      for block in transformer.transformer_blocks:
          block.cache = cache_agent
      ```

  5. 在Transformer的block模块的forward方法中使用apply方法使能cache进行推理，其中方法第一个入参为原始执行推理的方法，其余参数与原始代码保持一致

      ```python
      # 使能attention cache
      attn_output = self.cache.apply(
          self.attn,
          hidden_states=img_modulated,
          encoder_hidden_states=txt_modulated,
          encoder_hidden_states_mask=encoder_hidden_states_mask,
          image_rotary_emb=image_rotary_emb,
          **joint_attention_kwargs,
      )
      ```

- **FAQ**

  Q：Qwen-Image-Edit-2509在开启AttentionCache后推理报错：RuntimeError: NPU out of memory.

  A：开启AttentionCache会增加对显存的消耗，单卡显存容易不足，推荐使用八卡推理。

## 时间步优化

- **原理**

  通过减少、调整或跳过扩散模型去噪过程中的某些步骤，在尽量不损失精度的前提下，减少DiTModule数量，避免冗余计算，实现模型推理加速。

<br>

- **优化方法**

  <ul>
      <li>修改timestep的数值：例如从50减少到20，从而提升推理速度。</li>
      <li>Adastep采样：是一种自适应的、动态的时间步跳过算法。它的核心思想：在推理过程中实时评估latent当前状态，动态决定跳过step间差异较小的若干步，以达到快速收敛的目的。当前该方法仅在CogVideoX中使用，其他模型没有使用，被DiTCache、AttentionCache替代。</li>
  </ul>
