# 架构设计

本文档介绍MindIE SD的架构设计，涵盖昇腾亲和的多模态加速套件的主要特性，以及cache、parallelism、quantization、layer、kernel等模块的架构介绍与目录结构，适用于需要基于MindIE SD实现diffusers模型昇腾加速的用户。

## 架构目标

MindIE SD旨在构建昇腾亲和的多模态加速系列套件，配合业内模型套件（如：diffusers），实现多模态推理在昇腾上的高效运行。主要专注于提供多模态生成的关键算子和融合算子，配合昇腾亲和的量化/稀疏算法，以存代算、多卡并行等策略，实现对diffusers模型的快速迁移和昇腾加速，未来会进一步扩展到多模态理解、全模态等场景的加速。

设计上，各模块间独立解耦，可单独使用也可以叠加使用。业内本身存在类似Cache-DiT、xDiT等加速手段，其效果与cache模块和parallelism模块相似，存在方案选择的问题，但是MindIE SD中其他组件依旧可以单独与之叠加使用。

**主要特性：**

- 昇腾亲和加速算子：提供昇腾亲和多模态的FA、MM、MoE、quant类算子，以及融合算子，支持通过layer模块对外使用。详情请参见[核心加速API](./features/core_layers.md)。
- 量化稀疏能力：针对昇腾的数据类型和算力分布，提供亲和的算法组合，并通过quantization模块导入使用。详情请参见[稀疏](./features/sparse.md)和[量化](./features/quantization.md)。
- 以存代算：提供DiT module、DiT block、attn等多种粒度的cache算法，以支持不同的视图场景加速。详情请参见[以存代算](./features/cache.md)、[CPU卸载](./features/cpu_offload.md)和[显存共享](./features/share_memory.md)。
- 多卡并行：提供CFG、USP等并行能力以及MoE场景的动态专家负载均衡（EPLB），融入加速算子的API中，实现接口替换后的自动使能。详情请参见[多卡并行](./features/parallelism.md)和[动态专家负载均衡](./features/DyEPLB.md)。
- FA_Power_Cap 技术：面向长序列视频生成场景，通过切分 FA 并重排 FA 与通信执行顺序，降低整网平均功耗并提升端到端性能。详情请参见[FA_Power_Cap 技术](./features/fa_power_cap.md)。
- 自动亲和加速：基于torch.compile的inductor机制，自定义融合pass，实现昇腾亲和算子替换。

>[!NOTE] 说明
>
>- 基于MindIE SD实现昇腾加速的diffusers模型发布在[Modelers](https://modelers.cn/models?name=MindIE&page=1&size=16)和[ModelZoo](https://www.hiascend.com/software/modelzoo)。
>对于相关但非本仓库聚焦的特性，在examples目录中提供了样例以供参考，例如，服务化部署样例请参考[服务化](../../examples/service)，多模态推理加速样例请参见[Cache](../../examples/cache)。

## 架构介绍

MindIE SD架构图展示了基于PyTorch框架对外提供的昇腾加速能力与模块构成，各加速能力支持独立使用，主要包含cache、parallelism、quantization、layer、kernel等模块。

MindIE SD的相关接口遵从diffusers的接口定义，部分基于MindIE SD实现昇腾加速的diffusers模型在[Modelers](https://modelers.cn/models?name=MindIE&page=1&size=16)/[ModelZoo](https://www.hiascend.com/software/modelzoo)中发布，也支持直接基于diffusers进行简单插件化改造。

![MindIE SD架构图](../figures/architecture_overview.png)

**基础特性：**

- layer模块：提供基础对外的加速接口（包含attn、MoE、quant等特性的layer），是高阶特性的基础，本身可以单独使用。
- kernel模块：提供多模态生成相关的昇腾高性能kernel，支持AscendC和Triton等编程语言的算子接入。
- compilation模块：基于fx graph的能力，开启compile后使能融合pass，实现昇腾自动亲和加速。详情请参见[编译特性](./features/compilation.md)。

**高级特性：**

- quantization模块：支持量化能力的自动使能。
- cache模块：提供以存代算的加速能力的实现。
- parallelism模块：提供多卡并行的分布式加速能力，需要与layer模块和PyTorch协同实现。

## 目录结构

```text
|- benchmarks         // 提供核心kernel的性能看护和compilation的加速效果看护
|- build              // 编译脚本
|- csrc               // 昇腾kernel代码位置
|- docs               // 项目文档
|- examples
  |- cache            // cache特性样例：使能cache进行模型加速
  |- service          // 服务化样例：将命令行模式改造成服务化方式
  |- wan              // 模型推理样例：模型推理命令以及参数配置
|- mindiesd
  |- cache_agent      // 高阶特性：提供cache能力
  |- compilation      // 提供编译能力，基于fx graph实现自动改图（可依旧保持单算子下发）。
  |- eplb             // 高阶特性：提供专家并行负载均衡能力
  |- layers           // 提供基础的PyTorch的layer接口
  |- quantization     // 高阶特性：提供量化能力
  |- utils            // 核心工具模块，提供共享的基础设施服务和通用功能
|- tests              // 测试用例
```
