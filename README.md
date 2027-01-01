Learn more about LTX-2.3 in the [LTX-2.3 models](MODELS-LTX-2.3.md).

Plan analysis text to video template code to learn how to build a text-to-video model.

Build a code list content to help you get started with LTX-2.3.

---------------------------------------------------------------------------------
# LTX-2 源码阅读指南

本指南按仓库默认的推理路径展开：`python -m ltx_pipelines.distilled`。它从 CLI 一直追到 Transformer 去噪、VAE 解码和媒体写出，并为主调用链中的函数/类提供可点击的源码定义链接。代码可能随版本变化，链接中的行号以本指南编写时的工作区为准。

> 范围说明：LTX-2 包含大量底层数值算子、媒体 I/O 和训练辅助函数。本指南逐项解释端到端推理主链中被调用的函数，以及训练主链的入口；不会把所有未参与这两条主链的私有工具函数混入流程。其他功能从文末的模块索引进入。

## 1. 项目分层

| 部分 | 职责 | 从这里开始 |
| --- | --- | --- |
| `ltx-pipelines` | 面向用户的生成流程、CLI、分块、条件输入和媒体 I/O | [DistilledPipeline](packages/ltx-pipelines/src/ltx_pipelines/distilled.py#L168) |
| `ltx-core` | 模型结构、扩散组件、条件类型、权重加载、VAE 和调度器 | [LTX2Scheduler](packages/ltx-core/src/ltx_core/components/schedulers.py#L14)、[Transformer blocks](packages/ltx-core/src/ltx_core/model/transformer/transformer.py#L24) |
| `ltx-trainer` | 数据准备、训练生命周期、训练策略、检查点与日志 | [LtxvTrainer](packages/ltx-trainer/src/ltx_trainer/trainer.py#L69) |
| `ltx-kernels` | CUDA/C++ 等性能算子；由 core 或相关组件按需调用 | [ltx-kernels README](packages/ltx-kernels/README.md) |

典型依赖方向是：`ltx-pipelines` 组织一次生成，调用 `ltx-core` 的模型和扩散能力；core 在需要时调用 kernels。训练则由 `ltx-trainer` 驱动策略和模型，不是推理 pipeline 的一部分。

## 2. 默认推理完整顺序

```mermaid
flowchart TD
    A["distilled.main()：解析 CLI、构造 pipeline"] --> B["DistilledPipeline.__init__()：组装组件"]
    B --> C["DistilledPipeline.stream_chunks()：启动生成"]
    C --> D["_prepare_run()：校验、编码文本、解析帧数"]
    D --> E["generate_uniform_chunks()：建立 latent 分块"]
    E --> F["denoise_chunks() + DiffusionStage.__call__()：第一阶段去噪"]
    F --> G["spatially_upsample_chunks()：latent 空间放大 2 倍"]
    G --> H["denoise_chunks() + DiffusionStage.__call__()：第二阶段细化"]
    H --> I["decode_chunks()：VAE 解码并拼接片段"]
    I --> J["encode_media_segments()：编码视频/音频文件"]
```

默认 CLI 在未指定分块参数时仍通过 `stream_chunks()` 工作，但 chunk plan 是一个覆盖整段视频的 chunk。Python API 的 `DistilledPipeline.__call__()` 则将解码流收集为 `PipelineOutput`。

### 第一步：CLI 入口和参数

运行命令见仓库 [README Quick Start](README.md#-quick-start)。Python 模块入口是 `python -m ltx_pipelines.distilled`。

| 函数 | 作用 | 返回值/副作用 |
| --- | --- | --- |
| [main()](packages/ltx-pipelines/src/ltx_pipelines/distilled.py#L518) | 配置日志，建立参数解析器，读取参数，创建 `DistilledPipeline`，调用生成流并交给媒体编码器 | 无显式返回值；副作用是写出目标媒体文件 |
| [resolve_cli_params()](packages/ltx-pipelines/src/ltx_pipelines/utils/args.py#L649) | 解析并检查模型路径等 CLI 参数，准备 pipeline 参数 | `PipelineParams` |
| [default_2_stage_distilled_arg_parser()](packages/ltx-pipelines/src/ltx_pipelines/utils/args.py#L1617) | 建立 distilled 两阶段 pipeline 的 argparse 参数集合 | `argparse.ArgumentParser` |
| [chunk_config_from_args()](packages/ltx-pipelines/src/ltx_pipelines/utils/args.py#L1098) | 从命令行窗口/携带帧参数建立分块配置 | `ChunkConfig` 或 `None` |
| [encode_media_segments()](packages/ltx-pipelines/src/ltx_pipelines/utils/media_io/encode.py#L54) | 消费输出片段，编码并复用音视频流写入目标文件 | 无显式返回值；执行文件 I/O |

`main()` 的核心依赖顺序是：`resolve_cli_params()` → parser 的 `parse_args()` → `DistilledPipeline(...)` → `pipeline.stream_chunks(...)` → `encode_media_segments(...)`。CLI 选择流式接口，是为了能按片段解码和写出，不必把长视频全部保存在内存中。

### 第二步：组装组件

| 类/函数 | 作用 | 返回值/副作用 |
| --- | --- | --- |
| [DistilledPipeline](packages/ltx-pipelines/src/ltx_pipelines/distilled.py#L168) | 两阶段 distilled 视频生成器 | 类定义 |
| [DistilledPipeline.__init__()](packages/ltx-pipelines/src/ltx_pipelines/distilled.py#L175) | 建立文本编码器、图像条件器、扩散阶段、空间 upsampler、视频/音频 decoder、时长预测器 | 无显式返回值；保存各组件到实例字段 |
| [DiffusionStage.from_checkpoint()](packages/ltx-pipelines/src/ltx_pipelines/utils/blocks/diffusion_stage.py#L127) | 根据 transformer checkpoint、LoRA、量化和 offload 设置建立扩散阶段 | `DiffusionStage` 实例；模型权重通常在实际调用时惰性构建 |
| [should_use_ancestral_sampler()](packages/ltx-pipelines/src/ltx_pipelines/distilled.py#L138) | 根据 checkpoint 版本判断是否使用 ancestral Euler sampler | `bool` |

注意：构造 pipeline 不等于已经完成一次模型前向。`DiffusionStage.from_checkpoint()` 主要组织 builder 和运行配置，模型的装载/执行由后续 stage 调用驱动。

### 第三步：准备一次生成

| 函数 | 作用 | 返回值 |
| --- | --- | --- |
| [DistilledPipeline._prepare_run()](packages/ltx-pipelines/src/ltx_pipelines/distilled.py#L252) | 校验帧数和分辨率、解码图像条件、初始化随机数生成器、编码 prompt、确定帧数/tiling，并计算 stage 1 分辨率 | `_DistilledRunContext`，保存本次运行要复用的状态 |
| [PromptEncoder.__call__()](packages/ltx-pipelines/src/ltx_pipelines/utils/blocks/prompt_encoder.py#L148) | 通过 Gemma 编码 prompt，再用 embeddings processor 生成模型需要的上下文 | `list[EmbeddingsProcessorOutput]`；pipeline 取其视频和音频编码 |
| [ImageConditioner.load_conditionings()](packages/ltx-pipelines/src/ltx_pipelines/utils/blocks/image_conditioner.py#L91) | 读取、解码和预处理图像条件 | `LoadedImageConditioning` 列表 |
| [DurationPredictor.__call__()](packages/ltx-pipelines/src/ltx_pipelines/utils/blocks/duration_predictor.py#L68) | 从视频/音频文本编码预测时长（仅在自动帧数路径使用） | 预测的帧数；之后会按模型时间网格对齐 |
| [DistilledPipeline._sampler_kwargs()](packages/ltx-pipelines/src/ltx_pipelines/distilled.py#L336) | 为当前阶段生成采样循环覆盖参数 | 参数字典；非 ancestral 采样时为空字典 |
| [DistilledPipeline._video_conditionings()](packages/ltx-pipelines/src/ltx_pipelines/distilled.py#L346) | 创建按 chunk 生成图像条件项的 callable | `MakeVideoConditionings` callable |

核心数据从普通 prompt 变成 `video_context` 和 `audio_context`。图像输入则变成 latent 条件项，稍后由 chunk 的条件工厂按局部帧位置生成。

### 第四步：分块并执行两阶段扩散

| 函数 | 作用 | 返回值 |
| --- | --- | --- |
| [DistilledPipeline.stream_chunks()](packages/ltx-pipelines/src/ltx_pipelines/distilled.py#L413) | 串起准备、分块、第一阶段去噪、空间放大、第二阶段去噪和解码 | `(Iterator[PlaybackSegment], num_frames, TilingConfig)` |
| [generate_uniform_chunks()](packages/ltx-pipelines/src/ltx_pipelines/chunks/planner.py#L75) | 根据目标形状和 `ChunkConfig` 建立每段的 latent、上下文和条件工厂 | `Iterator[Chunk]` |
| [denoise_chunks()](packages/ltx-pipelines/src/ltx_pipelines/chunks/operators.py#L40) | 对每个 chunk 物化条件、调用扩散 stage 去噪，并维护相邻 chunk 的 carry latent/keyframes | `Iterator[Chunk]` |
| [DiffusionStage.__call__()](packages/ltx-pipelines/src/ltx_pipelines/utils/blocks/diffusion_stage.py#L426) | 构建/取得 transformer，建立 latent 状态并运行去噪循环 | `VideoAudio[LatentState]`，即视频和音频 latent state 的组合 |
| [LTX2Scheduler.execute()](packages/ltx-core/src/ltx_core/components/schedulers.py#L21) | 依据步数及 token 数生成噪声强度 sigma 序列 | `torch.FloatTensor` |
| [SimpleDenoiser.__call__()](packages/ltx-pipelines/src/ltx_pipelines/utils/denoisers.py#L226) | 对没有额外 guidance 的单次模型预测路径做适配 | `VideoAudio[DenoisedLatentResult]` |
| [BasicAVTransformerBlock.forward()](packages/ltx-core/src/ltx_core/model/transformer/transformer.py#L206) | 执行音视频 Transformer block 的前向计算，包括注意力/条件交互 | 更新后的视频、音频隐藏状态（具体 tuple 结构见函数签名） |
| [spatially_upsample_chunks()](packages/ltx-pipelines/src/ltx_pipelines/chunks/operators.py#L150) | 将 stage 1 的视频 latent 和生成的 keyframe latent 做 2 倍空间放大，其他 chunk 状态透传 | `Iterator[Chunk]` |

`DistilledPipeline.stream_chunks()` 使用固定的 distilled sigma 序列：第一阶段在目标分辨率的一半去噪，随后用 latent upsampler 做 2 倍空间放大，再由第二阶段细化。版本满足条件时每一步还会注入 ancestral noise。chunk iterator 是惰性消费的：前一个 operator 产出的 chunk 会被下一个 operator 逐段处理。

### 第五步：解码并写文件

| 函数 | 作用 | 返回值/副作用 |
| --- | --- | --- |
| [decode_chunks()](packages/ltx-pipelines/src/ltx_pipelines/chunks/operators.py#L192) | 将视频 latent 和音频 latent 解码，处理 chunk 携带重叠并产出播放片段 | `Iterator[PlaybackSegment]` |
| [VideoDecoder.__call__()](packages/ltx-pipelines/src/ltx_pipelines/utils/blocks/video_decoder.py#L122) | 将视频 latent 解码成像素视频 chunk | `Iterator[torch.Tensor]` |
| [AudioDecoder.__call__()](packages/ltx-pipelines/src/ltx_pipelines/utils/blocks/audio_decoder.py#L55) | 将音频 latent 解码为 waveform/audio 对象 | `Audio` |
| [DistilledPipeline.__call__()](packages/ltx-pipelines/src/ltx_pipelines/distilled.py#L367) | Python API 入口；委托给 `stream_chunks()`，再打包结果 | `PipelineOutput` |
| [pipeline_output_from_chunks()](packages/ltx-pipelines/src/ltx_pipelines/chunks/export.py#L66) | 将解码片段汇总成 API 返回对象 | `PipelineOutput` |
| [encode_media_segments()](packages/ltx-pipelines/src/ltx_pipelines/utils/media_io/encode.py#L54) | 将视频/音频片段编码并写入容器文件 | 无显式返回值；写文件 |

CLI 路径直接将 `decode_chunks()` 的片段交给 `encode_media_segments()`；Python API 路径则可以调用 `DistilledPipeline.__call__()` 获取 `PipelineOutput`。这两条路径共用模型生成主体，但在结果交付方式上不同。

## 3. 关键概念

- **Latent**：VAE 压缩后的时空表示；扩散 Transformer 在 latent 上工作，最后才解码为像素视频/音频。
- **Sigma**：每一步对应的噪声强度。scheduler 产生 sigma 序列，denoising loop 按序更新 latent。
- **Denoiser / Transformer**：根据 noisy latent、时间步和文本/条件上下文预测去噪结果。音频和视频作为相关模态共同建模。
- **Conditioning**：图像、文本或参考视频等输入对生成的约束，进入对应 modality 的条件项/上下文。
- **Guidance**：CFG、STG、模态 guidance 等在预测阶段调节条件对结果的影响。Distilled 默认路径以蒸馏模型和固定少步采样为主，不等同于 guided TI2Vid 路径。
- **Stage / Chunk**：Stage 是生成/细化阶段；Chunk 是长视频的时间窗口。单个短视频默认通常只规划一个 chunk，但仍经过统一 chunk operator。
- **VAE**：Video VAE 解码视频 latent；Audio VAE 解码音频 latent。空间 upsampler 操作的是 latent，不是最终像素视频。

## 4. 训练代码的另一条运行链

推理看完后再看训练。训练入口脚本和 Trainer 生命周期分别负责参数/config 装载与训练编排，具体 batch 计算由策略实现。

| 函数/类 | 作用 | 返回值 |
| --- | --- | --- |
| [train.py main()](packages/ltx-trainer/scripts/train.py#L36) | 加载配置并启动训练器 | 无显式返回值；启动训练过程 |
| [LtxvTrainer.train()](packages/ltx-trainer/src/ltx_trainer/trainer.py#L106) | 训练生命周期入口，构建、准备、运行、汇总并清理 | `(saved_checkpoint_path, TrainingStats)` |
| [LtxvTrainer._build_and_prepare()](packages/ltx-trainer/src/ltx_trainer/trainer.py#L150) | 创建模型、Accelerator、optimizer 并解析恢复状态 | `None`；结果存入 trainer 实例 |
| [LtxvTrainer._setup_for_training()](packages/ltx-trainer/src/ltx_trainer/trainer.py#L238) | 恢复状态、建立 dataloader、初始化训练状态 | `(TrainingProgress, Iterable)` |
| [LtxvTrainer._run_training_loop()](packages/ltx-trainer/src/ltx_trainer/trainer.py#L347) | 循环获取 batch，调用 strategy，执行验证/检查点/日志 | 峰值 GPU 内存（GB） |
| [TrainingStrategy.train_step()](packages/ltx-trainer/src/ltx_trainer/training_strategies/base_strategy.py#L95) | 策略负责的一次 batch/micro-step 训练计算 | `StepResult` |
| [LtxvTrainer._finalize_training()](packages/ltx-trainer/src/ltx_trainer/trainer.py#L487) | 统计训练结果并保存最终 checkpoint | `(Path, TrainingStats)` |

理解训练的关键是继续跟进当前配置对应的 strategy，而不是假设所有训练策略共用同一个 forward/loss 实现。

## 5. 其他 pipeline 从哪里进入

所有 CLI pipeline 都有自己的 `main()`，但会复用 `ltx-pipelines.utils.blocks`、`ltx-core` 和媒体 I/O。先看 [pipeline-selection.md](packages/ltx-pipelines/docs/pipeline-selection.md) 选任务，再看 [pipelines.md](packages/ltx-pipelines/docs/pipelines.md) 比较阶段与模型需求。

| 要理解的行为 | 入口 |
| --- | --- |
| 快速 distilled 生成 | [distilled.py](packages/ltx-pipelines/src/ltx_pipelines/distilled.py) |
| 标准生产画质 DFR | [dfr_pipeline.py](packages/ltx-pipelines/src/ltx_pipelines/dfr_pipeline.py) |
| 带 CFG/STG 的两阶段文本/图像生成 | [ti2vid_two_stages.py](packages/ltx-pipelines/src/ltx_pipelines/ti2vid_two_stages.py) |
| 教学/原型的一阶段生成 | [ti2vid_one_stage.py](packages/ltx-pipelines/src/ltx_pipelines/ti2vid_one_stage.py) |
| 视频参考与 IC-LoRA | [ic_lora.py](packages/ltx-pipelines/src/ltx_pipelines/ic_lora.py) |
| 输入音频驱动视频 | [a2vid_two_stage.py](packages/ltx-pipelines/src/ltx_pipelines/a2vid_two_stage.py) |
| 视频片段重绘 | [retake.py](packages/ltx-pipelines/src/ltx_pipelines/retake.py) |
| 多 GPU 推理封装 | `*_mgpu.py`；再跟进对应的 core [multigpu](packages/ltx-core/src/ltx_core/multigpu) 模块 |

## 6. 建议的跟读方法

1. 从 `distilled.main()` 开始，一次只追一个函数调用；先不深入 parser 的每个 flag。
2. 画出数据对象的变化：prompt → embeddings → `ModalitySpec`/conditioning → latent `Chunk` → 去噪 latent → `PlaybackSegment` → 文件。
3. 每到一个边界，记录输入、输出、shape、dtype、device。尤其留意视频 latent 与像素帧数不是同一时间分辨率。
4. 在 `DistilledPipeline.stream_chunks()` 上设断点，分别进入 `generate_uniform_chunks()`、`denoise_chunks()`、`DiffusionStage.__call__()`，观察 stage 1 和 stage 2 的 latent shape 变化。
5. 主链跑通后，再分别阅读 scheduler/sampler、Transformer block、VAE 和 loader；这些是原理细节，不必一开始从底层逐文件硬啃。
 
## 7. 项目文档索引

- [仓库 README](README.md)：安装、模型文件和官方 Quick Start。
- [Pipeline 选择指南](packages/ltx-pipelines/docs/pipeline-selection.md)：按任务选择 pipeline。
- [Pipeline 说明](packages/ltx-pipelines/docs/pipelines.md)：各 pipeline 的阶段、权重和行为差异。
- [Conditioning 说明](packages/ltx-pipelines/docs/conditioning.md)：图像/视频条件类型。
- [Trainer README](packages/ltx-trainer/README.md)：训练安装与使用。
- [Trainer 训练指南](packages/ltx-trainer/docs/training-guide.md)：训练概念和操作流程。
- [LTX-Core README](packages/ltx-core/README.md)：core 包说明。
- [LTX-Kernels README](packages/ltx-kernels/README.md)：性能 kernel 包说明。