# vLLM 架构与自动异构 PP 报告

## 1. 报告目标

这份报告分两部分：

1. 串讲 vLLM 当前代码结构：它整体在做什么、模块如何分层、典型调用顺序是什么。
2. 说明当前工作树里，为支持自动异构 GPU Pipeline Parallel 做了哪些实际改动，这些改动分别落在哪些环节。

本文只描述当前代码事实，不展开尚未落地的后续设计。

## 2. vLLM 整体在做什么

从仓库首页可以直接概括出 vLLM 的定位：它是一个面向大语言模型推理与服务的高吞吐运行时。它既提供离线 Python API，也提供在线 OpenAI-compatible 服务接口，并且把请求调度、KV cache 管理、模型执行、分布式并行和设备通信统一在一套运行时里。

`README.md` 强调的几个关键词，基本就是整个系统的设计目标：

- 高吞吐 serving
- `PagedAttention`
- continuous batching
- CUDA/HIP graph
- quantization
- speculative decoding
- chunked prefill
- tensor / pipeline / data / expert parallelism

对应代码上，vLLM 并不是简单包了一层 Hugging Face，而是自己实现了一套完整的推理运行时：

- 外层负责参数解析、CLI、HTTP API、离线 `LLM` 接口
- 中间层负责引擎生命周期、请求调度、KV cache 规划
- 下层负责 executor、worker、model runner、模型加载和 distributed group

## 3. 从外到内的模块分层

### 3.1 `entrypoints`

目录：[`vllm/entrypoints/`](vllm/entrypoints/)

这一层是用户真正接触到的入口：

- [`vllm/entrypoints/llm.py`](vllm/entrypoints/llm.py)：离线 Python API，核心类是 `LLM`
- [`vllm/entrypoints/cli/`](vllm/entrypoints/cli/)：CLI 入口，如 `vllm serve`
- [`vllm/entrypoints/openai/api_server.py`](vllm/entrypoints/openai/api_server.py)：OpenAI-compatible HTTP 服务

它的职责不是做底层推理，而是把用户输入整理成统一的 engine 请求。

### 3.2 `config`

目录：[`vllm/config/`](vllm/config/)

这一层负责配置声明、校验和装配，是整个系统的“静态描述层”。

关键文件：

- [`vllm/config/model.py`](vllm/config/model.py)：模型相关配置，负责模型架构、hidden size、层数、KV head 等
- [`vllm/config/parallel.py`](vllm/config/parallel.py)：并行拓扑配置，负责 TP/PP/DP/EP/DCP 等
- [`vllm/config/vllm.py`](vllm/config/vllm.py)：顶层 `VllmConfig`，把所有子配置合成一份全局配置

这层的核心价值是：下游所有 engine / executor / worker / model runner 都共享同一份 `VllmConfig`。

### 3.3 `engine`

目录：[`vllm/engine/`](vllm/engine/)

这一层偏向外部接口和参数适配。

关键文件：

- [`vllm/engine/arg_utils.py`](vllm/engine/arg_utils.py)：把 CLI/Python 参数构造成 `VllmConfig`
- [`vllm/engine/llm_engine.py`](vllm/engine/llm_engine.py)：同步引擎外部门面
- [`vllm/engine/async_llm_engine.py`](vllm/engine/async_llm_engine.py)：异步引擎外部门面

当前主执行逻辑已经明显收敛在 `v1`，所以这里更多是“门面层”和“兼容层”。

### 3.4 `v1/engine`

目录：[`vllm/v1/engine/`](vllm/v1/engine/)

这是当前主引擎层，负责请求生命周期与 EngineCore 对接。

关键文件：

- [`vllm/v1/engine/llm_engine.py`](vllm/v1/engine/llm_engine.py)
- [`vllm/v1/engine/async_llm.py`](vllm/v1/engine/async_llm.py)
- [`vllm/v1/engine/core.py`](vllm/v1/engine/core.py)

`LLMEngine` 和 `AsyncLLM` 是用户请求进入运行时的主要门口，`EngineCore` 是真正驱动 executor、KV cache 和 scheduler 的内核。

### 3.5 `v1/core`

目录：[`vllm/v1/core/`](vllm/v1/core/)

这是运行时内核层，主要处理：

- scheduler
- KV cache 配置与管理
- 请求状态推进
- scheduler output 到 executor 的桥接

关键文件：

- [`vllm/v1/core/sched/scheduler.py`](vllm/v1/core/sched/scheduler.py)
- [`vllm/v1/core/kv_cache_utils.py`](vllm/v1/core/kv_cache_utils.py)

这一层本质上决定“每一步该跑什么 batch、KV block 怎么分配、max_model_len 和并发能力怎么约束”。

### 3.6 `v1/executor`

目录：[`vllm/v1/executor/`](vllm/v1/executor/)

这一层负责执行后端与进程编排。

关键文件：

- [`vllm/v1/executor/abstract.py`](vllm/v1/executor/abstract.py)
- [`vllm/v1/executor/uniproc_executor.py`](vllm/v1/executor/uniproc_executor.py)
- [`vllm/v1/executor/multiproc_executor.py`](vllm/v1/executor/multiproc_executor.py)
- [`vllm/v1/executor/ray_executor.py`](vllm/v1/executor/ray_executor.py)

它回答的问题是：

- 用哪个 executor backend
- 起多少 worker
- 怎么把 RPC 发给 worker
- worker 挂了怎么监控和回收

### 3.7 `v1/worker`

目录：[`vllm/v1/worker/`](vllm/v1/worker/)

这一层负责单个 worker 的设备生命周期。

关键文件：

- [`vllm/v1/worker/worker_base.py`](vllm/v1/worker/worker_base.py)
- [`vllm/v1/worker/gpu_worker.py`](vllm/v1/worker/gpu_worker.py)
- [`vllm/v1/worker/cpu_worker.py`](vllm/v1/worker/cpu_worker.py)
- [`vllm/v1/worker/gpu/model_runner.py`](vllm/v1/worker/gpu/model_runner.py)

它负责：

- 初始化设备
- 初始化 torch distributed / model parallel 环境
- 加载模型
- 分配 KV cache
- 执行模型前向和采样

### 3.8 `model_executor`

目录：[`vllm/model_executor/`](vllm/model_executor/)

这一层更接近“模型结构与权重加载”。

关键文件：

- [`vllm/model_executor/models/registry.py`](vllm/model_executor/models/registry.py)
- [`vllm/model_executor/model_loader/__init__.py`](vllm/model_executor/model_loader/__init__.py)
- [`vllm/model_executor/layers/`](vllm/model_executor/layers/)

worker / model runner 是“运行时流程”，`model_executor` 是“模型本体和算子层”。

### 3.9 `distributed`

目录：[`vllm/distributed/`](vllm/distributed/)

这一层是所有并行能力的基础设施。

关键文件：

- [`vllm/distributed/parallel_state.py`](vllm/distributed/parallel_state.py)
- [`vllm/distributed/utils.py`](vllm/distributed/utils.py)

它负责：

- 初始化 TP / PP / DP / EP / DCP 等 process group
- 提供 rank 和 group 查询
- 提供 PP 切层、设备通信、KV/权重传输等底层工具

## 4. vLLM 的主调用顺序

### 4.1 总体流程图

```mermaid
flowchart TD
    entrypoints[EntryPoints] --> argUtils[EngineArgsAndVllmConfig]
    argUtils --> engine[LLMEngineOrAsyncLLM]
    engine --> core[EngineCore]
    core --> scheduler[SchedulerAndKVCache]
    core --> executor[Executor]
    executor --> worker[Worker]
    worker --> modelRunner[ModelRunner]
    modelRunner --> modelExecutor[ModelExecutor]
    worker --> output[SampleAndOutput]
```

### 4.2 离线主链路：`LLM.generate()`

一条典型离线链路，可以从 [`vllm/entrypoints/llm.py`](vllm/entrypoints/llm.py) 的 `LLM` 开始理解：

1. 用户构造 `LLM(...)`
2. `LLM` 内部把参数整理为 `EngineArgs`
3. [`vllm/engine/arg_utils.py`](vllm/engine/arg_utils.py) 构造 `VllmConfig`
4. `LLMEngine` 或其 `v1` 实现接管请求生命周期
5. `EngineCore` 创建 executor，初始化 KV cache，建立 scheduler
6. executor 选择 `uni/mp/ray` 后端并拉起 worker
7. worker 初始化设备、加载模型、构造 `ModelRunner`
8. scheduler 每轮给出 `SchedulerOutput`
9. executor 把 `execute_model()` 下发给 worker
10. 最后一个 PP stage 进行采样，产出 `RequestOutput`

### 4.3 在线主链路：`vllm serve`

在线服务只是多了一层 HTTP/异步包装：

1. CLI 从 [`vllm/entrypoints/cli/serve.py`](vllm/entrypoints/cli/serve.py) 进入
2. 转到 [`vllm/entrypoints/openai/api_server.py`](vllm/entrypoints/openai/api_server.py)
3. 创建 `AsyncLLM`
4. 之后仍然进入同一条 `VllmConfig -> EngineCore -> Executor -> Worker -> ModelRunner` 路径

## 5. 关键文件与一行职责

| 文件 | 作用 |
| --- | --- |
| [`README.md`](README.md) | 仓库定位、能力概览与产品级描述 |
| [`vllm/entrypoints/llm.py`](vllm/entrypoints/llm.py) | 离线 `LLM` 接口入口 |
| [`vllm/entrypoints/openai/api_server.py`](vllm/entrypoints/openai/api_server.py) | 在线 OpenAI-compatible 服务入口 |
| [`vllm/engine/arg_utils.py`](vllm/engine/arg_utils.py) | 参数解析与 `VllmConfig` 组装中心 |
| [`vllm/config/model.py`](vllm/config/model.py) | 模型结构、层数、head 数等模型级配置 |
| [`vllm/config/parallel.py`](vllm/config/parallel.py) | TP/PP/DP 等并行配置和拓扑约束 |
| [`vllm/config/vllm.py`](vllm/config/vllm.py) | 顶层配置聚合与初始化校验 |
| [`vllm/v1/engine/core.py`](vllm/v1/engine/core.py) | EngineCore，负责 executor / KV cache / scheduler 初始化 |
| [`vllm/v1/core/sched/scheduler.py`](vllm/v1/core/sched/scheduler.py) | 请求调度与 batch 规划核心 |
| [`vllm/v1/executor/abstract.py`](vllm/v1/executor/abstract.py) | executor 抽象与后端选择入口 |
| [`vllm/v1/executor/multiproc_executor.py`](vllm/v1/executor/multiproc_executor.py) | 多进程 worker 编排 |
| [`vllm/v1/worker/gpu_worker.py`](vllm/v1/worker/gpu_worker.py) | GPU worker 生命周期与设备初始化 |
| [`vllm/v1/worker/gpu/model_runner.py`](vllm/v1/worker/gpu/model_runner.py) | 模型前向、KV cache、采样执行 |
| [`vllm/model_executor/models/registry.py`](vllm/model_executor/models/registry.py) | 模型架构到实现类的注册表 |
| [`vllm/distributed/parallel_state.py`](vllm/distributed/parallel_state.py) | TP/PP/DP 等 group 的初始化和查询 |

## 6. 自动异构 GPU PP 改动：目标与范围

当前工作树中的目标可以概括为：

- 支持显式 `PP stage -> GPU group` 绑定
- 支持显式 `pp_layer_partition`
- 在此基础上，支持启动时自动计算 heterogeneous PP partition

但这套支持当前仍然有明确边界：

- 仅单机
- 仅 `mp` executor
- 仅 `data_parallel_size == 1`
- 依赖显式 `pp_stage_device_map`
- 自动求解是静态 heuristic，不是运行时动态迁移

## 7. 自动异构 PP 的改动链路总图

```mermaid
flowchart LR
    cli[CLIOrPythonArgs] --> parallelConfig[ParallelConfig]
    parallelConfig --> vllmConfig[VllmConfig]
    vllmConfig --> solver[pp_partitionSolver]
    solver --> partition[ResolvedPPLayerPartition]
    partition --> modelConfig[ModelLayerRangeSelection]
    partition --> utils[getPPIndices]
    parallelConfig --> placement[StageDevicePlacement]
    placement --> gpuWorker[GPUWorkerInitDevice]
    solver --> kvBudget[KVLayerCostEstimate]
    kvBudget --> kvConfigs[StageLocalKVConfig]
```

这张图对应的实际代码路径是：

1. 参数进入 `ParallelConfig`
2. `VllmConfig.resolve_auto_pp_layer_partition()` 触发自动求解
3. [`vllm/distributed/pp_partition.py`](vllm/distributed/pp_partition.py) 生成 partition
4. [`vllm/config/model.py`](vllm/config/model.py) 和 [`vllm/distributed/utils.py`](vllm/distributed/utils.py) 消费 partition
5. [`vllm/v1/worker/gpu_worker.py`](vllm/v1/worker/gpu_worker.py) 消费 stage-device map 做显式绑卡
6. [`vllm/v1/core/kv_cache_utils.py`](vllm/v1/core/kv_cache_utils.py) 负责 stage-local 的 KV 约束

## 8. 自动异构 PP 具体改了什么

### 8.1 配置面：`ParallelConfig`

文件：[`vllm/config/parallel.py`](vllm/config/parallel.py)

这一层新增了自动异构 PP 的主配置面：

- `pp_partition_strategy`
- `pp_layer_partition`
- `pp_stage_device_map`
- `pp_auto_partition_safety_margin_gb`
- `pp_auto_partition_log_details`

它做了三类事情：

1. 声明新的配置字段
2. 对自动模式做约束校验
3. 提供 stage / rank / device 映射 helper

当前自动模式的约束在这里被明确写死：

- `pipeline_parallel_size > 1`
- 必须提供 `pp_stage_device_map`
- `data_parallel_size == 1`
- `nnodes == 1`
- `distributed_executor_backend == "mp"`

同时它还提供了几个重要 helper：

- `get_pp_layer_partition()`
- `set_pp_layer_partition()`
- `get_pp_stage_device_map()`
- `get_pp_rank()`
- `get_tp_rank()`
- `get_stage_local_device_id()`

也就是说，`ParallelConfig` 不只是配置容器，它已经开始承担“自动异构 PP 的解析与映射中枢”角色。

### 8.2 参数入口：`EngineArgs`

文件：[`vllm/engine/arg_utils.py`](vllm/engine/arg_utils.py)

这一层把新配置接到了 CLI 和 Python 参数入口：

- `--pp-partition-strategy`
- `--pp-layer-partition`
- `--pp-stage-device-map`
- `--pp-auto-partition-safety-margin-gb`
- `--disable-pp-auto-partition-log-details`

之后在构造 `ParallelConfig` 时，再把这些字段传下去。

所以从用户视角看，这里是“自动异构 PP 能不能被配置起来”的入口。

### 8.3 自动求解入口：`VllmConfig`

文件：[`vllm/config/vllm.py`](vllm/config/vllm.py)

这里新增了一个关键方法：

- `resolve_auto_pp_layer_partition()`

并且在 `current_platform.check_and_update_config(self)` 之后主动调用它。

这意味着自动异构 PP 的求解时机被放在：

- 平台相关配置已收敛
- block size 等关键参数已可用
- 但 worker 尚未真正开始执行前

也就是说，自动分层发生在“配置初始化阶段”，而不是“worker 运行阶段”。

最终它会把自动求解出的结果写回：

- `parallel_config.pp_layer_partition`

从这一刻起，后续模块看到的就是一份显式 partition。

### 8.4 自动求解器：`pp_partition.py`

文件：[`vllm/distributed/pp_partition.py`](vllm/distributed/pp_partition.py)

这个文件是自动异构 PP 的核心新增模块。

它做的事可以分成两步：

1. `_build_stage_budgets(vllm_config)`
   计算每个 PP stage 的资源预算
2. `allocate_heterogeneous_pp_partition(...)`
   在容量约束下分配层数

入口函数是：

- `resolve_auto_pp_layer_partition(vllm_config)`

它的主要逻辑是：

- 从 `pp_stage_device_map` 读出每个 stage 的 GPU 组
- 用 `torch.cuda.get_device_properties()` 取每张卡的静态属性
- 估算单层权重成本
- 复用 `kv_cache_utils.py` 里的单层 KV cache 成本估算
- 给首 stage 和末 stage 增加 embedding / lm_head / norm 固定开销
- 得到每个 stage 的 `max_layers`
- 根据策略选择 score
  - `auto_memory`：用容量上限做 score
  - `auto_hetero`：用 GPU 静态算力启发式做 score
- 调用分配器生成最终 `partition`

这套求解是静态 heuristic，不做 online rebalance。

### 8.5 切层消费点：`config/model.py` 与 `distributed/utils.py`

文件：

- [`vllm/config/model.py`](vllm/config/model.py)
- [`vllm/distributed/utils.py`](vllm/distributed/utils.py)

改动后，PP 切层有两个消费点：

1. `ModelConfig.get_layers_start_end_indices()`
2. `get_pp_indices()`

现在它们都会优先读取 `ParallelConfig` 里的显式 partition，而不是只走原有均匀/不均匀切层逻辑。

顺序上大致是：

- 如果 `parallel_config.pp_layer_partition` 已经存在，就按它切
- 否则回退到旧逻辑

所以自动求解器的核心意义并不是替换所有切层代码，而是“提前生成一份显式 partition，让原有消费路径继续工作”。

### 8.6 设备放置消费点：`gpu_worker.py`

文件：[`vllm/v1/worker/gpu_worker.py`](vllm/v1/worker/gpu_worker.py)

这里接通了显式 `stage -> device group` 的落地消费。

在 `init_device()` 里，worker 现在会先调用：

- `parallel_config.get_stage_local_device_id(self.rank)`

如果配置里给了显式 stage-device map，就直接把当前 rank 绑定到对应的 CUDA device；只有没有显式映射时，才回退到原来的本地 rank 推导逻辑。

也就是说，自动异构 PP 不是只改“层怎么切”，还改了“这个 stage 实际跑在哪张卡上”。

### 8.7 KV cache 相关改动：`kv_cache_utils.py`

文件：[`vllm/v1/core/kv_cache_utils.py`](vllm/v1/core/kv_cache_utils.py)

这里改了两件重要的事情。

第一，新增：

- `estimate_decoder_layer_kv_cache_bytes(vllm_config)`

这个 helper 会估算“每个 decoder layer、每个 rank 的 KV cache 字节数”，并被 `pp_partition.py` 直接复用。

这一步很关键，因为自动切层不能只看权重，还必须把 KV cache 压力算进去。

第二，KV cache 的 `num_blocks` 收敛逻辑从“全局一刀切”改成了“两级收敛”：

- worker 侧：同一 PP stage 内，TP rank 对齐到该 stage 的最小 `num_blocks`
- scheduler 侧：仍然取跨所有 stage 的全局最小值作为安全上限

这意味着：

- 大显存 stage 不再被强制缩到和所有 stage 完全一样
- 但端到端调度安全上限仍然受最小 stage 约束

这是当前实现里比较保守但比较稳的折中。

### 8.8 测试层

相关测试文件：

- [`tests/test_config.py`](tests/test_config.py)
- [`tests/distributed/test_auto_pp_partition.py`](tests/distributed/test_auto_pp_partition.py)
- [`tests/distributed/test_pipeline_partition.py`](tests/distributed/test_pipeline_partition.py)
- [`tests/v1/core/test_kv_cache_utils.py`](tests/v1/core/test_kv_cache_utils.py)

覆盖了几类事实：

- 新配置字段的解析与校验
- 自动模式对 `pp_stage_device_map` 的依赖
- 显式 partition 对环境变量的覆盖
- 自动求解器的纯分配逻辑
- scheduler KV 配置对“全局最小 num_blocks”的约束

## 9. 自动异构 PP 的调用顺序

结合当前代码，自动异构 PP 的调用顺序可以按下面理解：

1. 用户通过 CLI 或 Python 参数设置：
   - `pp_partition_strategy`
   - `pp_stage_device_map`
   - 可选 `pp_auto_partition_safety_margin_gb`
2. [`vllm/engine/arg_utils.py`](vllm/engine/arg_utils.py) 构造 `ParallelConfig`
3. [`vllm/config/parallel.py`](vllm/config/parallel.py) 对自动策略做合法性校验
4. [`vllm/config/vllm.py`](vllm/config/vllm.py) 在配置初始化阶段调用 `resolve_auto_pp_layer_partition()`
5. [`vllm/distributed/pp_partition.py`](vllm/distributed/pp_partition.py) 构建各 stage 预算并求解出 partition
6. 求解结果写回 `parallel_config.pp_layer_partition`
7. [`vllm/config/model.py`](vllm/config/model.py) 与 [`vllm/distributed/utils.py`](vllm/distributed/utils.py) 消费这份 partition
8. [`vllm/v1/worker/gpu_worker.py`](vllm/v1/worker/gpu_worker.py) 消费 `pp_stage_device_map`，把 rank 绑到对应 GPU
9. [`vllm/v1/core/kv_cache_utils.py`](vllm/v1/core/kv_cache_utils.py) 在 KV 配置阶段按 PP stage 收敛 `num_blocks`

## 10. 当前实现能力边界

当前工作树中的自动异构 PP 实现，能力边界非常明确：

- 只支持单机 `mp`
- 只支持 `data_parallel_size == 1`
- 只支持 CUDA-like 设备
- 必须由用户显式提供 `pp_stage_device_map`
- 自动分层是静态 heuristic，不是运行时动态迁移
- `compute_score` 仍是静态启发式，不是 profile-based 模型
- `scheduler` 侧并发能力依然受全局最小 stage 的 `num_blocks` 约束
- 还没有覆盖 Ray、多机、DP 组合、profile 校正、真实异构端到端回归

换句话说，这一版更像是：

- 先把“自动生成 partition”这条主链路打通
- 再把它接回已有的 PP 切层、设备放置和 KV cache 约束路径

而不是一次性做完整异构 runtime 优化。

## 11. 总结

如果把当前工作树的改动抽象成一句话，它做的是：

> 在 vLLM 现有的 PP 运行时之上，新增了一层“自动异构 PP 配置与求解前置阶段”，把异构 GPU 的显存与静态算力差异，在 worker 真正启动前折叠成一份显式 `pp_layer_partition`，再复用已有的切层、设备放置和 KV cache 初始化路径。

这也是为什么这次改动主要集中在以下几个环节：

- 配置面
- 配置初始化阶段的自动求解入口
- PP 切层消费点
- GPU worker 的显式设备放置
- KV cache 的 stage-local 约束

从工程角度看，这是一种侵入较小、但主链路完整的实现方式。
