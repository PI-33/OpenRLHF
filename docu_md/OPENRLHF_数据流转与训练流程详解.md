# OpenRLHF 训练过程与数据流转流程详解

> 本文档基于源码逐行追踪，完整记录 OpenRLHF 框架中 PPO/GRPO 训练的数据流转过程。

---

## 目录

- [整体架构概览](#整体架构概览)
- [Step 1：数据加载](#step-1数据加载)
- [Step 2：模型生成与采样](#step-2模型生成与采样)
- [Step 3：奖励计算](#step-3奖励计算)
- [Step 4：Advantage（优势值）计算](#step-4advantage优势值计算)
- [完整数据流转图](#完整数据流转图)
- [关键参数对照表](#关键参数对照表)
- [关键文件索引](#关键文件索引)
- [自定义修改指南](#自定义修改指南)

---

## 整体架构概览

OpenRLHF 的 PPO/GRPO 训练由一个 Ray Remote 的 `PPOTrainer` 协调，核心流程如下：

```
train_ppo_ray.py (入口)
    → 初始化 Ray Actor Groups（Actor / Critic / Reward / Reference 模型）
    → 初始化 vLLM 推理引擎
    → PPOTrainer.fit()
        → SamplesGenerator.generate_samples()     — 从数据集取 prompt，vLLM 生成回复
        → RemoteExperienceMaker.make_experience_batch() — 计算经验（logprobs, values, rewards, kl, advantages）
        → PPO 训练步骤（Actor loss + Critic loss）
        → 同步权重到 vLLM
        → 重复直到数据耗尽
```

---

## Step 1：数据加载

### 1.1 调用链

```
PPOTrainer.__init__()
    → prepare_datasets(strategy, tokenizer)
        → blending_datasets(args.prompt_data, ...)       # 加载原始数据
        → PromptDataset(train_data, tokenizer, strategy)  # 预处理 & 格式化
        → strategy.setup_dataloader(prompts_dataset, batch_size=1)  # 创建 DataLoader
```

### 1.2 核心文件

| 文件路径 | 作用 |
|---------|------|
| `openrlhf/cli/train_ppo_ray.py` | 训练入口，参数解析 |
| `openrlhf/trainer/ppo_trainer.py` → `prepare_datasets()` | 数据集准备函数 |
| `openrlhf/datasets/utils.py` → `blending_datasets()` | 通用数据加载函数 |
| `openrlhf/datasets/prompts_dataset.py` → `PromptDataset` | PPO Prompt 数据集类 |

### 1.3 `blending_datasets()` — 数据加载入口

**文件位置**：`openrlhf/datasets/utils.py`

```python
def blending_datasets(
    datasets,           # 逗号分隔的数据集路径，如 "path1,path2"
    probabilities=None, # 逗号分隔的采样概率，如 "0.6,0.4"
    strategy=None,
    seed=42,
    max_count=1e8,      # 每个数据集最大样本数
    stopping_strategy="all_exhausted",
    dataset_split="train",
):
```

**支持的数据格式**：
- HuggingFace 数据集（本地/远程）
- JSON / JSONL / CSV / Parquet / Arrow 本地文件
- 本地 Python 脚本（`.py`）
- `datasets.Dataset.save_to_disk` 保存的数据集

**多数据集混合**：
- 若提供 `probabilities`：按概率交错采样（`interleave_datasets`）
- 若不提供：直接拼接（`concatenate_datasets`）

### 1.4 `PromptDataset` — Prompt 预处理

**文件位置**：`openrlhf/datasets/prompts_dataset.py`

```python
class PromptDataset(Dataset):
    def __init__(self, dataset, tokenizer, strategy, input_template=None):
        # 在初始化时一次性预处理所有数据
        for data in dataset:
            prompt, label = preprocess_data(data, input_template, input_key, label_key, apply_chat_template)
            self.prompts.append(prompt)    # 格式化后的 prompt 文本
            self.labels.append(label)      # 标准答案
            self.datasources.append(data.get("datasource", "default"))

    def __getitem__(self, idx):
        return self.datasources[idx], self.prompts[idx], self.labels[idx]
```

**数据字段说明**：
- `prompt`：经过 chat template 或 input_template 格式化后的完整提示文本
- `label`：标准答案（由 `--label_key` 指定），用于奖励计算。未指定则为空字符串 `""`
- `datasource`：数据来源标识（数据中 `datasource` 字段，默认 `"default"`）

### 1.5 Prompt 格式化（Chat Template 拼接）

**发生时机**：`PromptDataset.__init__()` 中调用 `preprocess_data()` 时一次性完成。

```python
def preprocess_data(data, input_template=None, input_key="input", label_key=None, apply_chat_template=None):
    if apply_chat_template:
        # 方式 A：使用 tokenizer 的 chat_template
        chat = data[input_key]
        if isinstance(chat, str):
            chat = [{"role": "user", "content": chat}]  # 自动包装
        prompt = apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
    else:
        prompt = data[input_key]
        if input_template:
            # 方式 B：使用自定义模板
            prompt = input_template.format(prompt)
        # 方式 C：不传模板，直接使用原始文本
    label = "" if label_key is None else data[label_key]
    return prompt, label
```

**三种格式化方式（互斥，优先级从高到低）**：

| 方式 | 启动参数 | 示例输出（以 Qwen2.5 为例） |
|------|---------|--------------------------|
| A. Chat Template | `--apply_chat_template` | `<\|im_start\|>user\n1+1=?\n<\|im_end\|>\n<\|im_start\|>assistant\n` |
| B. Input Template | `--input_template "User: {}\nAssistant: "` | `User: 1+1=?\nAssistant: ` |
| C. 原始文本 | 不传模板参数 | `1+1=?` |

**如果数据已经是多轮对话格式**：
```json
{"input": [{"role": "system", "content": "你是数学助手"}, {"role": "user", "content": "1+1=?"}], "answer": "2"}
```
使用 `--apply_chat_template --input_key input --label_key answer`，`preprocess_data` 检测到 `data[input_key]` 已经是 list，直接传给 `apply_chat_template` 而不会再包装。

### 1.6 DataLoader 配置

```python
prompts_dataloader = strategy.setup_dataloader(prompts_dataset, 1, True, True, prompts_dataset.collate_fn)
```

- **`batch_size=1`**：DataLoader 每次 `next()` 只返回 1 条数据
- `PPOTrainer` 是 `@ray.remote` 单进程协调者，`dist.is_initialized()` 为 False，不会创建 `DistributedSampler`
- DataLoader 总迭代次数 = 数据集条数
- 真正的 batch 拼装在后续的 `_collect_prompt_batch()` 中完成

### 1.7 你的数据格式示例

假设训练命令使用 `--input_key question --label_key answer`：

```json
{"question": "求解方程 x^2 - 5x + 6 = 0", "answer": "x=2 或 x=3"}
{"question": "什么是机器学习？", "answer": "机器学习是一种人工智能方法..."}
```

---

## Step 2：模型生成与采样（详细版）

### 2.0 概述

本章节详细追踪 prompt 从 DataLoader 取出后，到模型生成回复、构造 Experience 的**完整调用链路**。这是 RLHF 训练中最核心的"Rollout"阶段。

### 2.1 完整调用链（带文件定位）

```
train_ppo_ray.py (入口)
  → PPOTrainer.remote(... generate_kwargs ...)           # train_ppo_ray.py:139
  → PPOTrainer.__init__()                                # ppo_trainer.py:242
      → prepare_datasets() → DataLoader                  # ppo_trainer.py:261
      → SamplesGenerator(strategy, dataloader, tokenizer, vllm_engines)  # ppo_trainer.py:265
  → PPOTrainer.fit()                                     # ppo_trainer.py:287
      → while True 循环:
          ❶ SamplesGenerator.generate_samples(**generate_kwargs)         # experience_maker.py:275
              → 唤醒 vLLM 引擎（如启用 sleep mode）
              ❷ _generate_vllm(dataloader_iter, rollout_batch_size)      # experience_maker.py:305
                  ❸ _collect_prompt_batch(dataloader_iter, num_prompts)  # experience_maker.py:212
                      → 循环 next(dataloader_iter) 凑够 rollout_batch_size 条
                  ❹ _dispatch_prompts_to_vllm(prompts, labels)          # experience_maker.py:363
                      → 构建 SamplingParams（temperature, top_p, max_tokens...）
                      → 负载均衡：查询各引擎 pending 请求数，用最小堆分配
                      → 每条 prompt 调用 llm_engine.generate_responses.remote()
                  ❺ ray.wait() 异步等待结果返回
                      → LLMRayActor.generate_responses()                # vllm_engine.py:160
                          → 创建 n_samples_per_prompt 个异步任务
                          ❻ SingleTurnAgentExecutor.execute()            # agent.py:163
                              → hf_tokenizer(prompt) → prompt_token_ids
                              → prompt 超长则截断（保留后半部分）
                              ❼ await llm_engine.generate(prompt_token_ids, sampling_params)
                                  → LLMRayActor.generate()              # vllm_engine.py:142
                                      → vLLM AsyncLLMEngine.generate()  # ⬅️ 真正调用模型推理！
                              → 拼接 prompt_token_ids + action_token_ids
                              → 计算 rollout_log_probs（可选）
                              → 如有自定义奖励函数，立即计算 reward
                              → 返回 response dict
                  ❽ _process_response_into_experience(response)         # experience_maker.py:404
                      → 构造 Experience 对象（sequences, action_mask, rewards...）
                  → 动态过滤（可选）：若 avg_score 超出阈值则丢弃，重新取 prompt
              → 返回 List[Experience]
          → train_step(rollout_samples) → PPO 训练更新
```

### 2.2 generate_kwargs 的来源与传递

**生成参数的构建时机**：在 `train_ppo_ray.py` 初始化 PPOTrainer 时一次性传入。

```python
# 文件：openrlhf/cli/train_ppo_ray.py:138-154
ppo_trainer = PPOTrainer.remote(
    args.pretrain,
    strategy,
    actor_model, critic_model, reward_model, ref_model,
    vllm_engines,
    # ---- generate_kwargs 在这里传入 ----
    do_sample=True,
    prompt_max_len=args.prompt_max_len,       # prompt 最大 token 长度（默认 1024）
    max_new_tokens=args.generate_max_len,     # 生成最大 token 长度（默认 1024）
    max_length=args.max_len,                  # 总长度上限
    temperature=args.temperature,             # 采样温度（默认 1.0）
    top_p=args.top_p,                         # Top-p 采样（默认 1.0）
)
```

**传递路径**：

```
train_ppo_ray.py 传入 generate_kwargs
    → PPOTrainer.__init__() 保存为 self.generate_kwargs
    → fit() 中调用 self.samples_generator.generate_samples(**self.generate_kwargs)
    → generate_samples() → _generate_vllm(**generate_kwargs)
    → _dispatch_prompts_to_vllm() 中构建 SamplingParams
    → SingleTurnAgentExecutor.execute() 接收 sampling_params 和 max_length
```

### 2.3 Prompt 收集（_collect_prompt_batch）

**文件位置**：`openrlhf/trainer/ppo_utils/experience_maker.py`

```python
def _collect_prompt_batch(dataloader_iter, num_prompts: int):
    """Draw up to `num_prompts` items from the prompt dataloader."""
    prompts, labels = [], []
    exhausted = False
    while len(prompts) < num_prompts:
        try:
            _, batch_prompts, batch_labels = next(dataloader_iter)
            remaining = num_prompts - len(prompts)
            prompts.extend(batch_prompts[:remaining])
            labels.extend(batch_labels[:remaining])
        except StopIteration:
            exhausted = True
            break
    return prompts, labels, exhausted
```

**要点**：
- DataLoader 的 `batch_size=1`，每次 `next()` 只取 1 条
- 循环 `rollout_batch_size` 次凑齐一批
- 返回的 `prompts` 是**已经格式化好的文本字符串**（在 Step 1 的 `preprocess_data()` 中已完成 chat_template 拼接）
- 若 DataLoader 提前耗尽，返回 `exhausted=True`

### 2.4 Prompt 分发与负载均衡（_dispatch_prompts_to_vllm）

**文件位置**：`openrlhf/trainer/ppo_utils/experience_maker.py`

这是生成流程中最关键的调度层，负责将 prompt 分配给多个 vLLM 引擎并行生成。

#### 2.4.1 构建 SamplingParams

```python
def _dispatch_prompts_to_vllm(self, prompts, labels, **generate_kwargs):
    sampling_params = SamplingParams(
        temperature=generate_kwargs.get("temperature", 1.0),
        top_p=generate_kwargs.get("top_p", 1.0),
        top_k=generate_kwargs.get("top_k", -1),
        max_tokens=generate_kwargs.get("max_new_tokens", 1024),    # 最大生成 token 数
        min_tokens=generate_kwargs.get("min_new_tokens", 1),       # 最小生成 token 数
        skip_special_tokens=generate_kwargs.get("skip_special_tokens", False),
        logprobs=1 if self.args.enable_vllm_is_correction else None,  # IS 修正时需要 logprobs
    )
    truncate_length = prompt_max_len + max_new_tokens  # 总截断长度
```

| 参数 | 来源 | 含义 |
|------|------|------|
| `temperature` | `--temperature` | 控制采样随机性，越高越随机 |
| `top_p` | `--top_p` | 核采样，保留概率质量前 p 的 token |
| `max_tokens` | `--generate_max_len` | 单次生成的最大 token 数 |
| `min_tokens` | 默认 1 | 至少生成 1 个 token |
| `logprobs` | `--enable_vllm_is_correction` | 是否返回生成时的 log probs |

#### 2.4.2 负载均衡分配

```python
    # 查询每个 vLLM 引擎当前未完成的请求数
    pending_counts = ray.get([engine.get_num_unfinished_requests.remote() for engine in self.vllm_engines])
    # 使用最小堆实现负载均衡
    engine_heap = [(count, idx) for idx, count in enumerate(pending_counts)]
    heapq.heapify(engine_heap)

    engine_indices = []
    for _ in prompts:
        current_load, engine_idx = heapq.heappop(engine_heap)
        engine_indices.append(engine_idx)
        # 每条 prompt 会产生 n_samples_per_prompt 个请求
        heapq.heappush(engine_heap, (current_load + self.args.n_samples_per_prompt, engine_idx))
```

**负载均衡策略**：
- 查询所有 vLLM 引擎的 pending 请求数
- 使用**最小堆**贪心分配：总是把下一条 prompt 分给当前负载最小的引擎
- 分配时考虑 `n_samples_per_prompt`：每条 prompt 会占用该引擎 N 个请求槽位

#### 2.4.3 发送 Ray Remote 调用

```python
    refs = []
    for idx, (prompt, label) in enumerate(zip(prompts, labels)):
        llm_engine = self.vllm_engines[engine_indices[idx]]
        ref = llm_engine.generate_responses.remote(
            prompt=prompt,              # 格式化后的 prompt 文本字符串
            label=label,                # 标准答案文本
            sampling_params=sampling_params,
            max_length=truncate_length, # prompt + response 总截断长度
            hf_tokenizer=self.tokenizer,
            num_samples=self.args.n_samples_per_prompt,  # 每条 prompt 生成几条回复
        )
        refs.append(ref)
    return refs  # 返回 Ray ObjectRef 列表，用于后续异步等待
```

**注意**：此时 `prompt` 传递的是**纯文本字符串**（已经完成 chat_template 格式化），tokenize 发生在下一步的 `execute()` 中。

### 2.5 vLLM 引擎初始化与 Executor 选择

**文件位置**：`openrlhf/trainer/ray/vllm_engine.py`

#### 2.5.1 LLMRayActor 初始化

```python
@ray.remote
class LLMRayActor:
    async def __init__(self, *args, agent_func_path=None, remote_rm_url=None, **kwargs):
        # 配置 GPU 和环境变量
        self._configure_device_env(...)
        self._configure_vllm_env(...)

        # ---- Executor 选择 ----
        if agent_func_path:
            # 自定义 Agent 模式（多轮对话等复杂场景）
            self.executor = _load_agent_executor(agent_func_path)
        else:
            # 默认：单轮生成 + 可选奖励计算
            self.executor = SingleTurnAgentExecutor(remote_rm_url)

        # 初始化 vLLM 异步推理引擎
        engine_args = vllm.AsyncEngineArgs(*args, **kwargs)
        self.llm = vllm.AsyncLLMEngine.from_engine_args(engine_args)
```

**两种 Executor 模式**：

| 模式 | 启动参数 | Executor 类 | 适用场景 |
|------|---------|-------------|---------|
| 单轮生成（默认） | `--remote_rm_url reward.py` | `SingleTurnAgentExecutor` | 标准 RLHF/GRPO 训练 |
| 自定义 Agent | `--agent_func_path agent.py` | 用户自定义 `AgentExecutorBase` 子类 | 多轮对话、工具调用等 |

#### 2.5.2 generate_responses — 异步并发生成

```python
    async def generate_responses(self, prompt, label, sampling_params,
                                  max_length, hf_tokenizer, num_samples=1):
        """为单条 prompt 生成 N 条回复"""
        tasks = [
            self.executor.execute(
                prompt=prompt,
                label=label,
                sampling_params=sampling_params,
                max_length=max_length,
                hf_tokenizer=hf_tokenizer,
                llm_engine=self,             # ← 把自身传进去，executor 用它调用 generate()
            )
            for _ in range(num_samples)
        ]
        return await asyncio.gather(*tasks)  # 并发执行 N 次生成
```

**关键点**：
- `llm_engine=self`：Executor 通过这个引用回调 `LLMRayActor.generate()` 方法
- `asyncio.gather` 并发执行 N 次，同一条 prompt 的 N 条回复同时生成
- 每次调用 `execute()` 都会独立进行 tokenize → 生成 → 拼接 → 奖励计算

### 2.6 SingleTurnAgentExecutor.execute() — 核心生成逻辑（逐行解析）

**文件位置**：`openrlhf/utils/agent.py:163-232`

这是**真正调用模型生成回复**的核心函数，下面逐步解析：

#### 2.6.1 Prompt Tokenize

```python
async def execute(self, prompt, label, sampling_params, max_length, hf_tokenizer, llm_engine):
    # 将格式化后的 prompt 文本转为 token ids
    prompt_token_ids = hf_tokenizer(prompt, add_special_tokens=False, return_tensors="pt")["input_ids"][0].tolist()
```

**注意**：`add_special_tokens=False`，因为 chat_template 已经在 Step 1 的 `preprocess_data()` 中添加了特殊 token（如 `<|im_start|>`、`<|im_end|>`）。

#### 2.6.2 Prompt 超长截断

```python
    # max_length = prompt_max_len + generate_max_len（总上限）
    # sampling_params.max_tokens = generate_max_len（生成部分上限）
    max_prompt_length = max_length - sampling_params.max_tokens
    if len(prompt_token_ids) > max_prompt_length:
        # 截断策略：保留后半部分（保留最新的对话内容）
        prompt_token_ids = prompt_token_ids[-max_prompt_length:]
```

**截断逻辑**：
- `max_length` = `prompt_max_len` + `generate_max_len` = 总上下文窗口
- 先预留 `max_tokens`（= `generate_max_len`）个位置给生成
- 剩余空间才是 prompt 可用空间
- 超长时**截断头部**（保留尾部），因为最新的对话轮次在末尾

#### 2.6.3 调用 vLLM 生成（真正的模型推理！）

```python
    # ⬇️ 这是整个流程中 真正调用模型进行文本生成 的位置
    request_output = await llm_engine.generate(prompt_token_ids, deepcopy(sampling_params))
    generation_output = request_output.outputs[0]
    action_token_ids = generation_output.token_ids   # 模型生成的 token 序列

    # 检查是否因达到 max_tokens 而被截断
    is_truncated = generation_output.finish_reason == "length"
```

**`llm_engine.generate()` 对应的底层实现**（`vllm_engine.py:142-154`）：

```python
async def generate(self, prompt_token_ids, sampling_params):
    """Token-level generation for rollout executors."""
    generator = self.llm.generate(
        TokensPrompt(prompt_token_ids=prompt_token_ids),  # 直接传 token ids（不是文本）
        deepcopy(sampling_params),
        request_id=random_uuid(),                          # 每次生成一个唯一请求 ID
    )
    # 流式输出，但只取最终结果
    final_output = None
    async for request_output in generator:
        final_output = request_output
    return final_output
```

**技术细节**：
- 使用 `TokensPrompt` 直接传入 token ids，避免 vLLM 再次 tokenize
- `self.llm` 是 `vllm.AsyncLLMEngine` 实例，内部走 vLLM 的完整推理管线（PagedAttention、连续批处理等）
- 生成结果是流式的（`async for`），但只保留最后一帧作为最终输出
- `deepcopy(sampling_params)` 避免并发时的参数共享冲突

#### 2.6.4 拼接 Prompt + Response

```python
    # 将 prompt tokens 和生成的 action tokens 拼接
    observation_token_ids = prompt_token_ids + action_token_ids
    # 记录 action 的 token 位置范围（用于后续构建 action_mask）
    action_ranges = [(len(prompt_token_ids), len(observation_token_ids))]
```

**示例**：
```
prompt_token_ids:  [101, 2023, 3310, ...]      长度 P
action_token_ids:  [5765, 8924, 102]            长度 A
observation_token_ids: [101, 2023, 3310, ..., 5765, 8924, 102]  长度 P+A
action_ranges: [(P, P+A)]  ← 标记了模型生成的部分在哪里
```

#### 2.6.5 计算 Rollout Log Probs（可选）

```python
    rollout_log_probs = None
    if sampling_params.logprobs is not None and generation_output.logprobs is not None:
        # prompt 部分的 logprobs 填 0（不是模型"选择"的）
        rollout_log_probs = [0.0] * len(prompt_token_ids)
        # action 部分逐 token 提取 logprob
        for token_id, logprob_dict in zip(action_token_ids, generation_output.logprobs):
            token_logprob = logprob_dict.get(token_id)
            rollout_log_probs.append(token_logprob.logprob if token_logprob is not None else 0.0)
```

**用途**：当启用 `--enable_vllm_is_correction`（重要性采样修正）时，需要保存 vLLM 生成时的 log probs，后续与 Actor 模型 forward 得到的 log probs 进行 IS 修正。

#### 2.6.6 构建输出字典

```python
    output = {
        "prompt": prompt,                     # 原始 prompt 文本（echo back）
        "label": label,                       # 标准答案文本
        "observation_tokens": observation_token_ids,  # prompt + response 的 token ids
        "action_ranges": action_ranges,       # action 的 token 位置范围
        "rollout_log_probs": rollout_log_probs,  # vLLM 生成时的 logprobs（可选）
        "truncated": is_truncated,            # 是否因 max_tokens 被截断
        "reward": None,                       # 奖励值（待填充）
        "scores": None,                       # 分数（待填充）
        "extra_logs": {},                     # 额外日志（待填充）
    }
```

#### 2.6.7 即时奖励计算（可选）

```python
    if self.reward_endpoints:
        try:
            # 将完整 token 序列解码为文本
            query = hf_tokenizer.decode(output["observation_tokens"], skip_special_tokens=False)
            if self.reward_func:
                # 方式 A：调用本地 Python 奖励函数
                rewards_info_list = await self._fetch_rewards_via_func([query], [prompt], [label])
            else:
                # 方式 B：调用远程 HTTP 奖励服务
                rewards_info_list = await self._fetch_rewards_via_http([query], [prompt], [label])
            rewards_info = rewards_info_list[0]
            if rewards_info:
                output.update(
                    reward=rewards_info.get("rewards"),
                    scores=rewards_info.get("scores") or rewards_info.get("rewards"),
                    extra_logs=rewards_info.get("extra_logs") or {},
                )
        except Exception as e:
            logger.info(f"Failed to fetch reward: {e}")
    return output
```

**关键点**：
- 奖励在**每条 response 生成后立即计算**，而非等所有 response 生成完再批量计算
- 传给奖励函数的 `query` 是完整的 `prompt + response` 文本（包含特殊 token）
- 每次调用奖励函数的 `queries/prompts/labels` 都是**长度为 1 的列表**

### 2.7 异步等待与动态过滤（_generate_vllm）

**文件位置**：`openrlhf/trainer/ppo_utils/experience_maker.py:305-361`

`_generate_vllm()` 是生成阶段的编排器，负责协调异步等待和动态过滤：

```python
def _generate_vllm(self, dataloader_iter, num_prompts, dynamic_filtering, **generate_kwargs):
    # ❶ 收集 prompt
    prompts, labels, exhausted = _collect_prompt_batch(dataloader_iter, num_prompts)
    if exhausted:
        return [], 0, exhausted

    # ❷ 分发到 vLLM 引擎（返回 Ray ObjectRef 列表）
    pending_refs = self._dispatch_prompts_to_vllm(prompts, labels, **generate_kwargs)
    accepted_experiences = []

    # ❸ 异步等待结果（非阻塞轮询）
    while pending_refs:
        ready_refs, pending_refs = ray.wait(pending_refs, num_returns=1, timeout=10.0)
        for ref in ready_refs:
            # 每个 ref 返回一条 prompt 的 n_samples_per_prompt 条 response
            experiences = [
                self._process_response_into_experience(response, **generate_kwargs)
                for response in ray.get(ref)
            ]

            # ❹ 动态过滤（可选）
            if dynamic_filtering and all(e.scores is not None for e in experiences):
                scores = [e.scores[0].item() for e in experiences]
                avg_reward = sum(scores) / len(scores)
                min_r, max_r = self.args.dynamic_filtering_reward_range
                if not (min_r < avg_reward < max_r):
                    experiences = []  # 丢弃这条 prompt 的所有回复

            if experiences:
                accepted_experiences.extend(experiences)
            else:
                # 被过滤掉了 → 补充取一条新 prompt
                new_prompts, new_labels, exhausted = _collect_prompt_batch(dataloader_iter, 1)
                if exhausted:
                    for remaining_ref in pending_refs:
                        ray.cancel(remaining_ref)
                    return [], prompts_consumed, True
                else:
                    new_refs = self._dispatch_prompts_to_vllm(new_prompts, new_labels, **generate_kwargs)
                    pending_refs.extend(new_refs)

    return accepted_experiences, prompts_consumed, exhausted
```

**动态过滤机制**（`--dynamic_filtering`）：
- 计算同一 prompt 的所有回复的平均 score
- 若 avg_score 不在 `(min_r, max_r)` 范围内（太简单或太难），则**丢弃整组**
- 丢弃后从 DataLoader 补取新 prompt，重新分发生成
- 目的：保证训练数据的难度适中，提高训练效率

### 2.8 Response → Experience 转换（_process_response_into_experience）

**文件位置**：`openrlhf/trainer/ppo_utils/experience_maker.py:404-469`

将 `SingleTurnAgentExecutor.execute()` 返回的字典转换为训练可用的 `Experience` 对象：

```python
def _process_response_into_experience(self, response, **generate_kwargs):
    truncate_length = prompt_max_len + max_new_tokens

    # ❶ 提取 token 序列
    tokenized_observation = response["observation_tokens"].copy()  # prompt + response tokens
    tokenized_ranges = response["action_ranges"]                   # action 的位置范围

    # ❷ 构建 mask
    sequences = torch.tensor(tokenized_observation, dtype=torch.long)
    attention_mask = torch.tensor([1] * len(tokenized_observation))
    action_mask = torch.zeros_like(attention_mask)
    for start, end in tokenized_ranges:
        action_mask[start:end] = 1  # 标记模型生成的部分

    # ❸ 截断到上下文窗口
    sequences = sequences[:truncate_length]
    attention_mask = attention_mask[:truncate_length]
    action_mask = action_mask[1:truncate_length]  # ⬅️ 注意：action_mask 从位置 1 开始，比 sequences 少 1

    # ❹ 对齐 rollout log probs
    if response["rollout_log_probs"] is not None:
        rollout_log_probs = torch.tensor(response["rollout_log_probs"][1:truncate_length])

    # ❺ 统计信息
    ones_indices = torch.where(action_mask)[0]
    response_length = (ones_indices[-1] - ones_indices[0] + 1).item() if len(ones_indices) else 0
    total_length = attention_mask.float().sum()
    is_clipped = total_length >= truncate_length
    is_truncated = response.get("truncated", False)

    # ❻ 构造 Experience 对象
    return Experience(
        sequences=sequences.unsqueeze(0),          # (1, S)
        attention_mask=attention_mask.unsqueeze(0), # (1, S)
        action_mask=action_mask.unsqueeze(0),       # (1, S-1)
        rollout_log_probs=...,                      # (1, S-1) 或 None
        prompts=[response["prompt"]],               # [str]
        labels=[response["label"]],                 # [str]
        rewards=torch.tensor([reward_val]) if reward_val is not None else None,
        scores=torch.tensor([score_val]) if score_val is not None else None,
        info={
            "response_length": ...,   # response 部分的 token 长度
            "total_length": ...,      # prompt + response 总 token 长度
            "response_clip_ratio": ..., # 是否被截断
            "truncated": ...,         # 是否因 max_tokens 而截断
            "reward": ...,            # 奖励值（方便日志记录）
            "score": ...,             # 分数值
            # + extra_logs 中的自定义字段
        },
    )
```

**`action_mask` 偏移说明**：

```
sequences:    [tok0, tok1, tok2, ..., tokS]    长度 S
action_mask:  [tok1, tok2, ..., tokS]          长度 S-1（从位置 1 开始）
```

这是因为在 PPO loss 中，`action_log_probs[t]` 表示**在看到 `sequences[:t+1]` 后预测 `sequences[t+1]` 的概率**，所以 action_mask 与 sequences 有一个位置的偏移。

### 2.9 Experience 数据结构详解

每条 vLLM 返回的 response 最终被转换为一个 `Experience` 对象：

```python
Experience(
    # ---- Token 序列 ----
    sequences,          # (1, S) — prompt + response 的 token ids
    attention_mask,     # (1, S) — 有效位置为 1（无 padding 时全为 1）
    action_mask,        # (1, S-1) — 模型生成的位置为 1，prompt 位置为 0

    # ---- Log Probs（后续在 make_experience 中填充） ----
    action_log_probs,       # None — 后续由 Actor Model forward 填充
    base_action_log_probs,  # None — 后续由 Reference Model forward 填充
    rollout_log_probs,      # (1, S-1) 或 None — vLLM 生成时的 logprobs

    # ---- Values（后续在 make_experience 中填充） ----
    values,     # None — 后续由 Critic Model forward 填充（仅 GAE 需要）
    returns,    # None — 后续在 compute_advantages_and_returns 中计算
    advantages, # None — 后续在 compute_advantages_and_returns 中计算
    kl,         # None — 后续在 make_experience 中计算

    # ---- 文本 & 奖励 ----
    prompts,    # [str] — 格式化后的 prompt 文本
    labels,     # [str] — 标准答案文本
    rewards,    # tensor([float]) 或 None — 自定义奖励函数的结果
    scores,     # tensor([float]) 或 None — 用于动态过滤的分数

    # ---- 附加信息 ----
    info,       # dict — 各种统计指标，最终会写入 wandb/tensorboard
)
```

### 2.10 `generate_samples()` 返回值

```python
return experiences, filter_pass_rate, prompts_consumed, exhausted
```

| 返回值 | 类型 | 含义 |
|-------|------|------|
| `experiences` | `List[Experience]` | 长度 = `rollout_batch_size × n_samples_per_prompt`，每个 Experience 含 1 条 response |
| `filter_pass_rate` | `Optional[float]` | 动态过滤通过率（仅 `--dynamic_filtering` 时有值） |
| `prompts_consumed` | `int` | 本轮实际消费了多少条 prompt（含被过滤的） |
| `exhausted` | `bool` | dataloader 是否已耗尽 |

### 2.11 训练循环与跳出条件

```python
def fit(self) -> None:
    for episode in range(start_episode, self.args.num_episodes):
        while True:
            rollout_samples, filter_pass_rate, prompts_consumed, is_exhausted = (
                self.samples_generator.generate_samples(**self.generate_kwargs)
            )
            total_consumed_prompts += prompts_consumed
            if is_exhausted:
                break  # ← dataloader 所有 prompt 消费完毕，跳出内层循环
            status, global_step = self.train_step(rollout_samples, global_step)
            ...
```

- **内层 `while True` 跳出条件**：`is_exhausted == True`，即 dataloader 中所有 prompt 被消费完
- **外层 `for episode` 循环**：整个数据集遍历 `num_episodes` 轮

**示例**：数据集 10000 条，`rollout_batch_size=1024`

```
第 1 轮: 消费 prompt[0:1024]    → 生成 → 训练 → global_step=1
第 2 轮: 消费 prompt[1024:2048] → 生成 → 训练 → global_step=2
...
第 9 轮: 消费 prompt[8192:9216] → 生成 → 训练 → global_step=9
第10 轮: 消费 prompt[9216:10000] → exhausted=True → break
```

### 2.12 生成阶段完整数据流图

```
┌─────────────────────────────────────────────────────────────────────────────────┐
│  从 Step 1 传入：                                                                │
│  prompts = ["<|im_start|>user\n1+1=?\n<|im_end|>\n<|im_start|>assistant\n"]    │
│  labels  = ["2"]                                                                │
└────────────┬────────────────────────────────────────────────────────────────────┘
             │
             ▼
┌────────────────────────────────────────────────────────────────────┐
│  _collect_prompt_batch()                                           │
│  从 DataLoader 逐条取出，凑够 rollout_batch_size 条                  │
│  输出：prompts: List[str], labels: List[str]                       │
└────────────┬───────────────────────────────────────────────────────┘
             │
             ▼
┌────────────────────────────────────────────────────────────────────┐
│  _dispatch_prompts_to_vllm()                                       │
│  ① 构建 SamplingParams(temperature, top_p, max_tokens, ...)        │
│  ② 查询各 vLLM 引擎 pending 数 → 最小堆负载均衡                      │
│  ③ 每条 prompt → llm_engine.generate_responses.remote()            │
│  输出：refs: List[Ray ObjectRef]                                    │
└────────────┬───────────────────────────────────────────────────────┘
             │  (Ray Remote 异步调用)
             ▼
┌────────────────────────────────────────────────────────────────────┐
│  LLMRayActor.generate_responses()           [vllm_engine.py:160]   │
│  为单条 prompt 创建 n_samples_per_prompt 个异步任务                   │
│  asyncio.gather(*tasks) → 并发执行                                  │
└────────────┬───────────────────────────────────────────────────────┘
             │  (× n_samples_per_prompt)
             ▼
┌────────────────────────────────────────────────────────────────────┐
│  SingleTurnAgentExecutor.execute()              [agent.py:163]     │
│                                                                    │
│  ① hf_tokenizer(prompt) → prompt_token_ids   [tokenize]           │
│  ② 超长截断：保留后半部分                                             │
│  ③ await llm_engine.generate(prompt_token_ids, sampling_params)    │
│     └─→ LLMRayActor.generate()              [vllm_engine.py:142]  │
│         └─→ vLLM AsyncLLMEngine.generate()   ⬅️ 模型推理在此发生！  │
│  ④ 拼接 observation_token_ids = prompt_tokens + action_tokens      │
│  ⑤ 记录 action_ranges = [(P, P+A)]                                │
│  ⑥ 提取 rollout_log_probs（可选）                                   │
│  ⑦ 如有 reward_func → 立即计算 reward & score                      │
│                                                                    │
│  输出：response dict {                                              │
│      "prompt", "label",                                            │
│      "observation_tokens", "action_ranges",                        │
│      "rollout_log_probs", "truncated",                             │
│      "reward", "scores", "extra_logs"                              │
│  }                                                                 │
└────────────┬───────────────────────────────────────────────────────┘
             │
             ▼
┌────────────────────────────────────────────────────────────────────┐
│  _generate_vllm()  ray.wait() 异步收集结果                          │
│  ① 等待任意一个 ref 完成                                            │
│  ② 调用 _process_response_into_experience() 转换                   │
│  ③ 动态过滤检查（avg_score 是否在阈值内）                             │
│  ④ 若被过滤 → 补取新 prompt → 重新分发                               │
│  ⑤ 重复直到收集够 rollout_batch_size 条                              │
└────────────┬───────────────────────────────────────────────────────┘
             │
             ▼
┌────────────────────────────────────────────────────────────────────┐
│  _process_response_into_experience()     [experience_maker.py:404] │
│  ① response dict → torch tensors                                  │
│  ② 构建 sequences, attention_mask, action_mask                     │
│  ③ 截断到 truncate_length                                          │
│  ④ 统计 response_length, total_length, truncated                   │
│                                                                    │
│  输出：Experience(                                                  │
│      sequences=(1,S), attention_mask=(1,S), action_mask=(1,S-1),  │
│      rollout_log_probs=(1,S-1), prompts=[str], labels=[str],      │
│      rewards=tensor, scores=tensor, info={...}                     │
│  )                                                                 │
└────────────┬───────────────────────────────────────────────────────┘
             │
             ▼
      generate_samples() 返回 List[Experience]
      长度 = rollout_batch_size × n_samples_per_prompt
             │
             ▼
      → 传入 Step 3: make_experience_batch() → 经验构造与训练
```

---

## Step 3：奖励计算

### 3.1 两种奖励来源

#### 方式 A：自定义奖励函数（推荐用于 GRPO）

**启动参数**：`--remote_rm_url your_reward_func.py`

**奖励计算时机**：在 Step 2 生成阶段，每生成一条 response 后**立即调用**。

**调用链**：
```
SingleTurnAgentExecutor.execute()
    → self._fetch_rewards_via_func([query], [prompt], [label])
        → asyncio.to_thread(self.reward_func, queries, prompts, labels)
```

**注意**：每次调用时 `queries`, `prompts`, `labels` 都是**长度为 1 的列表**，因为每条 response 独立计算奖励。

**奖励函数签名**：

```python
def reward_func(queries: List[str], prompts: List[str], labels: List[str], **kwargs) -> dict:
    """
    Args:
        queries: ["完整的 prompt+response 解码文本"]  ← 长度为 1
        prompts: ["原始 prompt 文本"]                ← 长度为 1
        labels:  ["标准答案"]                        ← 长度为 1（来自数据的 label_key 字段）
    Returns:
        dict: {
            "rewards": torch.tensor,  # 标量奖励，用于 advantage 计算
            "scores": torch.tensor,   # [0,1] 范围的分数，用于动态过滤
            "extra_logs": {}          # 额外日志（会发到 wandb）
        }
    """
```

**数学奖励函数示例**（`examples/python/math_reward_func.py`）：

```python
def reward_func(queries, prompts, labels, **kwargs):
    rewards = []
    for query, prompt, label in zip(queries, prompts, labels):
        response = query[len(prompt):]                    # 提取 response 部分
        pred_answer = extract_boxed_answer(response)      # 提取 \boxed{} 中的答案
        is_correct = grade_answer(pred_answer, label)     # 与标准答案比对
        rewards.append(1.0 if is_correct else 0.0)
    rewards_tensor = torch.tensor(rewards, dtype=torch.float)
    return {"rewards": rewards_tensor, "scores": rewards_tensor, "extra_logs": {"math_accuracy": rewards_tensor.mean()}}
```

#### 方式 B：奖励模型

**启动参数**：`--reward_pretrain model_path`

**奖励计算时机**：在 `make_experience()` 阶段，由 Reward Model 批量计算。

```python
# 文件：openrlhf/trainer/ppo_utils/experience_maker.py
use_reward_model = samples_list[0].rewards is None  # 自定义奖励函数已填充则跳过
if use_reward_model:
    r_refs = self.reward_model_group.async_run_method_batch(
        method_name="forward",
        sequences=sequences_list,
        attention_mask=attention_mask_list,
    )
```

按 `micro_rollout_batch_size` 分批，通过 Ray 分布式调用 Reward Model。

### 3.2 奖励 → 最终 Token 级回报的转换

**文件位置**：`openrlhf/models/utils.py`

不管用哪种方式获取原始标量奖励 `r`，最终都要经过 `compute_reward()` 函数：

```python
def compute_reward(r, kl_coef, kl, action_mask, reward_clip_range):
    # 1. 裁剪奖励
    r = r.clamp(min=reward_clip_range[0], max=reward_clip_range[1])
    # 2. KL 惩罚（每个 token 位置）
    kl_reward = -kl_coef * kl                # shape: (B, seq_len)
    # 3. 标量奖励放在最后一个 action token（EOS）位置
    eos_indices = action_mask.size(1) - 1 - action_mask.long().fliplr().argmax(dim=1, keepdim=True)
    last_reward = torch.zeros_like(kl).scatter_(dim=1, index=eos_indices, src=r.unsqueeze(1))
    # 4. 最终 reward = 每个 token 的 KL 惩罚 + EOS 位置的标量奖励
    reward = last_reward + kl_reward         # shape: (B, seq_len)
    return reward
```

**含义**：
- 每个 token 位置都有 `-kl_coef × KL[t]` 的惩罚（防止模型偏离 reference 太远）
- 标量奖励 `r` 只加在最后一个 action token 上
- `kl_coef` 设为 0 时，只有最后一个 token 有非零 reward

---

## Step 4：Advantage（优势值）计算

### 4.1 调用链

```
make_experience_batch(rollout_samples)
    → split_rollout_samples()        # 按 micro_rollout_batch_size 分批
    → make_experience(samples_list)  # 计算 logprobs, values, rewards, kl
    → compute_advantages_and_returns(experiences)  # 奖励整形 + 优势估计
```

### 4.2 `compute_advantages_and_returns()` 核心流程

**文件位置**：`openrlhf/trainer/ppo_utils/experience_maker.py`

#### Step 4.2.1：长度惩罚

```python
apply_length_penalties(experiences, args)  # DAPO 超长惩罚 / ProRL 停止惩罚
```

#### Step 4.2.2：Reward Shaping（组内归一化）

```python
# 将所有 rewards 按 n_samples_per_prompt 分组
rewards = rewards.reshape(-1, args.n_samples_per_prompt)
# 例如：rollout_batch_size=1024, n_samples_per_prompt=8
# rewards.shape = (1024, 8)

# 根据 advantage_estimator 进行组内 reward shaping
if args.advantage_estimator == "rloo":
    # RLOO: Leave-One-Out 基线
    baseline = (rewards.sum(-1, keepdim=True) - rewards) / (n_samples_per_prompt - 1)
    rewards = rewards - baseline

elif args.advantage_estimator in ["reinforce_baseline", "dr_grpo"]:
    # GRPO / REINFORCE++: 减去组内均值
    rewards = rewards - rewards.mean(-1, keepdim=True)

elif args.advantage_estimator == "group_norm":
    # 标准 GRPO: 减均值除标准差
    rewards = (rewards - rewards.mean(-1, keepdim=True)) / (rewards.std(-1, keepdim=True) + 1e-9)
```

**GRPO 示例**（`reinforce_baseline`）：

假设 prompt_0 的 8 条回复的原始奖励为 `[0, 0, 1, 0, 0, 1, 0, 0]`：
- 组内均值 = 0.25
- shaping 后：`[-0.25, -0.25, 0.75, -0.25, -0.25, 0.75, -0.25, -0.25]`
- **正确回复获得正优势（被强化），错误回复获得负优势（被抑制）**

#### Step 4.2.3：Token 级回报 & 优势

```python
for experience, reward in zip(experiences, rewards):
    # reward 已经是 token 级的 (B, seq_len)，包含了 KL 惩罚
    reward = compute_reward(reward, kl_coef, experience.kl, ...)

    if advantage_estimator == "gae":
        # GAE：需要 Critic 模型
        experience.advantages, experience.returns = self.get_advantages_and_returns(
            experience.values, reward, experience.action_mask, gamma, lambd
        )
    elif advantage_estimator in ["reinforce", "rloo", "reinforce_baseline", "group_norm", "dr_grpo"]:
        # REINFORCE 系列：不需要 Critic
        experience.returns = self.get_cumulative_returns(reward, experience.action_mask, gamma)
        experience.advantages = deepcopy(experience.returns)
```

#### Step 4.2.4：全局 Advantage 标准化

```python
# 对 GAE, reinforce, reinforce_baseline 进行全局标准化
if advantage_estimator in ["gae", "reinforce", "reinforce_baseline"]:
    advantages_vector = torch.cat([exp.advantages.flatten() for exp in experiences])
    action_masks_vector = torch.cat([exp.action_mask.flatten() for exp in experiences])
    mean = (advantages_vector * action_masks_vector).sum() / num_actions
    if not no_advantage_std_norm:
        var = ((advantages_vector - mean).pow(2) * action_masks_vector).sum() / num_actions
        rstd = var.clamp(min=1e-8).rsqrt()
    for exp in experiences:
        exp.advantages = (exp.advantages - mean) * rstd
```

### 4.3 GAE vs GRPO 对比

| 特性 | GAE (`--advantage_estimator gae`) | GRPO (`--advantage_estimator reinforce_baseline/group_norm`) |
|------|----------------------------------|--------------------------------------------------------------|
| 是否需要 Critic 模型 | 是 | 否 |
| `n_samples_per_prompt` 要求 | ≥ 1 | > 1（需要组内对比） |
| 优势计算方式 | TD error + 指数加权 | 累积折扣回报（reward 已做组内 shaping） |
| 关键参数 | `gamma`, `lambd` | `gamma`（通常设为 1.0） |

### 4.4 `get_advantages_and_returns()` — GAE 实现

```python
def get_advantages_and_returns(self, values, rewards, action_mask, gamma, lambd):
    lastgaelam = 0
    advantages_reversed = []
    for t in reversed(range(response_length)):
        nextvalues = values[:, t + 1] if t < response_length - 1 else 0.0
        delta = rewards[:, t] + gamma * nextvalues - values[:, t]
        lastgaelam = delta + gamma * lambd * lastgaelam
        advantages_reversed.append(lastgaelam)
    advantages = torch.stack(advantages_reversed[::-1], dim=1)
    returns = advantages + values
    return advantages, returns
```

### 4.5 `get_cumulative_returns()` — REINFORCE/GRPO 实现

```python
def get_cumulative_returns(self, rewards, action_mask, gamma):
    returns = torch.zeros_like(rewards)
    cumulative_return = torch.zeros(rewards.size(0), device=rewards.device)
    for t in reversed(range(response_length)):
        cumulative_return = rewards[:, t] + gamma * cumulative_return
        returns[:, t] = cumulative_return
    return returns
```

---

## 完整数据流转图

```
┌─────────────────────────────────────────────────────────────────────────┐
│  Step 1: 数据加载                                                       │
│                                                                         │
│  JSON/JSONL 文件                                                        │
│    ↓                                                                    │
│  blending_datasets() — 加载 & 混合多数据集                                │
│    ↓                                                                    │
│  PromptDataset.__init__()                                               │
│    ↓  preprocess_data() — 应用 chat_template 或 input_template           │
│    ↓  存入 self.prompts[], self.labels[]                                 │
│    ↓                                                                    │
│  DataLoader(batch_size=1)                                               │
│                                                                         │
│  每条数据 = (datasource: str, prompt: str, label: str)                   │
│  总条数 = min(--max_samples, 数据集长度)                                  │
│  参数: --prompt_data, --input_key, --label_key, --apply_chat_template   │
└────────────────────────┬────────────────────────────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────────────────────────────┐
│  Step 2: 生成采样                                                       │
│                                                                         │
│  _collect_prompt_batch()                                                │
│    ↓  从 DataLoader 逐条取出，凑够 rollout_batch_size 条 prompt           │
│    ↓                                                                    │
│  _dispatch_prompts_to_vllm()                                            │
│    ↓  每条 prompt 通过负载均衡分配给 vLLM 引擎                             │
│    ↓                                                                    │
│  LLMRayActor.generate_responses()                                       │
│    ↓  每条 prompt 生成 n_samples_per_prompt 条回复                        │
│    ↓  SingleTurnAgentExecutor.execute():                                │
│    ↓    ① tokenize prompt                                               │
│    ↓    ② vLLM generate response                                       │
│    ↓    ③ 如有自定义奖励函数，立即计算 reward                              │
│    ↓                                                                    │
│  _process_response_into_experience()                                    │
│    ↓  构造 Experience 对象（sequences, action_mask, rewards, ...）        │
│                                                                         │
│  输出: List[Experience]，长度 = rollout_batch_size × n_samples_per_prompt │
│  参数: --rollout_batch_size, --n_samples_per_prompt, --temperature       │
└────────────────────────┬────────────────────────────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────────────────────────────┐
│  Step 3: 奖励计算 & 经验构造                                              │
│                                                                         │
│  make_experience(samples_list):                                         │
│    ↓  ① Actor Model forward → action_log_probs                          │
│    ↓  ② Reference Model forward → base_action_log_probs                 │
│    ↓  ③ Critic Model forward → values（仅 GAE 需要）                     │
│    ↓  ④ Reward Model forward → rewards（仅无自定义奖励时需要）             │
│    ↓  ⑤ compute_approx_kl() → KL 散度                                   │
│    ↓                                                                    │
│  compute_reward():                                                      │
│    ↓  reward[t] = -kl_coef × KL[t] （每个 token）                        │
│    ↓  reward[EOS] += 标量奖励 r  （只在最后一个 action token）             │
│                                                                         │
│  参数: --micro_rollout_batch_size, --init_kl_coef, --reward_clip_range  │
└────────────────────────┬────────────────────────────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────────────────────────────┐
│  Step 4: Advantage 计算                                                 │
│                                                                         │
│  compute_advantages_and_returns():                                      │
│    ↓  ① apply_length_penalties()  — 长度惩罚                             │
│    ↓  ② rewards.reshape(num_prompts, n_samples_per_prompt)               │
│    ↓  ③ Reward Shaping（组内归一化）:                                      │
│    ↓     reinforce_baseline: reward -= 组内均值                           │
│    ↓     group_norm: reward = (reward - 组内均值) / 组内标准差             │
│    ↓     rloo: reward -= leave-one-out 基线                              │
│    ↓  ④ compute_reward() — 加上 KL 惩罚，得到 token 级 reward             │
│    ↓  ⑤ 计算 returns 和 advantages:                                      │
│    ↓     GAE: get_advantages_and_returns()                               │
│    ↓     GRPO: get_cumulative_returns() → advantages = returns           │
│    ↓  ⑥ 全局 advantage 标准化（可选）                                     │
│                                                                         │
│  参数: --advantage_estimator, --gamma, --lambd, --no_advantage_std_norm │
└────────────────────────┬────────────────────────────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────────────────────────────┐
│  PPO/GRPO 训练更新                                                       │
│                                                                         │
│  train_step():                                                          │
│    ↓  Experience 分发给 Actor/Critic 的各个 DP rank                       │
│    ↓  ppo_train():                                                      │
│    ↓    Actor loss = PPO clip loss（用 advantages 加权）                   │
│    ↓    Critic loss = MSE(predicted_values, returns)  （仅 GAE）          │
│    ↓    optimizer.step()                                                 │
│    ↓  broadcast_to_vllm() — 同步新权重到 vLLM 引擎                       │
│    ↓  kl_ctl.update() — 更新 KL 系数                                     │
│                                                                         │
│  参数: --train_batch_size, --micro_train_batch_size, --eps_clip,        │
│        --max_epochs, --actor_learning_rate                               │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## 关键参数对照表

### 数据相关

| 参数 | 默认值 | 含义 | 影响阶段 |
|------|--------|------|---------|
| `--prompt_data` | 无 | 数据集路径（逗号分隔多个） | Step 1 |
| `--prompt_data_probs` | None | 多数据集采样概率 | Step 1 |
| `--prompt_split` | `"train"` | 数据集 split | Step 1 |
| `--max_samples` | `1e8` | 最大样本数 | Step 1 |
| `--input_key` | `"input"` | prompt 字段名 | Step 1 |
| `--label_key` | None | 标准答案字段名 | Step 1 |
| `--apply_chat_template` | False | 是否使用 chat template | Step 1 |
| `--input_template` | None | 自定义 prompt 模板 | Step 1 |

### 生成相关

| 参数 | 默认值 | 含义 | 影响阶段 |
|------|--------|------|---------|
| `--rollout_batch_size` | 1024 | 每轮取多少条 prompt | Step 2 |
| `--n_samples_per_prompt` | 1 | 每条 prompt 生成几条回复 | Step 2, 4 |
| `--prompt_max_len` | 1024 | prompt 最大 token 长度 | Step 2 |
| `--generate_max_len` | 1024 | 生成的最大 token 长度 | Step 2 |
| `--temperature` | 1.0 | 采样温度 | Step 2 |
| `--top_p` | 1.0 | Top-p 采样 | Step 2 |
| `--vllm_num_engines` | None | vLLM 引擎数量 | Step 2 |
| `--vllm_tensor_parallel_size` | 1 | vLLM 张量并行大小 | Step 2 |

### 奖励相关

| 参数 | 默认值 | 含义 | 影响阶段 |
|------|--------|------|---------|
| `--remote_rm_url` | None | 自定义奖励函数路径（`.py` 文件） | Step 3 |
| `--reward_pretrain` | None | 奖励模型路径 | Step 3 |
| `--init_kl_coef` | 0.01 | KL 惩罚系数（设 0 则无 ref 模型） | Step 3 |
| `--reward_clip_range` | (-10, 10) | 奖励裁剪范围 | Step 3 |
| `--normalize_reward` | False | 是否归一化奖励 | Step 3 |

### 优势估计相关

| 参数 | 默认值 | 含义 | 影响阶段 |
|------|--------|------|---------|
| `--advantage_estimator` | `"gae"` | 优势估计方法 | Step 4 |
| `--gamma` | 1.0 | 折扣因子 | Step 4 |
| `--lambd` | 1.0 | GAE lambda | Step 4 |
| `--no_advantage_std_norm` | False | 是否禁用 advantage 标准差归一化 | Step 4 |

### 训练相关

| 参数 | 默认值 | 含义 | 影响阶段 |
|------|--------|------|---------|
| `--train_batch_size` | 128 | 全局训练 batch size | 训练 |
| `--micro_train_batch_size` | 4 | 每 GPU 训练 batch size | 训练 |
| `--micro_rollout_batch_size` | 8 | 经验计算 micro batch | Step 3 |
| `--max_epochs` | 1 | PPO 训练 epoch 数 | 训练 |
| `--num_episodes` | 1 | 数据集遍历轮数 | 训练 |
| `--eps_clip` | 0.2 | PPO clip 范围 | 训练 |
| `--actor_learning_rate` | 1e-6 | Actor 学习率 | 训练 |
| `--use_kl_loss` | False | 是否使用 KL loss（GRPO 风格） | 训练 |

---

## 关键文件索引

### 数据加载

| 文件 | 关键内容 |
|------|---------|
| `openrlhf/datasets/utils.py` | `blending_datasets()` — 通用数据加载函数 |
| `openrlhf/datasets/prompts_dataset.py` | `PromptDataset` — PPO prompt 数据集，`preprocess_data()` — prompt 格式化 |
| `openrlhf/datasets/sft_dataset.py` | `SFTDataset` — SFT 训练数据集 |
| `openrlhf/datasets/reward_dataset.py` | `RewardDataset` — 奖励模型 / DPO 数据集 |

### 训练流程

| 文件 | 关键内容 |
|------|---------|
| `openrlhf/cli/train_ppo_ray.py` | 训练入口，参数定义，模型初始化 |
| `openrlhf/trainer/ppo_trainer.py` | `PPOTrainer` — 训练循环，`prepare_datasets()` — 数据准备 |
| `openrlhf/trainer/ppo_utils/experience_maker.py` | `SamplesGenerator` — 生成采样，`RemoteExperienceMaker` — 经验构造 & 优势计算 |
| `openrlhf/trainer/ppo_utils/replay_buffer.py` | 经验回放缓冲区 |
| `openrlhf/trainer/ppo_utils/kl_controller.py` | 自适应 KL 控制器 |

### 奖励计算

| 文件 | 关键内容 |
|------|---------|
| `openrlhf/utils/agent.py` | `SingleTurnAgentExecutor` — 自定义奖励函数集成 |
| `openrlhf/models/utils.py` | `compute_reward()` — KL + 标量奖励合并，`compute_approx_kl()` — KL 散度 |
| `openrlhf/trainer/ppo_utils/length_penalty.py` | DAPO 超长惩罚，ProRL 停止惩罚 |
| `examples/python/math_reward_func.py` | 数学奖励函数示例 |
| `examples/python/reward_func.py` | 通用奖励函数模板 |

### 模型定义

| 文件 | 关键内容 |
|------|---------|
| `openrlhf/models/actor.py` | `Actor` — 策略模型包装 |
| `openrlhf/models/model.py` | `RewardModel` / `CriticModel` 类定义 |
| `openrlhf/models/loss.py` | 所有损失函数（PPO clip loss, DPO loss 等） |

### 分布式 & 推理

| 文件 | 关键内容 |
|------|---------|
| `openrlhf/trainer/ray/vllm_engine.py` | `LLMRayActor` — vLLM 引擎，`generate_responses()` — 生成入口 |
| `openrlhf/trainer/ray/launcher.py` | `RayActorGroup` — Ray Actor 组管理 |
| `openrlhf/utils/deepspeed/deepspeed.py` | `DeepspeedStrategy` — DeepSpeed 训练策略 |

---

## 自定义修改指南

### 修改优先级（按常见需求排序）

#### 1. 自定义奖励函数（最常见）

**无需修改框架代码**，只需编写一个 `.py` 文件：

```python
# my_reward_func.py
from typing import List
import torch

def reward_func(queries: List[str], prompts: List[str], labels: List[str], **kwargs) -> dict:
    rewards = []
    for query, prompt, label in zip(queries, prompts, labels):
        response = query[len(prompt):]  # 提取 response
        # ---- 你的奖励逻辑 ----
        reward = your_scoring_logic(response, label)
        rewards.append(reward)
    rewards_tensor = torch.tensor(rewards, dtype=torch.float)
    return {
        "rewards": rewards_tensor,
        "scores": rewards_tensor,
        "extra_logs": {"my_metric": rewards_tensor.mean()},
    }
```

启动时加 `--remote_rm_url my_reward_func.py`。

#### 2. 自定义数据格式

如果你的数据字段名不同，只需调整启动参数：

```bash
--input_key "question" \
--label_key "answer" \
--apply_chat_template
```

如果数据格式非常特殊，修改 `openrlhf/datasets/prompts_dataset.py` 的 `preprocess_data()` 函数。

#### 3. 自定义数据加载逻辑

修改 `openrlhf/datasets/utils.py` 的 `blending_datasets()` 函数。

#### 4. 修改奖励函数的调用方式

修改 `openrlhf/utils/agent.py` 的 `SingleTurnAgentExecutor`。

#### 5. 自定义优势估计或奖励整合

修改 `openrlhf/trainer/ppo_utils/experience_maker.py` 的 `compute_advantages_and_returns()` 方法。

### 常用 GRPO 训练启动命令模板

```bash
python -m openrlhf.cli.train_ppo_ray \
    --pretrain your_model_path \
    --remote_rm_url your_reward_func.py \
    --prompt_data your_dataset_path \
    --input_key "question" \
    --label_key "answer" \
    --apply_chat_template \
    --advantage_estimator reinforce_baseline \
    --n_samples_per_prompt 8 \
    --rollout_batch_size 256 \
    --train_batch_size 64 \
    --micro_train_batch_size 4 \
    --micro_rollout_batch_size 8 \
    --actor_learning_rate 1e-6 \
    --init_kl_coef 0.0 \
    --max_epochs 1 \
    --num_episodes 1 \
    --temperature 1.0 \
    --vllm_num_engines 4 \
    --vllm_tensor_parallel_size 1 \
    --actor_num_nodes 1 \
    --actor_num_gpus_per_node 4 \
    --save_path ./output \
    --save_steps 50 \
    --logging_steps 1 \
    --use_wandb your_wandb_key
```

---

> 文档生成时间：2026-02-10
> 基于 OpenRLHF 源码分析
