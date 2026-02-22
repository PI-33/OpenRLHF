# Code × Case 交叉验证矩阵 — GRPO 训练方案设计

## 一、核心思想

对于一道编程题，模型在**同一组采样**中生成 **N 条代码（code）** 和 **N 条测试用例回复（case_response）**。
每条 case_response 内含 **4 个测试用例**，因此一组共 N 条 code + 4N 条 case。

由于两者都是模型生成的，没有 ground truth，通过 **交叉执行** 构建 (N, 4N) 的 0/1 矩阵，
利用"投票"机制互相验证。

**关键设计**：每次 execute() 产出 1 条 code + 1 条 case_response（含 4 个 case），
最终 reward 是该 execute() 的 **code 奖励和 case 奖励的综合值**。
N 次 execute() 产出 N 个不同的综合 reward → 直接用于 GRPO。

---

## 二、整体流程

```
┌────────────────────────────────────────────────────────────────────────────┐
│  一道题 (problem)，N=8 次 execute() 采样                                     │
│                                                                            │
│  每次 execute():                                                            │
│    模型调用 1 → code_prompt   → 1 条 code_response                          │
│    模型调用 2 → case_prompt   → 1 条 case_response（内含 4 个 test case）     │
│                                                                            │
│  一组共产出: 8 条 code  +  8 条 case_response（共 32 个 test case）           │
│                                                                            │
│  ┌──────────────── 交叉执行 ────────────────┐                               │
│  │                                          │                               │
│  │  对每条 code × 每个 case 执行并比对输出    │                               │
│  │  → 执行矩阵 M[8, 32]                     │                               │
│  │    M[i][j] = 1 通过, 0 不通过             │                               │
│  └──────────────────────────────────────────┘                               │
│                                                                            │
│  从矩阵计算:                                                                │
│    code_reward_i  ← 矩阵第 i 行（code_i 被多少 case 验证通过）               │
│    case_reward_i  ← 矩阵第 i*4 ~ i*4+3 列（execute_i 的 4 个 case 的质量）  │
│                                                                            │
│    combined_reward_i = α * code_reward_i + β * case_reward_i               │
│                                                                            │
│  8 个不同的 combined_reward → GRPO 组内归一化 → 训练                         │
└────────────────────────────────────────────────────────────────────────────┘
```

---

## 三、执行矩阵的构建

### 3.1 生成阶段（每次 execute 的输出）

```
execute() #i:
  ├── 模型调用 1: code_prompt  → code_response_i   （一段含代码的回复）
  └── 模型调用 2: case_prompt  → case_response_i    （一段含 4 个 test case 的回复）
```

从 code_response 中提取出 1 段可执行的 Python 代码。
从 case_response 中提取出 4 组 (test_input, expected_output)。

> 提取/解析的实现细节（正则匹配等）此处略，后续实现时补充。

### 3.2 矩阵构建

N=8 次 execute 后，汇总得到:
- `codes[0..7]`：8 段 Python 代码
- `cases[0..31]`：32 组 (test_input, expected_output)

其中 `cases[i*4 .. i*4+3]` 来自 execute() #i 的 case_response。

```
执行矩阵 M[8, 32]:

            execute#0的4个case  execute#1的4个case  ...  execute#7的4个case
            j=0  j=1  j=2  j=3  j=4  j=5  j=6  j=7 ... j=28 j=29 j=30 j=31
code_0  [    1    1    0    1    1    0    1    1   ...   1    0    1    1  ]
code_1  [    1    0    0    0    1    1    1    0   ...   0    0    1    0  ]
code_2  [    1    1    1    1    1    1    1    1   ...   1    1    1    1  ]
...
code_7  [    0    0    0    0    0    0    1    0   ...   0    0    0    0  ]

M[i][j] = 1: code_i 在 case_j 上执行通过
M[i][j] = 0: code_i 在 case_j 上执行不通过（输出不匹配 / 超时 / 运行错误）
```

> **性能说明**：8×32 = 256 次代码执行，每次 ≤5 秒超时，可并行执行，
> 总耗时可控在几十秒内。

---

## 四、从矩阵计算奖励

### 4.1 Code 奖励 — 第 i 行

每条 code 的奖励由它在矩阵中**那一行**决定：code_i 通过了多少 case。

**方案 A：简单通过率**
```python
code_rewards = matrix.mean(axis=1)  # shape (N,)
# code_reward_i = code_i 通过的 case 比例
```

**方案 B：加权通过率（按 case 区分度加权）**
```python
case_pass_rate = matrix.mean(axis=0)  # shape (4N,)

# case 区分度权重：通过率在 0.5 附近的 case 区分力最强
# 全通过(1.0) 或 全不通过(0.0) 的 case 没有区分价值
case_weight = case_pass_rate * (1 - case_pass_rate) * 4  # 在 0.5 处取最大值 1.0

if case_weight.sum() > 1e-9:
    code_rewards = (matrix * case_weight[None, :]).sum(axis=1) / case_weight.sum()
else:
    code_rewards = matrix.mean(axis=1)  # 退化为简单通过率
```

### 4.2 Case 奖励 — 第 i*4 ~ i*4+3 列

每个 execute() #i 的 case_response 包含 4 个 case，对应矩阵第 `i*4` 到 `i*4+3` 列。
这 4 列各自有一个独立的 case 质量分数，**聚合为 1 个值**作为该 execute() 的 case 奖励。

核心原则：**好的 case = 有区分度（能区分好坏 code）**

**方案 A：区分度（方差）取均值**
```python
# 每列的方差：衡量该 case 的区分能力
per_case_score = matrix.var(axis=0)  # shape (4N,)
# 所有 code 都通过 → var=0（太简单）
# 所有 code 都不通过 → var=0（可能 case 错了）
# 一半通过一半不通过 → var=0.25（区分度最高）

# 聚合 execute #i 的 4 个 case 分数为 1 个值
K = 4
case_rewards = np.array([
    np.mean(per_case_score[i * K : (i + 1) * K])
    for i in range(N)
])  # shape (N,)
```

**方案 B：区分度 + 正确性联合评估后取均值**
```python
per_case_discrimination = matrix.var(axis=0)   # shape (4N,)
case_pass_rate = matrix.mean(axis=0)           # shape (4N,)

# 通过率太低的 case 可能自身有错，给予惩罚
correctness_penalty = np.where(case_pass_rate < 0.1, 0.5, 1.0)
per_case_score = per_case_discrimination * correctness_penalty  # shape (4N,)

# 聚合
K = 4
case_rewards = np.array([
    np.mean(per_case_score[i * K : (i + 1) * K])
    for i in range(N)
])  # shape (N,)
```

### 4.3 综合奖励 — 每个 execute() 的最终 reward

**核心公式：将 code_reward 和 case_reward 融合为 1 个综合值。**

两者的含义：
- `code_reward_i`：execute #i 生成的代码有多好（被其他 case 验证通过的程度）
- `case_reward_i`：execute #i 生成的测试用例有多好（能否区分其他 code 的好坏）

**融合方案 A：加权求和**
```python
alpha = 0.7  # code 权重
beta  = 0.3  # case 权重
combined_rewards = alpha * code_rewards + beta * case_rewards  # shape (N,)
```

**融合方案 B：乘积（鼓励两者都好）**
```python
combined_rewards = code_rewards * (1 + case_rewards)  # shape (N,)
# code 好 + case 好 → 最高奖励
# code 好 + case 差 → 中等奖励（code 本身有价值）
# code 差 + case 好 → 低奖励（code 通不过，再好的 case 也救不了）
# code 差 + case 差 → 最低奖励
```

**融合方案 C：分段设计**
```python
# code 奖励为主，case 奖励作为 bonus
combined_rewards = code_rewards + 0.2 * case_rewards  # shape (N,)
```

### 4.4 奖励计算示例

```
N=8, K=4, 矩阵 M[8, 32]

execute #0: code 通过率 0.875, 4 个 case 平均区分度 0.20
  → code_reward = 0.875, case_reward = 0.20
  → combined = 0.7 * 0.875 + 0.3 * 0.20 = 0.6725

execute #1: code 通过率 0.625, 4 个 case 平均区分度 0.05
  → code_reward = 0.625, case_reward = 0.05
  → combined = 0.7 * 0.625 + 0.3 * 0.05 = 0.4525

execute #2: code 通过率 1.000, 4 个 case 平均区分度 0.22
  → code_reward = 1.000, case_reward = 0.22
  → combined = 0.7 * 1.000 + 0.3 * 0.22 = 0.766

...

execute #7: code 通过率 0.312, 4 个 case 平均区分度 0.0
  → code_reward = 0.312, case_reward = 0.0
  → combined = 0.7 * 0.312 + 0.3 * 0.0 = 0.2184
```

**结果：8 个不同的 combined_reward → 直接用于 GRPO。**

### 4.5 奖励计算总结

| 对象 | 数据来源 | 含义 | 维度 |
|------|---------|------|------|
| code_reward_i | 矩阵第 i **行** | code_i 的质量（通过了多少 case） | (N,) |
| case_reward_i | 矩阵第 i\*4 ~ i\*4+3 **列**，聚合为均值 | execute_i 生成的 4 个 case 的平均区分度 | (N,) |
| combined_reward_i | α \* code + β \* case | execute_i 的综合质量 | (N,) |

**最终回填到 output 的 reward 就是 combined_reward_i，即 GRPO 使用的值。**

---

## 五、GRPO 兼容性分析

### 5.1 GRPO 的要求

GRPO 对同一道题的 N 个 response 做组内归一化：

```python
# OpenRLHF 中的实现 (experience_maker.py 第 717-736 行)
rewards = rewards.reshape(-1, n_samples_per_prompt)  # (num_problems, N)

# group_norm 归一化
advantages = (rewards - rewards.mean(-1, keepdim=True)) / (rewards.std(-1, keepdim=True) + 1e-9)
```

关键要求：**同一组内的 N 个 reward 必须有差异**，否则 std=0，advantage 全为 0，无法学习。

### 5.2 综合奖励的 GRPO — 完全兼容

```
同一道题的 8 次 execute():
  combined_rewards = [0.6725, 0.4525, 0.766, 0.59, 0.41, 0.6725, 0.2184, 0.59]

  mean = 0.5340, std = 0.168

  advantage_0 = (0.6725 - 0.5340) / 0.168 = +0.82   ← 鼓励（code 好 + case 有区分度）
  advantage_1 = (0.4525 - 0.5340) / 0.168 = -0.49   ← 轻微抑制
  advantage_2 = (0.7660 - 0.5340) / 0.168 = +1.38   ← 强烈鼓励（code 满分 + case 好）
  advantage_7 = (0.2184 - 0.5340) / 0.168 = -1.88   ← 强烈抑制（code 差 + case 无区分度）
```

**为什么 combined_reward 天然会有差异？**

1. 不同 execute() 采样到的 code 质量不同 → code_reward 不同
2. 不同 execute() 采样到的 case 质量不同 → case_reward 不同
3. 两者融合后，差异进一步放大

GRPO 正常工作。✓

### 5.3 训练效果：模型同时学会写好 code 和好 case

这个设计的优势在于，**一个综合 reward 同时激励两种能力**：

- 模型想获得高 combined_reward → 需要 **code 写得好**（通过更多 case）
  **同时** case 生成得好（有区分度，能区分好坏 code）
- 如果模型只会写好 code 但 case 很烂 → combined 中 case 部分拖后腿
- 如果模型只会生成好 case 但 code 很差 → combined 中 code 部分拖后腿
- 两者**都好**才能获得最高奖励

这意味着**不需要分阶段训练**，一次 GRPO 训练即可同时提升 code 和 case 能力。

---

## 六、逐文件修改清单

### 6.0 设计决策：复用 `--remote_rm_url reward_func.py` 机制

**核心思路**：不在框架内部新增方法，而是**复用已有的 `--remote_rm_url` 机制**，
将矩阵构建、代码执行、奖励计算**全部放在外部 `reward_func.py` 文件中**。

框架只需做两处改动：
1. `execute()` 中删除逐条 reward 计算（不再在单条级别调 reward_func）
2. `generate_responses()` 中收集 N 个 output 后，**批量**调用 reward_func

**优势**：
- 框架代码改动最小（只改 2 处）
- 所有业务逻辑（正则提取、矩阵构建、奖励公式）都在外部 `.py` 文件中，随时可改
- 完全复用框架已有的 reward_func 加载机制

**`reward_func` 的调用链（当前 vs 修改后）**：

```
当前调用链（逐条调用，每次只看 1 条数据）:

  train_ppo_ray.py --remote_rm_url reward_func.py
    → create_vllm_engines(remote_rm_url=...)           [cli/train_ppo_ray.py 第 69 行]
    → LLMRayActor.__init__(remote_rm_url=...)          [vllm_engine.py 第 42 行]
    → self.executor = SingleTurnAgentExecutor(remote_rm_url)  [vllm_engine.py 第 58 行]
    → self.reward_func = import(reward_func.py)        [agent.py 第 154~161 行]
    → execute() 内部: self.reward_func([1条], [1条], [1条])   [agent.py 第 266 行]

修改后调用链（批量调用，一次看 N 条数据）:

  前半段不变，reward_func 仍然通过 --remote_rm_url 加载到 self.executor.reward_func
    → execute() 内部: ✗ 不再调用 reward_func（删除第 255~278 行）
    → generate_responses() 中: ★ 收集 N 个 output 后，批量调用
        self.executor.reward_func(
            queries=[N条],   ← code_prompt + code_response 全文
            prompts=[N条],   ← code_prompt
            labels=[N条]     ← case_response 全文（内含 4 个 case）
        )
        → 返回 N 个 reward → 分配回各 output
```

---

共涉及 **4 个文件**，按数据流顺序排列。

---

### 修改点 1：`openrlhf/datasets/prompts_dataset.py`（已完成）

**状态**：已修改，无需再改。

**当前行为**：`preprocess_data()` 构造两个 prompt，返回 `(prompt, label)`。

| 字段 | 内容 |
|------|------|
| `prompt`（返回值1） | code_prompt，经 `apply_chat_template` 格式化的代码生成 prompt |
| `label`（返回值2） | case_prompt，经 `apply_chat_template` 格式化的测试用例生成 prompt |

**下游消费者**：`PromptDataset.__getitem__` → `(datasource, prompt, label)` → `_collect_prompt_batch` → `_dispatch_prompts_to_vllm(prompts, labels)`

> 注意：当前 case_prompt 模板要求生成 1 个 test case。如果需要 1 次回复包含 4 个 case，需要修改 case_prompt 的 user_content 部分（让模型在一次回复中生成 4 组 Test Input/Output）。这是 prompt 工程层面的调整，不涉及框架代码。

---

### 修改点 2：`openrlhf/utils/agent.py` — `SingleTurnAgentExecutor.execute()`

**文件路径**：`openrlhf/utils/agent.py`，第 163~280 行

**当前行为（第 163~280 行）**：

```
输入: prompt(str), label(str), sampling_params, max_length, hf_tokenizer, llm_engine

执行逻辑:
  1. tokenize prompt → prompt_token_ids                                [第 165 行]
  2. llm_engine.generate(prompt_token_ids) → action_token_ids          [第 177 行]
  3. observation_tokens = prompt_token_ids + action_token_ids           [第 185 行]
  4. 记录 action_ranges, rollout_log_probs                             [第 186~194 行]
  5. 构造 output dict (reward=None, scores=None)                       [第 196~211 行]
  6. 如果 label 长度 > 100: generate → case_response_text              [第 213~246 行]
  7. 存入 output["case_response"], 替换 output["label"]                [第 248~253 行]
  8. 如果有 reward_endpoints: reward_func([1条]) → 回填 reward          [第 255~278 行]

输出: output dict，包含 observation_tokens, action_ranges, rollout_log_probs, reward, ...
```

**修改后行为**：

```
输入: 不变

执行逻辑:
  1~6. 保留不变（生成 code + case）
  7. 简化：只存 output["case_response"] = case_response_text           ★ 删除 output["label"] 替换
  8. ★ 整段删除（第 255~278 行）                                       reward 不在这里算

输出: output dict:
  - observation_tokens    (保留) code_prompt + code_response 的 token ids
  - action_ranges         (保留) 标记 code_response 生成区间
  - rollout_log_probs     (保留) code_response 每个 token 的 log prob
  - truncated             (保留)
  - prompt                (保留) 原始 code_prompt 字符串
  - label                 (保留) 原始 case_prompt 字符串（不再被 case_response 覆盖）
  - reward                → None（留给 generate_responses 批量计算）
  - scores                → None
  - extra_logs            → {}
  - case_response         (保留) case_response 的完整文本
```

**具体修改位置**：

| 行号 | 操作 | 说明 |
|------|------|------|
| 第 250~253 行 | 删除 if 块 | 删除 `if case_response_text: output["label"] = case_response_text` |
| 第 255~278 行 | **整段删除** | 移除 execute 内部的 reward_func 逐条调用逻辑 |

**保留不动的部分**：
- `__init__`（第 148~161 行）：reward_func 加载逻辑 → **保留**，generate_responses 需要用
- `_fetch_rewards_via_func`（第 282~299 行）→ **保留**，备用
- `_fetch_rewards_via_http`（第 301~335 行）→ **保留**，备用

---

### 修改点 3：`openrlhf/trainer/ray/vllm_engine.py` — `LLMRayActor.generate_responses()`

**文件路径**：`openrlhf/trainer/ray/vllm_engine.py`，第 160~181 行

**当前代码（第 160~181 行）**：

```python
async def generate_responses(self, prompt, label, sampling_params,
                             max_length, hf_tokenizer, num_samples=1):
    tasks = [self.executor.execute(...) for _ in range(num_samples)]
    return await asyncio.gather(*tasks)
    # 直接返回，每个 output 中的 reward 已在 execute() 内部算好（或为 None）
```

**修改后代码**：

```python
async def generate_responses(self, prompt, label, sampling_params,
                             max_length, hf_tokenizer, num_samples=1):

    # ======== Phase 1: 并行生成 N 个 output（不变）========
    tasks = [
        self.executor.execute(
            prompt=prompt, label=label,
            sampling_params=sampling_params,
            max_length=max_length,
            hf_tokenizer=hf_tokenizer,
            llm_engine=self,
        )
        for _ in range(num_samples)
    ]
    outputs = list(await asyncio.gather(*tasks))

    # ======== Phase 2: ★ 批量调用 reward_func ========
    # 条件：executor 上存在已加载的 reward_func（通过 --remote_rm_url 加载）
    if hasattr(self.executor, 'reward_func') and self.executor.reward_func is not None:

        # --- Step 2a: 从 N 个 output 中组装 reward_func 的 3 个输入 ---
        queries = [
            hf_tokenizer.decode(o["observation_tokens"], skip_special_tokens=False)
            for o in outputs
        ]
        # queries[i] = code_prompt + code_response_i 的完整文本
        # → reward_func 内部从这里提取生成的 Python 代码

        prompts_list = [o["prompt"] for o in outputs]
        # prompts[i] = code_prompt（N 条都一样）
        # → 备用，如需从 query 中分离出 code_response 部分

        labels_list = [o.get("case_response", "") for o in outputs]
        # labels[i] = case_response_i 的完整文本（内含 4 个 test case）
        # → reward_func 内部从这里提取 4 组 (test_input, expected_output)

        # --- Step 2b: 调用 reward_func（在线程中，因为涉及 subprocess 执行代码）---
        rewards_result = await asyncio.to_thread(
            self.executor.reward_func, queries, prompts_list, labels_list
        )
        # reward_func 返回值两种格式:
        #   dict: {"rewards": [r0..r7], "scores": [..], "extra_logs": {"code_reward": [..], ...}}
        #   list/tensor: [r0, r1, ..., r7]

        # --- Step 2c: 把 N 个 reward 分配回各个 output ---
        for i, o in enumerate(outputs):
            if isinstance(rewards_result, dict):
                o["reward"] = float(rewards_result["rewards"][i])
                o["scores"] = float(
                    rewards_result.get("scores", rewards_result["rewards"])[i]
                )
                extra = rewards_result.get("extra_logs", {})
                for k, v in extra.items():
                    if hasattr(v, '__getitem__'):
                        o["extra_logs"][k] = float(v[i])
                    else:
                        o["extra_logs"][k] = float(v)
            else:
                # reward_func 直接返回 list 或 tensor
                o["reward"] = float(rewards_result[i])
                o["scores"] = float(rewards_result[i])

    return outputs
```

**变量传递完整流程图**：

```
generate_responses(prompt, label, num_samples=8)
    │
    │ Phase 1: 并行 8 次 execute()，每次产出 1 个 output dict
    │
    ├── execute() #0 → output_0 = {
    │       "observation_tokens": [token_ids...],   ← code_prompt + code_response_0
    │       "case_response": "...4个case的文本...",  ← case_response_0
    │       "prompt": "code_prompt原文",
    │       "reward": None,  ...                    ← 待填充
    │   }
    ├── execute() #1 → output_1 = { ... }
    ├── ...
    └── execute() #7 → output_7 = { ... }
    │
    │ Phase 2: 组装 reward_func 输入
    │
    │   queries[0] = decode(output_0["observation_tokens"])
    │              = "code_prompt + code_response_0 全文"     ← 从这里提取代码
    │   queries[1] = decode(output_1["observation_tokens"])
    │              = "code_prompt + code_response_1 全文"
    │   ...
    │   queries[7] = decode(output_7["observation_tokens"])
    │
    │   labels[0]  = output_0["case_response"]
    │              = "case_response_0 全文（含4个case）"       ← 从这里提取 test case
    │   labels[1]  = output_1["case_response"]
    │   ...
    │   labels[7]  = output_7["case_response"]
    │
    │ Phase 2b: 调用 reward_func
    │
    │   ┌──────────────────────────────────────────────────────┐
    │   │  reward_func(queries, prompts, labels)               │
    │   │                                                      │
    │   │  内部:                                                │
    │   │    1. 从 queries[0..7] 提取 8 段代码                  │
    │   │    2. 从 labels[0..7] 各提取 4 个 case → 32 个 case   │
    │   │    3. 构建执行矩阵 M[8, 32]                           │
    │   │    4. code_rewards = f(矩阵行)        → [8个值]       │
    │   │    5. case_rewards = g(矩阵列聚合)    → [8个值]       │
    │   │    6. combined = α*code + β*case      → [8个值]       │
    │   │                                                      │
    │   │  返回: {"rewards": [r0..r7], "extra_logs": {...}}     │
    │   └──────────────────────────────────────────────────────┘
    │
    │ Phase 2c: 分配回各 output
    │
    │   output_0["reward"] = r0    output_0["extra_logs"]["code_reward"] = c0
    │   output_1["reward"] = r1    output_1["extra_logs"]["code_reward"] = c1
    │   ...                        ...
    │   output_7["reward"] = r7    output_7["extra_logs"]["code_reward"] = c7
    │
    └── return [output_0, output_1, ..., output_7]
            │
            ↓
    _process_response_into_experience()  ← 不需要修改，接口兼容
            │
            ↓
    8 个 Experience → GRPO 组内归一化 (n_samples_per_prompt=8)
```

---

### 修改点 4：新建 `reward_func.py` — 外部奖励函数

**文件路径**：新建 `examples/scripts/reward_func.py`

**通过 `--remote_rm_url examples/scripts/reward_func.py` 传入框架**，
框架会在 `SingleTurnAgentExecutor.__init__` 中自动 import 并挂载到 `self.reward_func`。

```python
def reward_func(queries, prompts, labels):
    """
    框架调用入口，接收同一道题的 N 条生成结果，返回 N 个奖励值。

    输入:
      queries: List[str], 长度 N
        queries[i] = code_prompt + code_response_i 的完整文本
        → 从中提取生成的 Python 代码

      prompts: List[str], 长度 N
        prompts[i] = code_prompt（N 条都一样）
        → 备用

      labels: List[str], 长度 N
        labels[i] = case_response_i 的完整文本
        → 从中提取 4 组 (test_input, expected_output)

    内部逻辑:
      1. 从 queries 中提取 N 段代码             → codes[0..N-1]
      2. 从 labels 中提取 4N 组测试用例          → cases[0..4N-1]
      3. 交叉执行 codes × cases                 → matrix[N, 4N]
      4. code_rewards = f(矩阵行)               → shape (N,)
      5. case_rewards = g(矩阵列, 每 4 列聚合)   → shape (N,)
      6. combined = α * code_rewards + β * case_rewards → shape (N,)

    输出:
      dict:
        {
            "rewards": [r0, r1, ..., rN-1],          # N 个综合奖励值
            "scores":  [r0, r1, ..., rN-1],          # 同 rewards
            "extra_logs": {
                "code_reward": [c0, c1, ..., cN-1],  # N 个 code 奖励（标量）
                "case_reward": [s0, s1, ..., sN-1],  # N 个 case 奖励（标量）
            }
        }
    """
    import numpy as np

    N = len(queries)
    K = 4  # 每个 case_response 中包含的 test case 数量

    # 1. 提取代码（从 queries 中，具体正则后续实现）
    codes = [parse_code(q) for q in queries]

    # 2. 提取测试用例（从 labels 中，每条 label 提取 K 个 case）
    all_cases = []
    for label_text in labels:
        cases_from_response = parse_cases(label_text)  # → List[Tuple[str, str]], 长度 K
        all_cases.extend(cases_from_response)

    # 3. 构建执行矩阵
    matrix = build_execution_matrix(codes, all_cases)  # shape (N, 4N)

    # 4. 计算 code 奖励
    case_pass_rate = matrix.mean(axis=0)
    case_weight = case_pass_rate * (1 - case_pass_rate) * 4
    if case_weight.sum() > 1e-9:
        code_rewards = (matrix * case_weight[None, :]).sum(axis=1) / case_weight.sum()
    else:
        code_rewards = matrix.mean(axis=1)

    # 5. 计算 case 奖励
    per_case_score = matrix.var(axis=0)
    case_rewards = np.array([
        np.mean(per_case_score[i * K : (i + 1) * K])
        for i in range(N)
    ])

    # 6. 综合奖励
    alpha, beta = 0.7, 0.3
    combined = alpha * code_rewards + beta * case_rewards

    return {
        "rewards": combined.tolist(),
        "scores": combined.tolist(),
        "extra_logs": {
            "code_reward": code_rewards.tolist(),
            "case_reward": case_rewards.tolist(),
        }
    }
```

---

### 不需要修改的文件（确认）

#### `openrlhf/trainer/ppo_utils/experience_maker.py` — 不改

**`_process_response_into_experience()`（第 404~469 行）** 从 response dict 读取：

| 读取的 key | 用途 | 修改后是否兼容 |
|-----------|------|--------------|
| `response["observation_tokens"]` | → sequences | ✓ 不变 |
| `response["action_ranges"]` | → action_mask | ✓ 不变 |
| `response["rollout_log_probs"]` | → rollout_log_probs | ✓ 不变 |
| `response["reward"]` | → rewards | ✓ 从 None 变为 float（被 generate_responses 回填） |
| `response["scores"]` | → scores | ✓ 同上 |
| `response["prompt"]` | → prompts | ✓ 不变 |
| `response["label"]` | → labels | ✓ 不变（保持原始 case_prompt，不再被覆盖） |
| `response["extra_logs"]` | → info（标量转 tensor） | ✓ code_reward, case_reward 都是标量 |
| `response["truncated"]` | → info["truncated"] | ✓ 不变 |

**注意**：`extra_logs` 中只放标量值（`code_reward`, `case_reward`），
因为第 457 行 `info[key] = torch.tensor([value])` 要求 value 是标量。

#### `compute_advantages_and_returns()` — 不改

GRPO 归一化（第 717 行）：`rewards.reshape(-1, n_samples_per_prompt)`
返回 N 个 Experience，`n_samples_per_prompt = N`，完全兼容。

#### `examples/scripts/train_ppo_with_reward_fn.sh` — 配置调整

| 参数 | 当前值 | 修改 | 说明 |
|------|--------|------|------|
| `--remote_rm_url` | 旧路径 | ★ 改为新建的 reward_func.py 路径 | 指向矩阵奖励函数 |
| `--n_samples_per_prompt` | 未设置 | ★ 新增，设为 8 | 控制每题采样数 N |
| `--advantage_estimator` | 未设置 | ★ 新增，设为 `group_norm` | GRPO 归一化方式 |

---

### 修改总结表

| # | 文件 | 修改类型 | 改动量 | 说明 |
|---|------|---------|--------|------|
| 1 | `prompts_dataset.py` | 已完成 | — | 构造 code_prompt + case_prompt |
| 2 | `agent.py` execute() | **删除 ~25 行** | 小 | 删除第 250~278 行的 label 覆盖和 reward_func 逐条调用 |
| 3 | `vllm_engine.py` generate_responses() | **新增 ~30 行** | 小 | 收集 outputs → 组装输入 → 批量调 reward_func → 回填 |
| 4 | `reward_func.py` | **新建文件** | 中 | 外部奖励函数：正则提取 + 矩阵构建 + 奖励计算（全部业务逻辑在此） |
| 5 | `experience_maker.py` | **不改** | — | 接口兼容 |
| 6 | `train_ppo_with_reward_fn.sh` | 配置调整 | 小 | 改 remote_rm_url 路径，加 n_samples_per_prompt |

---

## 七、训练效果分析

### 7.1 综合 reward 的训练信号

通过 combined_reward = α * code_reward + β * case_reward，模型收到的梯度信号同时包含：

| 信号来源 | 鼓励模型学会 |
|---------|------------|
| code_reward 高 | 生成能通过更多 case 的正确代码 |
| case_reward 高 | 生成有区分力的测试用例（不会太简单也不会太离谱） |

模型在训练中被同时激励写好 code 和好 case，不需要分阶段。

### 7.2 α 和 β 的选择建议

| 配置 | 效果 |
|------|------|
| α=1.0, β=0.0 | 只看 code 质量，忽略 case（等价于只训 code） |
| α=0.7, β=0.3 | 以 code 为主，case 为辅（推荐起步配置） |
| α=0.5, β=0.5 | code 和 case 同等重要 |

建议初始用 **α=0.7, β=0.3** 起步，根据实验效果调整。

---

## 八、开放讨论点

1. **每条 case_response 包含几个 case？** 目前设计为 4 个。更多 case 增加矩阵可靠性但增加 response 长度。

2. **Code 奖励公式**：简单通过率 vs 加权通过率（按 case 区分度加权），哪个更稳定？

3. **Case 奖励公式**：方差（区分度）vs 方差+正确性惩罚 vs 基于 code 质量的相关性，哪个最好？

4. **综合奖励融合方式**：加权求和 vs 乘积 vs 分段设计，哪种激励效果最优？

5. **α/β 权重**：code 和 case 的权重比如何调优？是否需要动态调整（如训练初期偏 code，后期偏 case）？

6. **执行效率**：N=8 时矩阵 256 格，每格执行 ≤5 秒；是否需要并行优化？是否需要沙箱隔离？

7. **case_prompt 设计**：prompt 中是否需要明确要求模型"生成 4 个测试用例"？当前 case_prompt 模板只要求生成 1 个，可能需要调整。
