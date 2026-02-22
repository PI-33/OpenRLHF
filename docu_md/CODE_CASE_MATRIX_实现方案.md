# Code × Case 交叉验证矩阵 — 实现方案

> 基于 `CODE_CASE_MATRIX_方案设计.md` 的详细代码实现指南。
> 每个修改点给出：精确行号、当前代码（Before）、修改后代码（After）、输入输出对齐说明。

---

## 〇、修改清单总览

| # | 文件 | 修改类型 | 改动量 |
|---|------|---------|--------|
| 1 | `openrlhf/datasets/prompts_dataset.py` | **已完成** | — |
| 2 | `openrlhf/utils/agent.py` 第 248~278 行 | **删除代码** | 删 ~30 行 |
| 3 | `openrlhf/trainer/ray/vllm_engine.py` 第 160~181 行 | **改写方法** | 改 ~35 行 |
| 4 | `examples/scripts/reward_func.py` | **新建文件** | 新增 ~120 行 |
| 5 | `examples/scripts/train_ppo_with_reward_fn.sh` | **配置调整** | 改 3 行 |

**数据流简图**：
```
prompts_dataset.py       agent.py execute()      vllm_engine.py           reward_func.py
 ┌─────────────┐      ┌────────────────┐    ┌───────────────────┐    ┌─────────────────┐
 │preprocess_data│──→  │生成 code+case  │──→ │收集N个output      │──→ │矩阵构建+奖励计算│
 │返回(prompt,  │      │返回output dict │    │组装inputs         │    │返回N个reward    │
 │       label) │      │reward=None    │    │调用reward_func    │    │                 │
 └─────────────┘      └────────────────┘    │回填reward到output │    └─────────────────┘
                                             └───────────────────┘
```

---

## 一、修改点 1：`prompts_dataset.py`（已完成，无需修改）

**文件路径**：`openrlhf/datasets/prompts_dataset.py`

**状态**：✅ 已完成。下面仅记录其输出规格供后续修改点参考。

### 1.1 `preprocess_data()` 的输出规格

```
调用方：PromptDataset.__getitem__(idx)
返回值：(datasource: str, prompt: str, label: str)
```

| 返回字段 | 内容 | 下游消费者 |
|---------|------|-----------|
| `prompt` | code_prompt：经 `apply_chat_template` 格式化的代码生成 prompt | `_dispatch_prompts_to_vllm` → `generate_responses` → `execute` 的 `prompt` 参数 |
| `label` | case_prompt：经 `apply_chat_template` 格式化的测试用例生成 prompt | `_dispatch_prompts_to_vllm` → `generate_responses` → `execute` 的 `label` 参数 |

### 1.2 当前代码确认（第 26~78 行）

```python
# 第 26 行
def preprocess_data(data, input_template=None, input_key="input", label_key=None, apply_chat_template=None) -> str:
    if apply_chat_template:
        # ... 构造 code_chat → prompt
        prompt = apply_chat_template(code_chat, tokenize=False, add_generation_prompt=True)
        # ... 构造 case_chat → label
        label = apply_chat_template(case_chat, tokenize=False, add_generation_prompt=True)
    else:
        prompt = data[input_key]
        # ...
    return prompt, label   # ← 两个字符串
```

**输出示例**：
```
prompt = "<|im_start|>system\nYou are a helpful...<|im_start|>user\nYou need to think...<|im_start|>assistant\n"
label  = "<|im_start|>system\nYou are a helpful...<|im_start|>user\nGiven a coding task...<|im_start|>assistant\n"
```

---

## 二、修改点 2：`agent.py` — 删除 execute() 中的逐条 reward 计算

**文件路径**：`openrlhf/utils/agent.py`

### 2.1 修改位置

| 行号范围 | 操作 | 说明 |
|---------|------|------|
| 第 250~253 行 | **删除** | 删除用 case_response 覆盖 output["label"] 的逻辑 |
| 第 255~278 行 | **删除** | 删除 execute() 内部的 reward_func 逐条调用逻辑 |

### 2.2 Before — 当前代码（第 248~280 行）

```python
        # 第 248 行
        # 将 case_response 存入 output，保持 code 和 case 的配对关系
        output["case_response"] = case_response_text
        if case_response_text:
            # 用生成的 case response 替换原始 case prompt 作为 label，
            # 这样下游的 Experience.labels 和奖励函数都能直接拿到 case 回复
            output["label"] = case_response_text

        # Compute reward/score after generation.
        if self.reward_endpoints:
            try:
                query = hf_tokenizer.decode(output["observation_tokens"], skip_special_tokens=False)
                # 奖励函数接收:
                #   queries[0]  = code_prompt + code_response（完整文本）→ 从中提取生成的代码
                #   prompts[0]  = code_prompt（原始代码生成 prompt）
                #   labels[0]   = case_response（模型生成的测试用例回复）→ 从中解析测试输入/输出
                # 注意：直接用 case_response 而非 output["label"]，
                # 确保生成失败时传入空字符串（而非残留的 case_prompt 模板）
                reward_label = output["case_response"]
                if self.reward_func:
                    rewards_info_list = await self._fetch_rewards_via_func([query], [prompt], [reward_label])
                else:
                    rewards_info_list = await self._fetch_rewards_via_http([query], [prompt], [reward_label])
                rewards_info = rewards_info_list[0] if rewards_info_list else None
                if rewards_info:
                    output.update(
                        reward=rewards_info.get("rewards"),
                        scores=rewards_info.get("scores") or rewards_info.get("rewards"),
                        extra_logs=rewards_info.get("extra_logs") or {},
                    )
            except Exception as e:
                logger.info(f"[SingleTurnExecutor] Failed to fetch reward from remote RM: {e}")

        return output
```

### 2.3 After — 修改后代码（替换第 248~280 行）

```python
        # 第 248 行
        # 将 case_response 存入 output，保持 code 和 case 的配对关系
        # 注意：不再用 case_response 覆盖 output["label"]，
        #       label 保持原始 case_prompt，case_response 单独存储
        output["case_response"] = case_response_text

        # reward 不在此处计算，留给 generate_responses() 收集 N 个 output 后批量计算
        return output
```

### 2.4 execute() 修改后的完整输出规格

```python
output = {
    # ---- 原始 prompt/label ----
    "prompt":              str,    # code_prompt 原文（不变）
    "label":               str,    # case_prompt 原文（★ 不再被 case_response 覆盖）

    # ---- code 生成结果 ----
    "observation_tokens":  List[int],  # prompt_token_ids + action_token_ids（code_prompt + code_response 的拼接）
    "action_ranges":       List[Tuple[int,int]],  # [(prompt_len, prompt_len+action_len)]
    "rollout_log_probs":   List[float] | None,    # 每个 token 的 log prob

    # ---- case 生成结果 ----
    "case_response":       str,    # case_response 完整文本（内含 4 个 test case）

    # ---- 状态标记 ----
    "truncated":           bool,   # code 生成是否因长度截断

    # ---- reward 相关（全部为 None，由 generate_responses 批量填充）----
    "reward":              None,
    "scores":              None,
    "extra_logs":          {},
}
```

### 2.5 保留不动的代码

| 行号范围 | 内容 | 保留原因 |
|---------|------|---------|
| 第 148~161 行 | `__init__` 中 reward_func 加载逻辑 | generate_responses 需要通过 `self.executor.reward_func` 调用 |
| 第 163~246 行 | execute() 中生成 code + case 的逻辑 | 功能不变 |
| 第 282~335 行 | `_fetch_rewards_via_func` 和 `_fetch_rewards_via_http` | 保留备用（当前不调用，但不删除以免影响其他使用场景） |

---

## 三、修改点 3：`vllm_engine.py` — 改写 `generate_responses()`

**文件路径**：`openrlhf/trainer/ray/vllm_engine.py`

### 3.1 修改位置

| 行号范围 | 操作 |
|---------|------|
| 第 160~181 行 | 整个 `generate_responses` 方法改写 |

### 3.2 Before — 当前代码（第 160~181 行）

```python
    async def generate_responses(
        self,
        prompt: str,
        label: str,
        sampling_params,
        max_length: int,
        hf_tokenizer,
        num_samples: int = 1,
    ):
        """Generate N samples for a single prompt."""
        tasks = [
            self.executor.execute(
                prompt=prompt,
                label=label,
                sampling_params=sampling_params,
                max_length=max_length,
                hf_tokenizer=hf_tokenizer,
                llm_engine=self,
            )
            for _ in range(num_samples)
        ]
        return await asyncio.gather(*tasks)
```

### 3.3 After — 修改后代码（替换第 160~181 行）

```python
    async def generate_responses(
        self,
        prompt: str,
        label: str,
        sampling_params,
        max_length: int,
        hf_tokenizer,
        num_samples: int = 1,
    ):
        """Generate N samples for a single prompt, then batch-compute rewards."""

        # ======== Phase 1: 并行生成 N 个 output（与原逻辑相同）========
        tasks = [
            self.executor.execute(
                prompt=prompt,
                label=label,
                sampling_params=sampling_params,
                max_length=max_length,
                hf_tokenizer=hf_tokenizer,
                llm_engine=self,
            )
            for _ in range(num_samples)
        ]
        outputs = list(await asyncio.gather(*tasks))
        # outputs: List[dict], 长度 = num_samples
        # 每个 dict 的 reward=None, scores=None（execute 不再计算 reward）

        # ======== Phase 2: 批量调用 reward_func 计算矩阵奖励 ========
        if (
            hasattr(self.executor, "reward_func")
            and self.executor.reward_func is not None
            and num_samples > 0
        ):
            # Step 2a: 从 N 个 output 中组装 reward_func 的 3 个输入参数
            queries = [
                hf_tokenizer.decode(o["observation_tokens"], skip_special_tokens=False)
                for o in outputs
            ]
            # queries[i] = "code_prompt + code_response_i" 的完整解码文本
            # → reward_func 内部将从 queries[i] 中正则提取代码

            prompts_list = [o["prompt"] for o in outputs]
            # prompts_list[i] = code_prompt 原文（N 条都一样）
            # → reward_func 可用来从 query 中分离出 code_response 部分

            labels_list = [o.get("case_response", "") for o in outputs]
            # labels_list[i] = case_response_i 完整文本（含 4 个 test case）
            # → reward_func 内部将从 labels_list[i] 中正则提取 4 组 (input, output)

            # Step 2b: 在线程中调用 reward_func（涉及 subprocess 执行代码，CPU 密集型）
            try:
                rewards_result = await asyncio.to_thread(
                    self.executor.reward_func, queries, prompts_list, labels_list
                )
            except Exception as e:
                from openrlhf.utils.logging_utils import init_logger
                logger = init_logger(__name__)
                logger.warning(f"[generate_responses] reward_func failed: {e}")
                rewards_result = None

            # Step 2c: 把 N 个 reward 分配回各个 output
            if rewards_result is not None:
                for i, o in enumerate(outputs):
                    if isinstance(rewards_result, dict):
                        # reward_func 返回 dict 格式
                        o["reward"] = float(rewards_result["rewards"][i])
                        o["scores"] = float(
                            rewards_result.get("scores", rewards_result["rewards"])[i]
                        )
                        extra = rewards_result.get("extra_logs", {})
                        for k, v in extra.items():
                            if hasattr(v, "__getitem__"):
                                o["extra_logs"][k] = float(v[i])
                            else:
                                o["extra_logs"][k] = float(v)
                    else:
                        # reward_func 直接返回 list 或 tensor
                        o["reward"] = float(rewards_result[i])
                        o["scores"] = float(rewards_result[i])

        return outputs
```

### 3.4 输入输出对齐说明

#### generate_responses 的调用方

```python
# experience_maker.py 第 392~398 行（不改）
ref = llm_engine.generate_responses.remote(
    prompt=prompt,              # str: code_prompt
    label=label,                # str: case_prompt
    sampling_params=sampling_params,
    max_length=truncate_length,
    hf_tokenizer=self.tokenizer,
    num_samples=self.args.n_samples_per_prompt,  # N=8
)
```

**参数签名不变**，调用方完全不需要修改。

#### generate_responses 的输入

| 参数 | 类型 | 来源 | 说明 |
|------|------|------|------|
| `prompt` | `str` | `prompts_dataset.preprocess_data()` 返回的第 1 个值 | code_prompt，经 chat_template 格式化 |
| `label` | `str` | `prompts_dataset.preprocess_data()` 返回的第 2 个值 | case_prompt，经 chat_template 格式化 |
| `sampling_params` | `SamplingParams` | `_dispatch_prompts_to_vllm` 构造 | temperature, top_p, max_tokens 等 |
| `max_length` | `int` | `prompt_max_len + max_new_tokens` | 总长度限制 |
| `hf_tokenizer` | tokenizer | `self.tokenizer` | HuggingFace tokenizer |
| `num_samples` | `int` | `args.n_samples_per_prompt` | N=8 |

#### generate_responses 的输出

```
返回值: List[dict], 长度 = num_samples (N=8)
```

修改前后的 dict 结构对比：

| key | 修改前 | 修改后 | 说明 |
|-----|--------|--------|------|
| `observation_tokens` | `List[int]` | `List[int]` | 不变 |
| `action_ranges` | `List[Tuple]` | `List[Tuple]` | 不变 |
| `rollout_log_probs` | `List[float]│None` | `List[float]│None` | 不变 |
| `truncated` | `bool` | `bool` | 不变 |
| `prompt` | `str` | `str` | 不变 |
| `label` | `str`（可能被覆盖为 case_response） | `str`（始终为 case_prompt 原文） | ★ 变化：不再被覆盖 |
| `case_response` | `str` | `str` | 不变 |
| `reward` | `float│None`（execute 内算） | `float│None`（generate_responses 批量算） | ★ 变化：计算位置变了 |
| `scores` | `float│None` | `float│None` | 同上 |
| `extra_logs` | `dict` | `dict`（含 `code_reward`, `case_reward`） | ★ 变化：内容更丰富 |

#### generate_responses 输出的下游消费者

```python
# experience_maker.py 第 404 行（不改）
def _process_response_into_experience(self, response, **generate_kwargs) -> Experience:
    # 读取 response["observation_tokens"] → sequences
    # 读取 response["action_ranges"]      → action_mask
    # 读取 response["rollout_log_probs"]   → rollout_log_probs
    # 读取 response["reward"]              → rewards        ← float（已被回填）
    # 读取 response["scores"]              → scores         ← float（已被回填）
    # 读取 response["prompt"]              → prompts
    # 读取 response["label"]               → labels         ← case_prompt 原文
    # 读取 response["extra_logs"]          → info           ← 标量值
    # 读取 response["truncated"]           → info["truncated"]
```

**所有字段类型兼容，不需要修改 experience_maker.py。**

### 3.5 Phase 2 内部变量传递详解

```
Phase 2 变量构造过程（以 N=8 为例）:

   outputs = [output_0, output_1, ..., output_7]
       │
       │  Step 2a: 组装 reward_func 的 3 个输入
       │
       ├─ queries: List[str], 长度 8
       │     queries[i] = hf_tokenizer.decode(outputs[i]["observation_tokens"])
       │                = "code_prompt全文 + code_response_i全文"
       │     示例: "<|im_start|>system\n...<|im_start|>assistant\ndef solve():\n    ..."
       │
       ├─ prompts_list: List[str], 长度 8
       │     prompts_list[i] = outputs[i]["prompt"]
       │                     = "code_prompt全文"（8 条都一样）
       │     示例: "<|im_start|>system\n...<|im_start|>assistant\n"
       │
       ├─ labels_list: List[str], 长度 8
       │     labels_list[i] = outputs[i]["case_response"]
       │                    = "case_response_i全文"（含 4 个 test case）
       │     示例: "Let me think...\n**Test Input:**\n```5\n1 2 3...```\n**Test Output:**\n```10```\n..."
       │
       │  Step 2b: 调用 reward_func
       │
       │  rewards_result = reward_func(queries, prompts_list, labels_list)
       │  → 返回 dict:
       │    {
       │      "rewards": [0.6725, 0.4525, 0.766, 0.59, 0.41, 0.6725, 0.2184, 0.59],
       │      "scores":  [0.6725, 0.4525, 0.766, 0.59, 0.41, 0.6725, 0.2184, 0.59],
       │      "extra_logs": {
       │          "code_reward": [0.875, 0.625, 1.0, 0.75, 0.5, 0.875, 0.312, 0.75],
       │          "case_reward": [0.20, 0.05, 0.22, 0.15, 0.08, 0.20, 0.0, 0.15],
       │      }
       │    }
       │
       │  Step 2c: 回填
       │
       │  outputs[0]["reward"]    = 0.6725
       │  outputs[0]["scores"]    = 0.6725
       │  outputs[0]["extra_logs"]["code_reward"] = 0.875
       │  outputs[0]["extra_logs"]["case_reward"] = 0.20
       │
       │  outputs[1]["reward"]    = 0.4525
       │  ...
       │  outputs[7]["reward"]    = 0.59
       │
       └─ return outputs
```

### 3.6 reward_func 的返回值格式要求

`generate_responses` 支持两种返回格式：

**格式 A：dict（推荐，含详细信息）**
```python
{
    "rewards": List[float],      # 长度 N，必需
    "scores": List[float],       # 长度 N，可选（缺省 = rewards）
    "extra_logs": {              # 可选
        "code_reward": List[float],   # 长度 N，每个值必须是标量
        "case_reward": List[float],   # 长度 N，每个值必须是标量
    }
}
```

**格式 B：list/tensor（简单模式）**
```python
[r0, r1, r2, ..., r7]  # 长度 N，每个值是 float
```

**注意**：`extra_logs` 中的每个值必须是**标量** float，不能是 list/array，
因为 `experience_maker.py` 第 457 行会执行 `info[key] = torch.tensor([value])`，要求 value 是标量。

---

## 四、修改点 4：新建 `reward_func.py` — 外部奖励函数

**文件路径**：`examples/scripts/reward_func.py`（新建）

**加载方式**：通过训练脚本的 `--remote_rm_url examples/scripts/reward_func.py` 传入

**加载链路**：
```
train_ppo_ray.py --remote_rm_url examples/scripts/reward_func.py
  → create_vllm_engines(remote_rm_url=...)               # vllm_engine.py 第 198 行
  → LLMRayActor.__init__(remote_rm_url=...)               # vllm_engine.py 第 42 行
  → self.executor = SingleTurnAgentExecutor(remote_rm_url) # vllm_engine.py 第 58 行
  → self.reward_func = importlib(reward_func.py).reward_func  # agent.py 第 154~161 行
```

### 4.1 函数签名

```python
def reward_func(queries: List[str], prompts: List[str], labels: List[str]) -> dict
```

### 4.2 输入参数对齐

| 参数 | 来源（generate_responses 中的构造） | 内容 | 长度 |
|------|-----------------------------------|------|------|
| `queries[i]` | `hf_tokenizer.decode(outputs[i]["observation_tokens"])` | code_prompt + code_response_i 的完整解码文本 | N |
| `prompts[i]` | `outputs[i]["prompt"]` | code_prompt 原文（N 条都一样） | N |
| `labels[i]` | `outputs[i]["case_response"]` | case_response_i 完整文本（含 4 个 test case） | N |

### 4.3 输出格式

```python
{
    "rewards": List[float],    # 长度 N，combined_reward_i = α*code_reward_i + β*case_reward_i
    "scores": List[float],     # 长度 N，同 rewards
    "extra_logs": {
        "code_reward": List[float],  # 长度 N，每条 code 的通过率奖励
        "case_reward": List[float],  # 长度 N，每组 case 的区分度奖励
    }
}
```

### 4.4 完整实现代码

```python
"""
Cross-verification matrix reward function.

调用方：vllm_engine.py 中 generate_responses() 的 Phase 2
加载方式：--remote_rm_url examples/scripts/reward_func.py

输入：同一道题的 N 次 execute() 的 code+case 生成结果
输出：N 个综合奖励值（code_reward + case_reward 加权），用于 GRPO
"""
import re
import subprocess
import tempfile
import os
import numpy as np
from typing import List, Tuple


# ==================== 配置 ====================
K = 4             # 每条 case_response 中包含的 test case 数量
ALPHA = 0.7       # code 奖励权重
BETA = 0.3        # case 奖励权重
TIMEOUT = 5       # 单次代码执行超时（秒）


# ==================== 提取函数 ====================

def parse_code(query: str) -> str:
    """
    从 query（code_prompt + code_response 全文）中提取 Python 代码。

    输入: query = "<|im_start|>system\n...<|im_start|>assistant\n<think>...</think>\n```python\ndef solve():...\n```"
    输出: 可执行的 Python 代码字符串

    提取策略:
      1. 优先找最后一个 ```python ... ``` 代码块
      2. 如果找不到，找最后一个 ``` ... ``` 代码块
      3. 都找不到返回空字符串（该 code 在矩阵中全为 0）
    """
    # 策略 1: ```python ... ```
    pattern = r"```python\s*\n(.*?)```"
    matches = re.findall(pattern, query, re.DOTALL)
    if matches:
        return matches[-1].strip()

    # 策略 2: ``` ... ```
    pattern = r"```\s*\n(.*?)```"
    matches = re.findall(pattern, query, re.DOTALL)
    if matches:
        return matches[-1].strip()

    return ""


def parse_cases(label: str) -> List[Tuple[str, str]]:
    """
    从 case_response 全文中提取 K 个 (test_input, test_output) 对。

    输入: label = "Let me think...\n**Test Input:**\n```\n5\n1 2 3 4 5\n```\n\n**Test Output:**\n```\n15\n```\n..."
    输出: [(test_input_str, expected_output_str), ...], 长度 ≤ K

    提取策略:
      找所有 **Test Input:** ```...```  和  **Test Output:** ```...``` 的配对
    """
    input_pattern = r"\*\*Test Input:\*\*\s*\n```\s*\n?(.*?)```"
    output_pattern = r"\*\*Test Output:\*\*\s*\n```\s*\n?(.*?)```"

    inputs = re.findall(input_pattern, label, re.DOTALL)
    outputs = re.findall(output_pattern, label, re.DOTALL)

    cases = []
    for inp, out in zip(inputs, outputs):
        cases.append((inp.strip(), out.strip()))

    # 如果提取不足 K 个，补充空 case（矩阵中对应列全为 0）
    while len(cases) < K:
        cases.append(("", ""))

    # 只取前 K 个
    return cases[:K]


# ==================== 执行矩阵 ====================

def run_code_with_input(code: str, test_input: str) -> str:
    """
    在子进程中执行代码，传入 test_input 作为 stdin，返回 stdout。

    输入: code = "n = int(input())\nprint(n*2)", test_input = "5"
    输出: "10" 或 "" (超时/错误)
    """
    if not code or not test_input:
        return ""

    try:
        with tempfile.NamedTemporaryFile(mode='w', suffix='.py', delete=False) as f:
            f.write(code)
            f.flush()
            tmp_path = f.name

        result = subprocess.run(
            ["python3", tmp_path],
            input=test_input,
            capture_output=True,
            text=True,
            timeout=TIMEOUT,
        )
        os.unlink(tmp_path)
        return result.stdout.strip()
    except subprocess.TimeoutExpired:
        try:
            os.unlink(tmp_path)
        except:
            pass
        return ""
    except Exception:
        try:
            os.unlink(tmp_path)
        except:
            pass
        return ""


def build_execution_matrix(codes: List[str], all_cases: List[Tuple[str, str]]) -> np.ndarray:
    """
    构建 (N, 4N) 的执行矩阵。

    输入:
      codes: List[str], 长度 N — 提取的 Python 代码
      all_cases: List[Tuple[str, str]], 长度 4N — 所有 (test_input, expected_output)

    输出:
      matrix: np.ndarray, shape (N, 4N)
      matrix[i][j] = 1 表示 codes[i] 在 all_cases[j] 上执行通过
      matrix[i][j] = 0 表示执行不通过
    """
    N = len(codes)
    total_cases = len(all_cases)
    matrix = np.zeros((N, total_cases), dtype=np.float64)

    for i, code in enumerate(codes):
        if not code:
            continue
        for j, (test_input, expected_output) in enumerate(all_cases):
            if not test_input or not expected_output:
                continue
            actual_output = run_code_with_input(code, test_input)
            if actual_output == expected_output:
                matrix[i][j] = 1.0

    return matrix


# ==================== 奖励计算 ====================

def compute_code_rewards(matrix: np.ndarray) -> np.ndarray:
    """
    根据矩阵行计算每条 code 的奖励（加权通过率方案）。

    输入: matrix shape (N, 4N)
    输出: code_rewards shape (N,)
    """
    case_pass_rate = matrix.mean(axis=0)  # shape (4N,)
    case_weight = case_pass_rate * (1 - case_pass_rate) * 4

    if case_weight.sum() > 1e-9:
        code_rewards = (matrix * case_weight[None, :]).sum(axis=1) / case_weight.sum()
    else:
        code_rewards = matrix.mean(axis=1)

    return code_rewards


def compute_case_rewards(matrix: np.ndarray, N: int) -> np.ndarray:
    """
    根据矩阵列（每 K 列聚合）计算每组 case 的奖励（区分度/方差方案）。

    输入: matrix shape (N, 4N), N
    输出: case_rewards shape (N,)
    """
    per_case_score = matrix.var(axis=0)  # shape (4N,)

    case_rewards = np.array([
        np.mean(per_case_score[i * K : (i + 1) * K])
        for i in range(N)
    ])

    return case_rewards


# ==================== 主入口 ====================

def reward_func(queries: list, prompts: list, labels: list) -> dict:
    """
    框架调用入口。

    输入:
      queries: List[str], 长度 N
        queries[i] = code_prompt + code_response_i 的完整文本
      prompts: List[str], 长度 N
        prompts[i] = code_prompt（N 条都一样）
      labels: List[str], 长度 N
        labels[i] = case_response_i 的完整文本（含 K=4 个 test case）

    输出:
      dict:
        "rewards":    List[float], 长度 N — combined_reward
        "scores":     List[float], 长度 N — 同 rewards
        "extra_logs": dict — 含 code_reward 和 case_reward（各长度 N）
    """
    N = len(queries)

    # 1. 提取代码
    codes = [parse_code(q) for q in queries]

    # 2. 提取测试用例
    all_cases = []
    for label_text in labels:
        cases_from_response = parse_cases(label_text)
        all_cases.extend(cases_from_response)

    # 3. 构建执行矩阵
    matrix = build_execution_matrix(codes, all_cases)  # shape (N, K*N)

    # 4. 计算 code 奖励
    code_rewards = compute_code_rewards(matrix)

    # 5. 计算 case 奖励
    case_rewards = compute_case_rewards(matrix, N)

    # 6. 综合奖励
    combined = ALPHA * code_rewards + BETA * case_rewards

    return {
        "rewards": combined.tolist(),
        "scores": combined.tolist(),
        "extra_logs": {
            "code_reward": code_rewards.tolist(),
            "case_reward": case_rewards.tolist(),
        }
    }
```

### 4.5 reward_func 内部数据流

```
reward_func(queries=[8条], prompts=[8条], labels=[8条])
    │
    │  Step 1: parse_code(queries[i])
    │    输入: "...<|im_start|>assistant\n```python\ndef solve():\n    n=int(input())\n    ...\n```"
    │    输出: "def solve():\n    n=int(input())\n    ..."
    │    → codes: List[str], 长度 8
    │
    │  Step 2: parse_cases(labels[i])
    │    输入: "...thinking...\n**Test Input:**\n```\n5\n1 2 3 4 5\n```\n**Test Output:**\n```\n15\n```\n..."
    │    输出: [("5\n1 2 3 4 5", "15"), ("3\n1 2 3", "6"), ...]
    │    → all_cases: List[Tuple[str,str]], 长度 32 (= 8 × 4)
    │       其中 all_cases[0:4] 来自 labels[0]
    │            all_cases[4:8] 来自 labels[1]
    │            ...
    │            all_cases[28:32] 来自 labels[7]
    │
    │  Step 3: build_execution_matrix(codes, all_cases)
    │    对每个 (code_i, case_j) 执行代码并比对输出
    │    → matrix: np.ndarray, shape (8, 32), 值为 0 或 1
    │
    │  Step 4: compute_code_rewards(matrix)
    │    code_rewards[i] = matrix[i,:] 的加权通过率
    │    → code_rewards: shape (8,)
    │
    │  Step 5: compute_case_rewards(matrix, 8)
    │    case_rewards[i] = mean(matrix[:, i*4:(i+1)*4].var(axis=0))
    │    → case_rewards: shape (8,)
    │
    │  Step 6: combined = 0.7 * code_rewards + 0.3 * case_rewards
    │    → combined: shape (8,)
    │
    └─ return {"rewards": [8个float], "scores": [8个float],
               "extra_logs": {"code_reward": [8个float], "case_reward": [8个float]}}
```

---

## 五、修改点 5：`train_ppo_with_reward_fn.sh` — 训练脚本配置

**文件路径**：`examples/scripts/train_ppo_with_reward_fn.sh`

### 5.1 Before — 当前配置（关键行）

```bash
# 第 25 行
   --remote_rm_url /openrlhf/examples/python/reward_func.py \
# （无 n_samples_per_prompt 参数）
# （无 advantage_estimator 参数）
```

### 5.2 After — 修改后配置

```bash
# 第 25 行：改路径，指向新建的矩阵奖励函数
   --remote_rm_url /openrlhf/examples/scripts/reward_func.py \

# 在第 48 行 --apply_chat_template 之前新增两行:
   --n_samples_per_prompt 8 \
   --advantage_estimator group_norm \
```

### 5.3 参数说明

| 参数 | 修改前 | 修改后 | 说明 |
|------|--------|--------|------|
| `--remote_rm_url` | `/openrlhf/examples/python/reward_func.py` | `/openrlhf/examples/scripts/reward_func.py` | 指向新建的矩阵奖励函数 |
| `--n_samples_per_prompt` | 未设置（默认 1） | `8` | 控制每道题采样 N=8 次，构建 8×32 矩阵 |
| `--advantage_estimator` | 未设置 | `group_norm` | GRPO 组内归一化方式 |

### 5.4 参数如何传递到矩阵计算

```
--n_samples_per_prompt 8
  → args.n_samples_per_prompt = 8
  → _dispatch_prompts_to_vllm 第 398 行:
      num_samples=self.args.n_samples_per_prompt  # = 8
  → generate_responses(num_samples=8)
      → 并行调用 execute() 8 次
      → 得到 8 个 output
      → reward_func(queries=[8条], prompts=[8条], labels=[8条])
      → 矩阵 shape = (8, 32)

--advantage_estimator group_norm
  → compute_advantages_and_returns 第 735 行:
      rewards = (rewards - rewards.mean(-1, keepdim=True)) / (rewards.std(-1, keepdim=True) + 1e-9)
      # rewards shape = (num_problems, 8)
      # 8 个 combined_reward 做组内归一化 → 8 个不同的 advantage → GRPO 正常训练
```

---

## 六、不需要修改的文件

### 6.1 `experience_maker.py` — 不改

#### `_process_response_into_experience`（第 404~469 行）

逐字段兼容性验证：

```python
# 第 409 行
tokenized_observation = response["observation_tokens"].copy()
# ↑ output["observation_tokens"] = List[int]，类型不变 ✓

# 第 410 行
tokenized_ranges = response["action_ranges"]
# ↑ output["action_ranges"] = [(start, end)]，类型不变 ✓

# 第 411 行
reward_val = response.get("reward", None)
# ↑ 修改前: float（execute 内算）或 None
#   修改后: float（generate_responses 回填）或 None
#   类型兼容 ✓

# 第 412 行
score_val = response.get("scores", None)
# ↑ 同 reward_val ✓

# 第 427 行
if response["rollout_log_probs"] is not None:
# ↑ 不变 ✓

# 第 453~457 行
extra_logs = response.get("extra_logs", {})
for key, value in extra_logs.items():
    if isinstance(value, torch.Tensor):
        value = value.flatten()[0].item()
    info[key] = torch.tensor([value])
# ↑ extra_logs 中 code_reward=0.875, case_reward=0.20（标量 float）
#   torch.tensor([0.875]) → 正常 ✓

# 第 464 行
prompts=[response["prompt"]],
# ↑ output["prompt"] = code_prompt 字符串，不变 ✓

# 第 465 行
labels=[response["label"]],
# ↑ 修改前: 可能是 case_response（被覆盖后）
#   修改后: case_prompt 原文（不再被覆盖）
#   类型兼容 ✓（都是 str）
```

#### `compute_advantages_and_returns`（第 690~738 行）

```python
# 第 717 行
rewards = rewards.reshape(-1, args.n_samples_per_prompt)  # (num_problems, 8)
# ↑ n_samples_per_prompt=8，每道题 8 个 Experience，完全兼容 ✓

# 第 735~736 行
elif args.advantage_estimator == "group_norm":
    rewards = (rewards - rewards.mean(-1, keepdim=True)) / (rewards.std(-1, keepdim=True) + 1e-9)
# ↑ 8 个不同的 combined_reward → std > 0 → GRPO 正常工作 ✓
```

---

## 七、端到端数据流追踪

一道题从数据加载到 GRPO 训练的完整路径：

```
Step 1: prompts_dataset.py preprocess_data()
  输入: data = {"question": "给定n个数求和...", "example_input": ["3\n1 2 3"], "example_output": ["6"]}
  输出: prompt = "<|im_start|>system\n...<|im_start|>assistant\n"    (code_prompt)
        label  = "<|im_start|>system\n...<|im_start|>assistant\n"    (case_prompt)

Step 2: experience_maker.py _dispatch_prompts_to_vllm()
  输入: prompts=["code_prompt_0", ...], labels=["case_prompt_0", ...]
  调用: llm_engine.generate_responses.remote(
            prompt="code_prompt_0", label="case_prompt_0",
            num_samples=8, ...)

Step 3: vllm_engine.py generate_responses()
  │
  ├── Phase 1: 并行 8 次 executor.execute()
  │     输入: prompt="code_prompt_0", label="case_prompt_0"
  │     │
  │     ├── execute #0:
  │     │     模型调用 1 → code_response_0 (观察 tokens + action tokens)
  │     │     模型调用 2 → case_response_0 ("**Test Input:**\n```5\n1 2 3 4 5```\n...")
  │     │     → output_0 = {observation_tokens, case_response, reward=None, ...}
  │     │
  │     ├── execute #1 → output_1
  │     ├── ...
  │     └── execute #7 → output_7
  │
  ├── Phase 2: 批量调用 reward_func
  │     queries[i]  = decode(output_i["observation_tokens"])  — "code_prompt + code_response_i"
  │     labels[i]   = output_i["case_response"]               — "case_response_i（含 4 个 case）"
  │     │
  │     reward_func(queries, prompts, labels):
  │       codes = [parse_code(q) for q in queries]           — 8 段代码
  │       all_cases = flatten([parse_cases(l) for l in labels])  — 32 组 (input, output)
  │       matrix = build_execution_matrix(codes, all_cases)   — shape (8, 32)
  │       code_rewards = compute_code_rewards(matrix)          — shape (8,)
  │       case_rewards = compute_case_rewards(matrix, 8)       — shape (8,)
  │       combined = 0.7 * code_rewards + 0.3 * case_rewards   — shape (8,)
  │       → return {"rewards": [8个值], "extra_logs": {...}}
  │
  ├── Phase 2c: 回填
  │     output_0["reward"] = combined[0]
  │     output_0["extra_logs"]["code_reward"] = code_rewards[0]
  │     ...
  │     output_7["reward"] = combined[7]
  │
  └── return [output_0, ..., output_7]

Step 4: experience_maker.py _process_response_into_experience()
  对每个 output_i:
    sequences      ← output_i["observation_tokens"]    # prompt + code_response tokens
    action_mask    ← output_i["action_ranges"]
    rewards        ← output_i["reward"]                 # combined_reward_i (float)
    scores         ← output_i["scores"]
    prompts        ← output_i["prompt"]                 # code_prompt
    labels         ← output_i["label"]                  # case_prompt
    info["code_reward"] ← output_i["extra_logs"]["code_reward"]
    info["case_reward"] ← output_i["extra_logs"]["case_reward"]
  → Experience 对象

Step 5: experience_maker.py compute_advantages_and_returns()
  输入: 8 个 Experience（来自同一道题）
  rewards = tensor([0.6725, 0.4525, 0.766, 0.59, 0.41, 0.6725, 0.2184, 0.59])
  rewards.reshape(-1, 8)  → shape (1, 8)
  group_norm: advantages = (rewards - mean) / (std + 1e-9)
  → 8 个不同的 advantage 值 → PPO/GRPO 优化
```

---

## 八、实现顺序建议

| 步骤 | 任务 | 依赖 | 可验证方式 |
|------|------|------|-----------|
| 1 | 修改 `agent.py`（删除第 250~278 行） | 无 | 单元测试：execute() 返回 reward=None |
| 2 | 修改 `vllm_engine.py`（改写 generate_responses） | 步骤 1 | 单元测试：mock reward_func，验证回填 |
| 3 | 新建 `reward_func.py` | 无（可独立开发） | 独立测试：构造 queries/labels 输入，验证矩阵和奖励计算 |
| 4 | 修改 `train_ppo_with_reward_fn.sh` | 步骤 1~3 | 端到端运行 |

---

## 九、注意事项

### 9.1 `extra_logs` 只能放标量

`experience_maker.py` 第 457 行：
```python
info[key] = torch.tensor([value])  # value 必须是标量
```
因此 `reward_func` 返回的 `extra_logs` 中，每个 key 对应的 list 的每个元素必须是 float 标量。
**不要**在 extra_logs 中放 matrix_row 之类的 list。

### 9.2 `output["label"]` 不再被覆盖

修改前：`output["label"]` 在 case_response 生成后被替换为 case_response 文本。
修改后：`output["label"]` 始终保持 case_prompt 原文。

这意味着下游 `Experience.labels` 中存储的是 case_prompt（而非 case_response）。
如果有其他地方依赖 `Experience.labels` 是 case_response，需要确认。

### 9.3 代码执行安全

`reward_func.py` 中的 `run_code_with_input` 使用 `subprocess.run` 执行用户代码。
生产环境建议：
- 使用沙箱（如 Docker、nsjail）
- 限制内存使用
- 限制网络访问
- 限制文件系统访问

### 9.4 执行效率

N=8, K=4 时矩阵 8×32 = 256 次代码执行，每次超时 5 秒。
当前实现是串行的 for 循环，最坏 1280 秒。

**优化建议**：使用 `concurrent.futures.ThreadPoolExecutor` 或 `ProcessPoolExecutor` 并行执行：
```python
from concurrent.futures import ThreadPoolExecutor

def build_execution_matrix(codes, all_cases):
    N = len(codes)
    total_cases = len(all_cases)
    matrix = np.zeros((N, total_cases))

    def run_one(i, j):
        code = codes[i]
        test_input, expected_output = all_cases[j]
        if not code or not test_input:
            return (i, j, 0.0)
        actual = run_code_with_input(code, test_input)
        return (i, j, 1.0 if actual == expected_output else 0.0)

    with ThreadPoolExecutor(max_workers=32) as executor:
        futures = [executor.submit(run_one, i, j) for i in range(N) for j in range(total_cases)]
        for f in futures:
            i, j, val = f.result()
            matrix[i][j] = val

    return matrix
```

### 9.5 case_prompt 需要调整

当前 `prompts_dataset.py` 中的 case_prompt 模板只要求生成 **1 个** test case。
要让模型一次生成 4 个 test case，需要修改 `case_user_content`（第 46~65 行的 prompt 工程部分），例如：
```
"your task is to generate 4 new test examples (both input, output and explanation for each).\n"
```
这是 prompt 工程调整，不影响框架代码。
