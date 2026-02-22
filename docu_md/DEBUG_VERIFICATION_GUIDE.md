# Code x Case 矩阵奖励 - Debug 验证指南

> Debug 日志固定写入: `debug_matrix_reward.log`
> 训练前清空: `> debug_matrix_reward.log`

---

## 一、日志系统说明

### 日志写在哪里

**仅 1 个日志文件**：`debug_matrix_reward.log`（项目根目录下）

日志由 `examples/scripts/reward_func.py` 写入，其他框架文件（agent.py、vllm_engine.py、experience_maker.py、prompts_dataset.py）**不再写入任何 debug 日志**。

无额外计数器文件，无 `/tmp/` 残留。

### 日志格式

每个 prompt 输出一个结构化区块：

```
================================================================================
PROMPT #1 | 2026-02-22 14:00:08 | n_samples=4
question: You are a cricket coach who wants to partition...
--------------------------------------------------------------------------------
CODES:
  [0] OK   len=577   | import sys\ndef main():...
  [1] OK   len=975   | import heapq\nimport sys...
  [2] FAIL len=0     | (empty)
  [3] OK   len=577   | import sys\ndef main():...
CASES:
  [0] 1 case(s) | in='1\n2\n3\n4\n5\n0\n-2' out='3'
  [1] 1 case(s) | in='1\n2\n3\n0\n-2' out='2'
  [2] 1 case(s) | in='10\n20\n30\n0\n-2' out='20\n-1'
  [3] 1 case(s) | in='10\n1\n1\n...' out='1'
MATRIX (4x4):
  [1 1 0 0]
  [1 1 0 0]
  [0 0 0 0]
  [1 1 0 0]
REWARDS:
  code:     [1.000, 1.000, 0.000, 1.000]
  case:     [0.188, 0.188, 0.000, 0.000]
  combined: [0.756, 0.756, 0.000, 0.700]
  group_std: 0.3560
================================================================================
```

每个区块后附带运行摘要（累计统计）：

```
============================== RUNNING SUMMARY ==============================
prompts: 16 | samples: 64
avg_reward: 0.523 | avg_code: 0.750 | avg_case: 0.094
zero_signal_groups: 3/16 (18.8%, reward全相同)
code_parse_failures: 5/64 (7.8%)
=============================================================================
```

---

## 二、运行后需要提供的内容

运行完成后，请将以下 **2 个文件** 的内容提供给我分析：

### 文件 1：`debug_matrix_reward.log`

包含每个 prompt 的奖励计算详情。**我重点关注：**

| 关注点 | 正常值 | 异常信号 |
|---|---|---|
| CODES 解析 | 大部分 OK | 大量 FAIL（代码提取失败） |
| CASES 解析 | in/out 非空 | 大量 (empty) |
| MATRIX | 有 0 有 1 | 全 1 或全 0 |
| group_std | > 0 | = 0（⚠ NO SIGNAL，该组无学习信号） |
| zero_signal_groups | < 30% | > 50%（大部分组无区分度） |
| code_parse_failures | < 15% | > 30% |

### 文件 2：命令行输出（通过 tee 保存）

包含训练指标。**我重点关注：**

| 关注点 | 位置 | 正常值 |
|---|---|---|
| OOM 错误 | 任意位置 | 无 |
| `reward` | Train epoch 行 | 0.3 - 0.8 |
| `group_reward_std` | Global step 行 | > 0.1 |
| `truncated` | Global step 行 | < 0.2 |
| `act_loss` | Train epoch 行 | 非全零 |
| `kl` | Global step 行 | < 1.0 |

---

## 三、运行步骤

```bash
cd /mnt/shared-storage-user/zhupengyu1/tangling/OpenRLHF

# 1. 清空旧日志
> debug_matrix_reward.log

# 2. 运行训练（8 卡示例）
bash examples/scripts/8cards.sh 2>&1 | tee logs/0222/8cards_output.log

# 运行完成后，提供这两个文件：
#   - debug_matrix_reward.log
#   - logs/0222/8cards_output.log
```

---

## 四、修改文件清单

| # | 文件 | 修改说明 |
|---|---|---|
| 1 | `examples/scripts/reward_func.py` | 奖励计算 + 结构化日志输出（唯一的日志写入点） |
| 2 | `openrlhf/trainer/ray/vllm_engine.py` | 生成 N 个 sample 后批量调用 reward_func（已清除 debug 日志） |
| 3 | `openrlhf/utils/agent.py` | execute() 不再计算 reward（已清除 debug 日志） |
| 4 | `openrlhf/datasets/prompts_dataset.py` | 数据预处理（已清除 debug 日志） |
| 5 | `openrlhf/trainer/ppo_utils/experience_maker.py` | Experience 构建（已清除 debug 日志） |
| 6 | `examples/scripts/8cards.sh` | 8 卡训练脚本 |
