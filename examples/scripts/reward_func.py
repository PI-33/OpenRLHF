"""
Cross-verification matrix reward function for Code x Case GRPO training.

调用方：vllm_engine.py 中 generate_responses() 的 Phase 2
加载方式：--remote_rm_url examples/scripts/reward_func.py

输入：同一道题的 N 次 execute() 的 code+case 生成结果
输出：N 个综合奖励值（code_reward + case_reward 加权），用于 GRPO

Debug 日志写入: debug_matrix_reward.log（与训练脚本同目录）
"""
import re
import subprocess
import tempfile
import os
import datetime
import numpy as np
from typing import List, Tuple
from concurrent.futures import ThreadPoolExecutor

# ==================== 配置 ====================
K = 1             # 每条 case_response 中包含的 test case 数量
ALPHA = 0.7       # code 奖励权重
BETA = 0.3        # case 奖励权重
TIMEOUT = 5       # 单次代码执行超时（秒）
MAX_WORKERS = 32  # 并行执行代码的最大线程数

DEBUG_LOG = "/mnt/shared-storage-user/zhupengyu1/tangling/OpenRLHF/debug_matrix_reward.log"


# ==================== 日志工具 ====================

_prompt_counter = 0
_stats = {
    "total_prompts": 0,
    "total_samples": 0,
    "sum_code_reward": 0.0,
    "sum_case_reward": 0.0,
    "sum_combined_reward": 0.0,
    "code_parse_failures": 0,
    "zero_signal_groups": 0,
}


def _log(msg: str):
    try:
        with open(DEBUG_LOG, "a") as f:
            f.write(msg + "\n")
    except Exception:
        pass


def _log_prompt_block(prompt_id, ts, n, codes, all_cases, matrix, code_rw, case_rw, combined, prompt_text):
    """输出一个 prompt 的完整结构化日志块"""
    _log(f"{'=' * 80}")
    _log(f"PROMPT #{prompt_id} | {ts} | n_samples={n}")
    _log(f"question: {prompt_text[:120]}...")
    _log(f"{'-' * 80}")

    # CODES
    _log("CODES:")
    for i, c in enumerate(codes):
        status = "OK" if c else "FAIL"
        first_line = c.split('\n')[0][:80] if c else "(empty)"
        _log(f"  [{i}] {status:4s} len={len(c):<5d} | {first_line}")

    # CASES
    _log("CASES:")
    for i in range(n):
        cases_for_i = all_cases[i * K : (i + 1) * K]
        _log(f"  [{i}] {len(cases_for_i)} case(s)" + (
            f" | in={repr(cases_for_i[0][0][:50])} out={repr(cases_for_i[0][1][:50])}"
            if cases_for_i and cases_for_i[0][0] else " | (empty)"
        ))

    # MATRIX
    rows, cols = matrix.shape
    _log(f"MATRIX ({rows}x{cols}):")
    for row in matrix:
        _log(f"  [{' '.join(str(int(v)) for v in row)}]")

    # REWARDS
    group_std = float(np.std(combined))
    _log("REWARDS:")
    _log(f"  code:     [{', '.join(f'{v:.3f}' for v in code_rw)}]")
    _log(f"  case:     [{', '.join(f'{v:.3f}' for v in case_rw)}]")
    _log(f"  combined: [{', '.join(f'{v:.3f}' for v in combined)}]")
    _log(f"  group_std: {group_std:.4f}" + ("  ⚠ NO SIGNAL" if group_std < 1e-6 else ""))
    _log(f"{'=' * 80}")
    _log("")

    return group_std


def _log_summary():
    """输出运行摘要"""
    s = _stats
    n_p = s["total_prompts"]
    n_s = s["total_samples"]
    if n_p == 0:
        return
    _log(f"{'=' * 30} RUNNING SUMMARY {'=' * 30}")
    _log(f"prompts: {n_p} | samples: {n_s}")
    _log(f"avg_reward: {s['sum_combined_reward']/n_s:.3f} | "
         f"avg_code: {s['sum_code_reward']/n_s:.3f} | "
         f"avg_case: {s['sum_case_reward']/n_s:.3f}")
    _log(f"zero_signal_groups: {s['zero_signal_groups']}/{n_p} "
         f"({s['zero_signal_groups']/n_p*100:.1f}%, reward全相同)")
    _log(f"code_parse_failures: {s['code_parse_failures']}/{n_s} "
         f"({s['code_parse_failures']/n_s*100:.1f}%)")
    _log(f"{'=' * 77}")
    _log("")


# ==================== 提取函数 ====================

def parse_code(query: str) -> str:
    """
    从 query（code_prompt + code_response 全文）中提取 Python 代码。
    优先找最后一个 ```python ... ```，其次找最后一个 ``` ... ```。
    """
    pattern = r"```python\s*\n(.*?)```"
    matches = re.findall(pattern, query, re.DOTALL)
    if matches:
        return matches[-1].strip()

    pattern = r"```\s*\n(.*?)```"
    matches = re.findall(pattern, query, re.DOTALL)
    if matches:
        return matches[-1].strip()

    return ""


def _clean_template_markers(text: str) -> str:
    """清洗模型输出中残留的模板标记文本。"""
    cleaned = text.strip()
    lines = cleaned.split('\n')
    while lines:
        first = lines[0].strip().lower()
        if first in ('input here', 'output here', 'input', 'output',
                      'input:', 'output:', 'stdin', 'stdout',
                      'stdin:', 'stdout:', 'sample input', 'sample output',
                      'sample input:', 'sample output:',
                      'test input', 'test output',
                      'test input:', 'test output:'):
            lines.pop(0)
        else:
            break
    return '\n'.join(lines).strip()


def parse_cases(label: str) -> List[Tuple[str, str]]:
    """
    从 case_response 全文中提取 K 个 (test_input, test_output) 对。
    找所有 **Test Input:** ```...``` 和 **Test Output:** ```...``` 的配对。
    """
    if not label or len(label.strip()) < 10:
        return [("", "")] * K

    input_pattern = r"\*\*Test Input:\*\*\s*\n```\s*\n?(.*?)```"
    output_pattern = r"\*\*Test Output:\*\*\s*\n```\s*\n?(.*?)```"

    inputs = re.findall(input_pattern, label, re.DOTALL)
    outputs = re.findall(output_pattern, label, re.DOTALL)

    cases = []
    for inp, out in zip(inputs, outputs):
        clean_inp = _clean_template_markers(inp)
        clean_out = _clean_template_markers(out)
        cases.append((clean_inp, clean_out))

    while len(cases) < K:
        cases.append(("", ""))

    return cases[:K]


# ==================== 执行矩阵 ====================

def run_code_with_input(code: str, test_input: str) -> str:
    """在子进程中执行代码，传入 test_input 作为 stdin，返回 stdout。"""
    if not code or not test_input:
        return ""

    tmp_path = None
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
        return result.stdout.strip()
    except subprocess.TimeoutExpired:
        return ""
    except Exception:
        return ""
    finally:
        if tmp_path:
            try:
                os.unlink(tmp_path)
            except Exception:
                pass


def build_execution_matrix(codes: List[str], all_cases: List[Tuple[str, str]]) -> np.ndarray:
    """构建 (N, K*N) 的执行矩阵，使用线程池并行执行。"""
    N = len(codes)
    total_cases = len(all_cases)
    matrix = np.zeros((N, total_cases), dtype=np.float64)

    def run_one(i, j):
        code = codes[i]
        test_input, expected_output = all_cases[j]
        if not code or not test_input or not expected_output:
            return (i, j, 0.0)
        actual_output = run_code_with_input(code, test_input)
        return (i, j, 1.0 if actual_output == expected_output else 0.0)

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = [executor.submit(run_one, i, j) for i in range(N) for j in range(total_cases)]
        for f in futures:
            i, j, val = f.result()
            matrix[i][j] = val

    return matrix


# ==================== 奖励计算 ====================

def compute_code_rewards(matrix: np.ndarray) -> np.ndarray:
    """根据矩阵行计算每条 code 的奖励（加权通过率）"""
    case_pass_rate = matrix.mean(axis=0)
    case_weight = case_pass_rate * (1 - case_pass_rate) * 4

    if case_weight.sum() > 1e-9:
        code_rewards = (matrix * case_weight[None, :]).sum(axis=1) / case_weight.sum()
    else:
        code_rewards = matrix.mean(axis=1)

    return code_rewards


def compute_case_rewards(matrix: np.ndarray, N: int) -> np.ndarray:
    """根据矩阵列（每 K 列聚合）计算每组 case 的奖励（区分度/方差）"""
    per_case_score = matrix.var(axis=0)

    case_rewards = np.array([
        np.mean(per_case_score[i * K : (i + 1) * K])
        for i in range(N)
    ])

    return case_rewards


# ==================== 主入口 ====================

def reward_func(queries: list, prompts: list, labels: list) -> dict:
    """
    框架调用入口。

    Args:
        queries: List[str], 长度 N — queries[i] = code_prompt + code_response_i 的完整解码文本
        prompts: List[str], 长度 N — prompts[i] = code_prompt（N 条都一样）
        labels:  List[str], 长度 N — labels[i] = case_response_i 的完整文本

    Returns:
        dict with rewards, scores, extra_logs
    """
    global _prompt_counter, _stats
    N = len(queries)
    ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    _prompt_counter += 1
    prompt_id = _prompt_counter

    # 1. 提取代码
    codes = [parse_code(q) for q in queries]

    # 2. 提取测试用例
    all_cases = []
    for label_text in labels:
        all_cases.extend(parse_cases(label_text))

    # 3. 构建执行矩阵
    matrix = build_execution_matrix(codes, all_cases)

    # 4. 计算奖励
    code_rewards = compute_code_rewards(matrix)
    case_rewards = compute_case_rewards(matrix, N)
    combined = ALPHA * code_rewards + BETA * case_rewards

    # 5. 写日志
    prompt_text = prompts[0] if prompts else ""
    group_std = _log_prompt_block(
        prompt_id, ts, N, codes, all_cases, matrix,
        code_rewards, case_rewards, combined, prompt_text,
    )

    # 6. 更新统计
    _stats["total_prompts"] += 1
    _stats["total_samples"] += N
    _stats["sum_code_reward"] += float(code_rewards.sum())
    _stats["sum_case_reward"] += float(case_rewards.sum())
    _stats["sum_combined_reward"] += float(combined.sum())
    _stats["code_parse_failures"] += sum(1 for c in codes if not c)
    if group_std < 1e-6:
        _stats["zero_signal_groups"] += 1

    _log_summary()

    return {
        "rewards": combined.tolist(),
        "scores": combined.tolist(),
        "extra_logs": {
            "code_reward": code_rewards.tolist(),
            "case_reward": case_rewards.tolist(),
        }
    }
