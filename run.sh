#!/bin/bash
# OpenRLHF 安装脚本（跳过 flash-attn，稍后手动安装）
# 使用方法: bash install_openrlhf.sh

set -e  # 遇到错误立即退出

echo "=========================================="
echo "OpenRLHF 环境安装脚本"
echo "=========================================="
echo ""

# 1. 确认环境
echo "[1/5] 检查 conda 环境..."
if [ -z "$CONDA_DEFAULT_ENV" ]; then
    echo "❌ 错误: 请先激活 conda 环境"
    echo "   运行: conda activate CURE"
    exit 1
fi
echo "✓ 当前环境: $CONDA_DEFAULT_ENV"
echo ""

# 2. 进入 OpenRLHF 目录
echo "[2/5] 进入 OpenRLHF 目录..."
cd /mnt/shared-storage-user/zhupengyu1/tangling/OpenRLHF
echo "✓ 当前目录: $(pwd)"
echo ""

# 3. 安装依赖（已注释掉 flash-attn）
echo "[3/5] 安装 requirements.txt 中的依赖..."
echo "   注意: flash-attn 已被跳过，稍后需要手动安装"
pip install -r requirements.txt --index-url http://mirrors.h.pjlab.org.cn/pypi/simple/ --trusted-host mirrors.h.pjlab.org.cn
echo "✓ 依赖安装完成"
echo ""

# 4. 安装 OpenRLHF（开发模式）
echo "[4/5] 安装 OpenRLHF（可编辑模式）..."
pip install -e . --no-deps
echo "✓ OpenRLHF 安装完成"
echo ""

# 5. 验证安装
echo "[5/5] 验证安装..."
python << 'EOF'
import sys
print("Python 版本:", sys.version)
print()

# 检查关键模块
modules_to_check = [
    ('openrlhf', 'OpenRLHF'),
    ('ray', 'Ray'),
    ('torch', 'PyTorch'),
    ('transformers', 'Transformers'),
    ('deepspeed', 'DeepSpeed'),
    ('vllm', 'vLLM'),
    ('pylatexenc', 'pylatexenc'),
]

print("=" * 50)
print("模块检查:")
print("=" * 50)

all_ok = True
for module_name, display_name in modules_to_check:
    try:
        mod = __import__(module_name)
        version = getattr(mod, '__version__', 'unknown')
        print(f"✓ {display_name:20s} v{version}")
    except ImportError:
        print(f"✗ {display_name:20s} 未安装")
        all_ok = False

print("=" * 50)

# 特别检查 flash-attn
print("\n⚠️  flash-attn 状态:")
try:
    import flash_attn
    print(f"✓ flash-attn 已安装 (v{flash_attn.__version__})")
except ImportError:
    print("✗ flash-attn 未安装 (已跳过，需要稍后手动安装)")

print()
if all_ok:
    print("✅ 核心依赖安装成功！")
else:
    print("⚠️  部分模块缺失，请检查上方列表")

# 测试 OpenRLHF 核心功能
try:
    from openrlhf.utils.math_utils import extract_boxed_answer
    print("✅ OpenRLHF 核心功能测试通过！")
except Exception as e:
    print(f"❌ OpenRLHF 测试失败: {e}")
    sys.exit(1)
EOF

echo ""
echo "=========================================="
echo "✅ 安装完成！"
echo "=========================================="
echo ""
echo "📝 后续步骤："
echo "   1. 安装 flash-attn（如果有本地 wheel 文件）："
echo "      pip install /path/to/flash_attn-2.8.3-*.whl"
echo ""
echo "   2. 或者尝试从源安装 flash-attn："
echo "      conda install -c conda-forge gcc_linux-64 gxx_linux-64"
echo "      pip install flash-attn==2.8.3 --no-build-isolation"
echo ""
echo "   3. 运行训练脚本："
echo "      cd /mnt/shared-storage-user/zhupengyu1/tangling/OpenRLHF"
echo "      bash examples/scripts/1card.sh 2>&1 | tee logs/0217/train.log"
echo ""
echo "=========================================="
