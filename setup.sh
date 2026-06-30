#!/bin/bash
# ═══════════════════════════════════════════════════════════
# NWPU-RESISC45 训练与可视化 — 服务器一键部署脚本
# ═══════════════════════════════════════════════════════════
set -e

echo "================================"
echo "  环境检查 & 依赖安装"
echo "================================"

echo "[1] Python: $(python --version)"

pip install -r requirements.txt -q
echo "[2] 依赖安装完成"

if [ ! -d "NWPU-RESISC45" ]; then
    echo "[3] 数据准备..."
    python scripts/prepare_data_nwpu.py
else
    echo "[3] 数据已存在，跳过"
fi

echo "================================"
echo "  生成数据挑战"
echo "================================"
python scripts/add_challenges.py

echo "================================"
echo "  开始训练 (CNN + ViT)"
echo "  预计: 30-60 分钟"
echo "================================"

echo "--- 训练 CustomCNN ---"
python scripts/train_cnn_nwpu.py

echo ""
echo "--- 训练 VisionTransformer ---"
python scripts/train_vit_nwpu.py

echo ""
echo "--- 训练 CNN+CBAM 混合架构 ---"
python scripts/train_cbam_nwpu.py

echo "================================"
echo "  对比实验 (约 20 分钟)"
echo "================================"

python scripts/experiments/compare_residual.py
python scripts/experiments/compare_normalization.py
python scripts/experiments/compare_schedulers.py
python scripts/experiments/compare_imbalance.py
python scripts/experiments/compare_noise.py
python scripts/experiments/train_compare.py

echo "================================"
echo "  创新产出"
echo "================================"

echo "--- Grad-CAM 可解释性分析 ---"
python scripts/visualize/gradcam.py

echo ""
echo "--- 数据集样本展示 ---"
python scripts/visualize/plot_samples.py

echo ""
echo "--- 网络结构图 ---"
python scripts/visualize/plot_arch.py

echo ""
echo "--- 训练曲线图 ---"
python scripts/visualize/plot_curves.py

echo ""
echo "================================"
echo "  可视化"
echo "================================"

python scripts/visualize/evaluate.py

echo ""
echo "╔══════════════════════════════════════╗"
echo "║  全部完成！                          ║"
echo "║  模型权重: output/*.pth              ║"
echo "║  训练图表: output/*.png              ║"
echo "║  对比实验: output/compare_experiment/ ║"
echo "║  启动 Web: python run_all.py serve   ║"
echo "╚══════════════════════════════════════╝"
