"""
读取训练历史 JSON，绘制训练/验证损失和准确率曲线
"""
import os, sys, json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'WenQuanYi Zen Hei', 'Noto Sans CJK SC', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
import numpy as np

_PROJ_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, _PROJ_ROOT)
_OUT_DIR = os.path.join(_PROJ_ROOT, 'output')
os.makedirs(_OUT_DIR, exist_ok=True)

MODEL_NAMES = {
    "CustomCNN_NWPU_history.json": "CustomCNN (ResNet18)",
    "ViT_NWPU_history.json": "VisionTransformer (ViT-B/16)",
    "CNN_CBAM_NWPU_history.json": "CNN+CBAM (混合架构)"
}
COLORS = ['#4ECDC4', '#FF6B6B', '#45B7D1']


def plot_curves(hist, model_label, color, save_dir):
    """绘制单个模型的训练曲线"""
    epochs = range(1, len(hist['train_loss']) + 1)
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # 左图：损失曲线
    axes[0].plot(epochs, hist['train_loss'], color=color, linewidth=2, label='训练损失', alpha=0.8)
    axes[0].plot(epochs, hist['val_loss'], color=color, linewidth=2, linestyle='--', label='验证损失', alpha=0.8)
    axes[0].set_xlabel('Epoch', fontsize=12)
    axes[0].set_ylabel('Loss', fontsize=12)
    axes[0].set_title(f'{model_label} — 损失曲线', fontsize=13, fontweight='bold')
    axes[0].legend(fontsize=10)
    axes[0].grid(True, alpha=0.3)
    
    # 右图：准确率曲线
    axes[1].plot(epochs, hist['train_acc'], color=color, linewidth=2, label='训练准确率', alpha=0.8)
    axes[1].plot(epochs, hist['val_acc'], color=color, linewidth=2, linestyle='--', label='验证准确率', alpha=0.8)
    axes[1].set_xlabel('Epoch', fontsize=12)
    axes[1].set_ylabel('Accuracy', fontsize=12)
    axes[1].set_title(f'{model_label} — 准确率曲线', fontsize=13, fontweight='bold')
    axes[1].legend(fontsize=10)
    axes[1].grid(True, alpha=0.3)
    axes[1].set_ylim(0, 1.0)
    
    plt.tight_layout()
    safe_name = model_label.replace(' ', '_').replace('(', '').replace(')', '').replace('/', '-')
    save_path = os.path.join(save_dir, f'training_curves_{safe_name}.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  [保存] {save_path}")


def plot_comparison_curves(all_hist, save_dir):
    """将所有模型的曲线绘制在一张图上对比"""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    for idx, (fname, hist) in enumerate(all_hist.items()):
        label = MODEL_NAMES.get(fname, fname.replace('_history.json',''))
        color = COLORS[idx % len(COLORS)]
        epochs = range(1, len(hist['train_loss']) + 1)
        
        # 损失
        axes[0].plot(epochs, hist['val_loss'], color=color, linewidth=2, label=label, alpha=0.8)
        # 准确率
        axes[1].plot(epochs, hist['val_acc'], color=color, linewidth=2, label=label, alpha=0.8)
    
    axes[0].set_xlabel('Epoch', fontsize=12)
    axes[0].set_ylabel('验证损失', fontsize=12)
    axes[0].set_title('各模型验证损失对比', fontsize=13, fontweight='bold')
    axes[0].legend(fontsize=9)
    axes[0].grid(True, alpha=0.3)
    
    axes[1].set_xlabel('Epoch', fontsize=12)
    axes[1].set_ylabel('验证准确率', fontsize=12)
    axes[1].set_title('各模型验证准确率对比', fontsize=13, fontweight='bold')
    axes[1].legend(fontsize=9, loc='lower right')
    axes[1].grid(True, alpha=0.3)
    axes[1].set_ylim(0, 1.0)
    
    plt.tight_layout()
    save_path = os.path.join(save_dir, 'training_curves_comparison.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  [保存] {save_path}")


def main():
    print("=" * 60)
    print("  训练过程可视化 — 损失/准确率曲线")
    print("=" * 60)
    
    all_hist = {}
    for fname in MODEL_NAMES:
        fpath = os.path.join(_OUT_DIR, fname)
        if not os.path.exists(fpath):
            print(f"  [跳过] 未找到: {fpath}")
            continue
        with open(fpath, 'r') as f:
            hist = json.load(f)
        all_hist[fname] = hist
        model_label = MODEL_NAMES[fname]
        color = list(MODEL_NAMES.keys()).index(fname)
        plot_curves(hist, model_label, COLORS[color], _OUT_DIR)
    
    if len(all_hist) >= 2:
        print("\n生成多模型对比曲线...")
        plot_comparison_curves(all_hist, _OUT_DIR)
    
    print("\n" + "=" * 60)
    print("  完成!")
    print("=" * 60)


if __name__ == "__main__":
    main()
