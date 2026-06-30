"""
网络结构图绘制
生成 CustomCNN / ViT / CNN+CBAM 的结构示意图
"""
import os, sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'WenQuanYi Zen Hei', 'Noto Sans CJK SC', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
import matplotlib.patches as mpatches
import numpy as np

_PROJ_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, _PROJ_ROOT)
_OUT_DIR = os.path.join(_PROJ_ROOT, 'output', 'arch_diagrams')
os.makedirs(_OUT_DIR, exist_ok=True)


def draw_block(ax, x, y, w, h, label, color='#4ECDC4', sub=None):
    """绘制一个网络块"""
    rect = mpatches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.1",
                                    facecolor=color, edgecolor='white', linewidth=2, alpha=0.85)
    ax.add_patch(rect)
    ax.text(x + w/2, y + h/2, label, ha='center', va='center',
            fontsize=9, fontweight='bold', color='white')
    if sub:
        ax.text(x + w/2, y + h*0.25, sub, ha='center', va='center',
                fontsize=7, color='white', alpha=0.8)


def draw_arrow(ax, x1, y1, x2, y2):
    """绘制连接箭头"""
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle='->', lw=1.5, color='#666'))


def plot_customcnn_arch():
    """绘制 CustomCNN (ResNet18) 架构图"""
    fig, ax = plt.subplots(figsize=(14, 5))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 5)
    ax.axis('off')

    # 定义模块
    blocks = [
        (0.3, 2.0, 1.2, 1.0, 'Input\n3×224×224', '#95B8D1'),
        (1.8, 2.0, 1.2, 1.0, 'Conv1\n7×7, 64, /2', '#4ECDC4'),
        (3.3, 2.0, 1.0, 1.0, 'BN+\nReLU', '#45B7D1'),
        (4.6, 2.0, 1.0, 1.0, 'MaxPool\n3×3, /2', '#45B7D1'),
        (5.9, 2.5, 1.0, 0.6, 'Layer1\n64ch ×2', '#4ECDC4'),
        (5.9, 1.4, 1.0, 0.6, 'ResBlk', '#96CEB4'),
        (7.2, 2.5, 1.0, 0.6, 'Layer2\n128ch ×2', '#4ECDC4'),
        (7.2, 1.4, 1.0, 0.6, 'ResBlk', '#96CEB4'),
        (8.5, 2.5, 1.0, 0.6, 'Layer3\n256ch ×2', '#4ECDC4'),
        (8.5, 1.4, 1.0, 0.6, 'ResBlk', '#96CEB4'),
        (9.8, 2.5, 1.0, 0.6, 'Layer4\n512ch ×2', '#4ECDC4'),
        (9.8, 1.4, 1.0, 0.6, 'ResBlk', '#96CEB4'),
        (11.1, 2.0, 1.0, 1.0, 'AvgPool\n7×7 → 1×1', '#45B7D1'),
        (12.4, 2.0, 1.2, 1.0, 'FC\n512→256→45', '#FF6B6B'),
    ]

    for x, y, w, h, label, color in blocks:
        draw_block(ax, x, y, w, h, label, color)

    # 连接线
    for i in range(len(blocks)-1):
        x1 = blocks[i][0] + blocks[i][2]
        y1 = blocks[i][1] + blocks[i][3]/2
        x2 = blocks[i+1][0]
        y2 = blocks[i+1][1] + blocks[i+1][3]/2
        draw_arrow(ax, x1, y1, x2, y2)

    # 残差连接标注
    ax.annotate('Skip Connection', xy=(7.7, 3.4), xytext=(9.5, 4.2),
               fontsize=8, color='#FF6B6B', fontweight='bold',
               arrowprops=dict(arrowstyle='->', color='#FF6B6B', lw=1.5, linestyle='--'))

    ax.set_title('CustomCNN (ResNet18) 网络结构图', fontsize=14, fontweight='bold', pad=15)
    save_path = os.path.join(_OUT_DIR, 'customcnn_architecture.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  [保存] {save_path}")


def plot_vit_arch():
    """绘制 Vision Transformer 架构图"""
    fig, ax = plt.subplots(figsize=(14, 6))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 6)
    ax.axis('off')

    blocks = [
        (0.2, 2.5, 1.2, 1.0, 'Input\n3×224×224', '#95B8D1'),
        (1.7, 2.5, 1.2, 1.0, 'Patch\nEmbed\n16×16', '#4ECDC4'),
        (3.2, 2.5, 1.2, 1.0, 'Position\nEncoding', '#45B7D1'),
        (4.7, 3.2, 1.2, 0.6, 'Layer\nNorm', '#96CEB4'),
        (4.7, 2.2, 1.2, 0.6, 'Multi-Head\nSelf-Attn', '#4ECDC4'),
        (4.7, 1.2, 1.2, 0.6, 'Dropout\n+ Add', '#96CEB4'),
        (6.2, 3.2, 1.2, 0.6, 'Layer\nNorm', '#96CEB4'),
        (6.2, 2.2, 1.2, 0.6, 'MLP\nGELU', '#4ECDC4'),
        (6.2, 1.2, 1.2, 0.6, 'Dropout\n+ Add', '#96CEB4'),
    ]

    for x, y, w, h, label, color in blocks:
        draw_block(ax, x, y, w, h, label, color)

    # 连接
    for i in range(len(blocks)-1):
        x1 = blocks[i][0] + blocks[i][2]
        y1 = blocks[i][1] + blocks[i][3]/2
        x2 = blocks[i+1][0]
        y2 = blocks[i+1][1] + blocks[i+1][3]/2
        draw_arrow(ax, x1, y1, x2, y2)

    # Transformer Block 标注
    ax.add_patch(mpatches.FancyBboxPatch((4.4, 0.8), 3.3, 3.5,
                 boxstyle="round,pad=0.15", facecolor='none', edgecolor='#FF6B6B',
                 linewidth=2, linestyle='--'))
    ax.text(6.05, 4.5, 'Transformer Encoder × 12', ha='center', fontsize=10,
            fontweight='bold', color='#FF6B6B')

    # 输出
    draw_block(ax, 7.8, 2.5, 1.2, 1.0, 'CLS\nToken', '#45B7D1')
    draw_block(ax, 9.3, 2.5, 1.2, 1.0, 'FC Head\n768→45', '#FF6B6B')
    draw_arrow(ax, 7.4, 1.5, 7.8, 3.0)  # 残差 bypass
    draw_arrow(ax, 7.8+1.2, 3.0, 9.3, 3.0)

    ax.set_title('Vision Transformer (ViT-B/16) 网络结构图', fontsize=14, fontweight='bold', pad=15)
    save_path = os.path.join(_OUT_DIR, 'vit_architecture.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  [保存] {save_path}")


def plot_cbam_module():
    """绘制 CBAM 注意力模块结构图"""
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 4)
    ax.axis('off')

    blocks = [
        (0.2, 1.5, 1.0, 1.0, 'Input\nC×H×W', '#95B8D1'),
        (1.5, 2.0, 1.2, 0.5, 'AvgPool\nC×1×1', '#4ECDC4'),
        (1.5, 1.0, 1.2, 0.5, 'MaxPool\nC×1×1', '#45B7D1'),
        (3.0, 1.5, 1.2, 1.0, 'Shared\nMLP', '#4ECDC4'),
        (4.5, 1.5, 0.8, 1.0, 'Sigmoid\n⊕', '#FFD93D'),
        (5.6, 1.5, 0.6, 1.0, '×', '#FF6B6B'),
        (6.5, 2.0, 1.0, 0.5, 'AvgPool\n1×H×W', '#4ECDC4'),
        (6.5, 1.0, 1.0, 0.5, 'MaxPool\n1×H×W', '#45B7D1'),
        (7.8, 1.5, 1.0, 1.0, 'Conv 7×7\n→1ch', '#4ECDC4'),
        (9.1, 1.5, 0.8, 1.0, 'Sigmoid', '#FFD93D'),
        (10.2, 1.5, 0.6, 1.0, '×', '#FF6B6B'),
        (11.1, 1.5, 1.0, 1.0, 'Output\nC×H×W', '#6BCB77'),
    ]

    for x, y, w, h, label, color in blocks:
        draw_block(ax, x, y, w, h, label, color)

    # 连接线
    connections = [
        (1.2, 2.0, 1.5, 2.25), (1.2, 2.0, 1.5, 1.75),
        (1.5+1.2, 2.25, 3.0, 2.0), (1.5+1.2, 1.75, 3.0, 1.0),
        (3.0+1.2, 1.5, 4.5, 1.5),
        (4.5+0.8, 1.5, 5.6, 1.5),
        (5.6+0.6, 1.5, 6.5, 2.25), (5.6+0.6, 1.5, 6.5, 1.75),
        (6.5+1.0, 2.25, 7.8, 2.0), (6.5+1.0, 1.75, 7.8, 1.0),
        (7.8+1.0, 1.5, 9.1, 1.5),
        (9.1+0.8, 1.5, 10.2, 1.5),
        (10.2+0.6, 1.5, 11.1, 1.5),
    ]
    for x1, y1, x2, y2 in connections:
        draw_arrow(ax, x1, y1, x2, y2)

    # 标注区域
    ax.add_patch(mpatches.FancyBboxPatch((1.3, 0.5), 4.5, 2.5,
                 boxstyle="round,pad=0.1", facecolor='none', edgecolor='#FF6B6B',
                 linewidth=1.5, linestyle='--'))
    ax.text(3.55, 3.2, '通道注意力 (Channel Attention)', ha='center',
            fontsize=9, fontweight='bold', color='#FF6B6B')

    ax.add_patch(mpatches.FancyBboxPatch((6.3, 0.5), 4.1, 2.5,
                 boxstyle="round,pad=0.1", facecolor='none', edgecolor='#FF6B6B',
                 linewidth=1.5, linestyle='--'))
    ax.text(8.35, 3.2, '空间注意力 (Spatial Attention)', ha='center',
            fontsize=9, fontweight='bold', color='#FF6B6B')

    ax.set_title('CBAM (Convolutional Block Attention Module) 结构图', fontsize=13, fontweight='bold', pad=15)
    save_path = os.path.join(_OUT_DIR, 'cbam_module.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  [保存] {save_path}")


def main():
    print("=" * 60)
    print("  网络结构图绘制")
    print("=" * 60)
    plot_customcnn_arch()
    plot_vit_arch()
    plot_cbam_module()
    print("\n" + "=" * 60)
    print(f"  全部结构图已保存至: {_OUT_DIR}")
    print("=" * 60)


if __name__ == "__main__":
    main()
