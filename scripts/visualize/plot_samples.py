"""
数据样本展示 — 从各类别中随机选取图像展示
"""
import os, sys, random
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'WenQuanYi Zen Hei', 'Noto Sans CJK SC', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
from torchvision import transforms
from PIL import Image

_PROJ_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, _PROJ_ROOT)
_OUT_DIR = os.path.join(_PROJ_ROOT, 'output')
os.makedirs(_OUT_DIR, exist_ok=True)

from scripts.nwpu_dataset import RESISC45Dataset, CLASS_NAMES, NUM_CLASSES

CLASS_NAMES_CN = [
    "飞机", "机场", "棒球场", "篮球场", "海滩",
    "桥梁", "灌木丛", "教堂", "圆形农田", "云",
    "商业区", "密集住宅区", "沙漠", "森林", "高速公路",
    "高尔夫球场", "田径场", "港口", "工业区", "十字路口",
    "岛屿", "湖泊", "草地", "中等密度住宅区", "移动房屋区",
    "山地", "立交桥", "宫殿", "停车场", "铁路",
    "火车站", "矩形农田", "河流", "环岛", "跑道",
    "海冰", "船舶", "雪山", "稀疏住宅区", "体育场",
    "储油罐", "网球场", "梯田", "火电站", "湿地",
]


def plot_samples():
    """绘制 45 类每类 1 张样本的缩略图"""
    # 用简单变换读取图像
    tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
    ])
    
    ds = RESISC45Dataset("train", tf)
    
    # 收集每类第一张图像
    found = {}
    for img, label in ds:
        if label not in found:
            found[label] = img
        if len(found) == NUM_CLASSES:
            break
    
    # 5行×9列 布局
    fig, axes = plt.subplots(5, 9, figsize=(18, 12))
    for i in range(NUM_CLASSES):
        row, col = i // 9, i % 9
        ax = axes[row][col]
        if i in found:
            img = found[i].permute(1, 2, 0).numpy()
            img = (img - img.min()) / (img.max() - img.min() + 1e-8)
            ax.imshow(img)
        ax.set_title(f"{i}:{CLASS_NAMES_CN[i][:4]}", fontsize=7, fontweight='bold')
        ax.axis('off')
    
    plt.subplots_adjust(wspace=0.1, hspace=0.3)
    save_path = os.path.join(_OUT_DIR, 'dataset_samples.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  [保存] {save_path}")

    # ===== 类别分布直方图 =====
    fig, ax = plt.subplots(figsize=(16, 5))
    labels = [f"{cn}\\n({i})" for i, cn in enumerate(CLASS_NAMES_CN)]
    counts = [0] * NUM_CLASSES
    for _, label in ds:
        counts[label] += 1
    colors = ['#4ECDC4'] * NUM_CLASSES
    ax.bar(range(NUM_CLASSES), counts, color=colors, edgecolor='white', linewidth=0.5)
    ax.set_xticks(range(NUM_CLASSES))
    ax.set_xticklabels(labels, rotation=45, ha='right', fontsize=6)
    ax.set_ylabel('样本数量', fontsize=12)
    ax.set_title('NWPU-RESISC45 训练集各类别样本分布', fontsize=14, fontweight='bold')
    plt.tight_layout()
    save_path2 = os.path.join(_OUT_DIR, 'dataset_distribution.png')
    plt.savefig(save_path2, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  [保存] {save_path2}")


def main():
    print("=" * 60)
    print("  数据集样本展示")
    print("=" * 60)
    plot_samples()
    print("\n" + "=" * 60)
    print("  完成!")
    print("=" * 60)


if __name__ == "__main__":
    main()
