"""
数据挑战生成器
功能：生成类别不平衡 / 噪声标注 版本的训练集
"""
import os, random, copy, json
import torch, torch.nn as nn, torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from collections import defaultdict, Counter
from sklearn.metrics import accuracy_score, confusion_matrix

_PROJ_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_OUT_DIR = os.path.join(_PROJ_ROOT, 'output')
os.makedirs(_OUT_DIR, exist_ok=True)

# ── 读取原始训练 TXT ─────────────────────────────────────
TRAIN_TXT = os.path.join(_PROJ_ROOT, 'data', 'resisc45-train.txt')
VAL_TXT   = os.path.join(_PROJ_ROOT, 'data', 'resisc45-val.txt')
TEST_TXT  = os.path.join(_PROJ_ROOT, 'data', 'resisc45-test.txt')

# ── 类别名（从 txt 推断） ─────────────────────────────────
def parse_txt(txt_path):
    """解析 txt，返回 [(fname, class_name), ...]"""
    entries = []
    with open(txt_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split('/')
            if len(parts) >= 2:
                cls_name = parts[0]
                fname = parts[-1]
            elif '\t' in line:
                # tab 分隔格式: path/to/img.jpg\tclass_id
                fname, cls_id = line.split('\t')
                cls_name = cls_id.strip()
            else:
                fname = line
                # NWPU 格式: classname_编号.jpg → 提取 classname
                # 如 tennis_court_414.jpg → rsplit('_',1) → ['tennis_court', '414.jpg']
                base = os.path.splitext(fname)[0]  # 去掉 .jpg
                cls_name = base.rsplit('_', 1)[0]   # 去掉末尾的数字编号
            entries.append((fname, cls_name))
    return entries


def get_class_names(txt_path):
    """获取 txt 中所有不重复的类别名"""
    entries = parse_txt(txt_path)
    return sorted(set(cls for _, cls in entries))


def count_classes(entries):
    """统计每个类别的样本数"""
    cnt = Counter(cls for _, cls in entries)
    return cnt


# ═══════════════════════════════════════════════════════════
# 挑战 1：类别不平衡
# ═══════════════════════════════════════════════════════════
def create_imbalanced_split(entries, imbalance_ratio=0.2):
    """
    生成类别不平衡版本
    imbalance_ratio: 少数类的保留比例（相对于多数类）
    """
    cls_groups = defaultdict(list)
    for fname, cls_name in entries:
        cls_groups[cls_name].append((fname, cls_name))
    
    class_counts = {cls: len(samples) for cls, samples in cls_groups.items()}
    max_count = max(class_counts.values())
    
    new_entries = []
    imbalance_info = {}
    
    # 将类别分为 3 组：多数类、中等类、少数类
    sorted_classes = sorted(class_counts.items(), key=lambda x: x[1], reverse=True)
    n_classes = len(sorted_classes)
    
    for i, (cls_name, count) in enumerate(sorted_classes):
        # 前 1/3 类别保留全部，中间 1/3 保留 40%，后 1/3 保留 10%
        if i < n_classes // 3:
            keep_ratio = 1.0  # 多数类：全部保留
            group = "多数类"
        elif i < 2 * n_classes // 3:
            keep_ratio = 0.4  # 中等类
            group = "中等类"
        else:
            keep_ratio = 0.1  # 少数类
            group = "少数类"
        
        samples = cls_groups[cls_name]
        n_keep = max(1, int(len(samples) * keep_ratio))
        kept = random.sample(samples, n_keep)
        new_entries.extend(kept)
        
        imbalance_info[cls_name] = {
            'original': len(samples),
            'kept': n_keep,
            'ratio': keep_ratio,
            'group': group,
        }
    
    random.shuffle(new_entries)
    return new_entries, imbalance_info


# ═══════════════════════════════════════════════════════════
# 挑战 2：噪声标注
# ═══════════════════════════════════════════════════════════
def add_label_noise(entries, noise_rate=0.25):
    """
    随机翻转指定比例的标签
    noise_rate: 噪声比例 (0~1)
    """
    class_names = sorted(set(cls for _, cls in entries))
    n_classes = len(class_names)
    cls_to_idx = {cls: i for i, cls in enumerate(class_names)}
    idx_to_cls = {i: cls for i, cls in enumerate(class_names)}
    
    noised_entries = []
    noise_info = {'total': len(entries), 'noised': 0, 'clean': 0}
    
    for fname, cls_name in entries:
        if random.random() < noise_rate:
            # 随机翻转到一个不同的类别
            orig_idx = cls_to_idx[cls_name]
            possible = [i for i in range(n_classes) if i != orig_idx]
            new_idx = random.choice(possible)
            new_cls = idx_to_cls[new_idx]
            noised_entries.append((fname, new_cls))
            noise_info['noised'] += 1
        else:
            noised_entries.append((fname, cls_name))
            noise_info['clean'] += 1
    
    random.shuffle(noised_entries)
    return noised_entries, noise_info


# ═══════════════════════════════════════════════════════════
# 写入 TXT
# ═══════════════════════════════════════════════════════════
def write_txt(entries, path):
    """将条目写入 txt 文件"""
    with open(path, 'w') as f:
        for fname, cls_name in entries:
            f.write(f"{cls_name}/{fname}\n")
    print(f"  [写入] {path} ({len(entries)} 条)")


# ═══════════════════════════════════════════════════════════
# 可视化：类别分布对比
# ═══════════════════════════════════════════════════════════
def plot_class_distribution(original_cnt, imbalanced_cnt=None, noisy_info=None, save_path=None):
    """绘制类别分布对比图"""
    fig, axes = plt.subplots(1, 3 if noisy_info else 2, figsize=(18, 5))
    
    classes = sorted(set(list(original_cnt.keys())))
    
    # 图1：原始分布
    orig_vals = [original_cnt.get(c, 0) for c in classes]
    axes[0].bar(range(len(classes)), orig_vals, color='#4ECDC4', alpha=0.85)
    axes[0].set_title('原始类别分布', fontsize=14, fontweight='bold')
    axes[0].set_xlabel('类别', fontsize=11)
    axes[0].set_ylabel('样本数', fontsize=11)
    axes[0].axhline(y=np.mean(orig_vals), color='red', linestyle='--', alpha=0.5, label=f'均值={np.mean(orig_vals):.0f}')
    axes[0].legend(fontsize=9)
    
    # 图2：不平衡分布
    if imbalanced_cnt:
        imb_vals = [imbalanced_cnt.get(c, 0) for c in classes]
        colors = ['#FF6B6B' if v < np.max(imb_vals)*0.3 else '#FFD93D' if v < np.max(imb_vals)*0.7 else '#6BCB77' for v in imb_vals]
        axes[1].bar(range(len(classes)), imb_vals, color=colors, alpha=0.85)
        axes[1].set_title('类别不平衡分布', fontsize=14, fontweight='bold')
        axes[1].set_xlabel('类别', fontsize=11)
        axes[1].set_ylabel('样本数', fontsize=11)
        # 添加少数类/多数类标注
        axes[1].axhline(y=np.mean(imb_vals), color='red', linestyle='--', alpha=0.5, label=f'均值={np.mean(imb_vals):.0f}')
        axes[1].legend(fontsize=9)
        from matplotlib.patches import Patch
        legend_elements = [
            Patch(facecolor='#6BCB77', label='多数类 (≥70%)'),
            Patch(facecolor='#FFD93D', label='中等类 (30-70%)'),
            Patch(facecolor='#FF6B6B', label='少数类 (<30%)'),
        ]
        axes[1].legend(handles=legend_elements, loc='upper right', fontsize=8)
    
    # 图3：噪声标注信息
    if noisy_info:
        labels = ['Clean', 'Noised']
        vals = [noisy_info['clean'], noisy_info['noised']]
        axes[2].bar(labels, vals, color=['#4ECDC4', '#FF6B6B'], alpha=0.85, edgecolor='white', linewidth=1.5)
        for i, v in enumerate(vals):
            axes[2].text(i, v + 10, f'{v}\n({v/sum(vals):.1%})', ha='center', fontsize=11, fontweight='bold')
        axes[2].set_title(f'噪声标注分布 (噪声率={noisy_info["noised"]/noisy_info["total"]:.0%})', fontsize=14, fontweight='bold')
        axes[2].set_ylabel('样本数', fontsize=11)
    
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"  [保存] {save_path}")
    plt.close()


def main():
    print("=" * 60)
    print("  数据挑战生成器")
    print("  类别不平衡 + 噪声标注")
    print("=" * 60)
    
    random.seed(42)
    
    # ── 读取原始数据 ──────────────────────────────────────
    print("\n[1/5] 读取原始训练集...")
    train_entries = parse_txt(TRAIN_TXT)
    val_entries = parse_txt(VAL_TXT)
    test_entries = parse_txt(TEST_TXT)
    
    original_counts = count_classes(train_entries)
    print(f"  训练集: {len(train_entries)} 张, {len(original_counts)} 类")
    print(f"  验证集: {len(val_entries)} 张")
    print(f"  测试集: {len(test_entries)} 张")
    print(f"  类别范围: {min(original_counts.values())} ~ {max(original_counts.values())} 张/类")
    
    # ── 生成类别不平衡版本 ─────────────────────────────────
    print("\n[2/5] 生成类别不平衡版本...")
    imb_entries, imb_info = create_imbalanced_split(train_entries)
    imb_counts = count_classes(imb_entries)
    write_txt(imb_entries, os.path.join(_PROJ_ROOT, 'data', 'resisc45-train-imbalanced.txt'))
    
    # 统计不平衡程度
    min_c = min(imb_counts.values())
    max_c = max(imb_counts.values())
    imbalance_degree = max_c / max(1, min_c)
    print(f"  不平衡度 (max/min): {imbalance_degree:.1f}x")
    print(f"  少数类样本数: {min_c}, 多数类样本数: {max_c}")
    
    # ── 生成噪声标注版本 ──────────────────────────────────
    print("\n[3/5] 生成噪声标注版本...")
    noise_rate = 0.25  # 25% 标签噪声
    noisy_entries, noise_info = add_label_noise(train_entries, noise_rate)
    write_txt(noisy_entries, os.path.join(_PROJ_ROOT, 'data', 'resisc45-train-noisy.txt'))
    print(f"  噪声率: {noise_rate:.0%}")
    print(f"  被污染样本: {noise_info['noised']} / {noise_info['total']} ({noise_info['noised']/noise_info['total']:.1%})")
    
    # ── 同时含两种挑战的版本 ───────────────────────────────
    print("\n[4/5] 生成组合挑战版本 (不平衡 + 噪声)...")
    combined_entries, _ = create_imbalanced_split(train_entries)
    combined_entries, combined_noise_info = add_label_noise(combined_entries, noise_rate)
    write_txt(combined_entries, os.path.join(_PROJ_ROOT, 'data', 'resisc45-train-challenging.txt'))
    print(f"  被污染样本: {combined_noise_info['noised']} / {combined_noise_info['total']} ({combined_noise_info['noised']/combined_noise_info['total']:.1%})")
    
    # ── 可视化 ────────────────────────────────────────────
    print("\n[5/5] 生成类别分布对比图...")
    plot_class_distribution(
        original_counts,
        imb_counts,
        {'clean': noise_info['clean'], 'noised': noise_info['noised'], 'total': noise_info['total']},
        os.path.join(_OUT_DIR, 'challenge_distribution.png')
    )
    
    # ── 保存挑战信息 ──────────────────────────────────────
    challenge_info = {
        'training_samples': len(train_entries),
        'imbalanced': {
            'samples': len(imb_entries),
            'imbalance_ratio': imbalance_degree,
            'min_class_samples': min_c,
            'max_class_samples': max_c,
            'per_class': {k: {'original': v['original'], 'kept': v['kept'], 'group': v['group']}
                         for k, v in imb_info.items()}
        },
        'noisy_labels': {
            'noise_rate': noise_rate,
            'noised_samples': noise_info['noised'],
            'clean_samples': noise_info['clean'],
            'total_samples': noise_info['total'],
        },
    }
    with open(os.path.join(_OUT_DIR, 'challenge_info.json'), 'w') as f:
        json.dump(challenge_info, f, indent=2)
    
    print("\n" + "=" * 60)
    print("  数据挑战生成完成！")
    print("=" * 60)
    print("  生成的文件：")
    print(f"    data/resisc45-train-imbalanced.txt   — 类别不平衡版本")
    print(f"    data/resisc45-train-noisy.txt        — 噪声标注版本")
    print(f"    data/resisc45-train-challenging.txt  — 组合挑战版本")
    print(f"    output/challenge_distribution.png — 分布对比图")
    print("=" * 60)


if __name__ == "__main__":
    main()
