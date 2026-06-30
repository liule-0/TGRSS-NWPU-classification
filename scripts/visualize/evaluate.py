"""
NWPU-RESISC45 训练结果可视化
生成：混淆矩阵、类别性能对比图、模型对比总结图
"""
import os, sys, json
import torch, torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms
import matplotlib
matplotlib.use('Agg')  # 无头模式，不显示图形
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'WenQuanYi Zen Hei', 'Noto Sans CJK SC', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
import seaborn as sns
import numpy as np
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support,
                             confusion_matrix, classification_report)

# ── 路径 ───────────────────────────────────────────────────────
_PROJ_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, _PROJ_ROOT)
_OUT_DIR = os.path.join(_PROJ_ROOT, 'output')
os.makedirs(_OUT_DIR, exist_ok=True)

# ── 模型加载 ───────────────────────────────────────────────────
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
IMG_SIZE, BATCH_SIZE = 224, 32

transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

from models.torch_models import CustomCNN, VisionTransformer, count_parameters
from scripts.nwpu_dataset import RESISC45Dataset, CLASS_NAMES, NUM_CLASSES

# 中文类别名（与 web/app.py 保持一致）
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

def load_trained_model(model_class, weight_name, num_classes):
    """加载已训练的模型权重"""
    weight_path = os.path.join(_OUT_DIR, f"{weight_name}_best.pth")
    if not os.path.exists(weight_path):
        print(f"  [跳过] 权重不存在: {weight_path}")
        return None
    model = model_class(num_classes=num_classes, pretrained=False)
    state_dict = torch.load(weight_path, map_location=DEVICE, weights_only=True)
    model.load_state_dict(state_dict, strict=False)
    model.to(DEVICE)
    model.eval()
    params = count_parameters(model)
    print(f"  [加载] {weight_name:20s} | 参数量: {params/1e6:.2f}M | 权重: {os.path.getsize(weight_path)/1024/1024:.0f}MB")
    return model

@torch.no_grad()
def evaluate_model(model, loader):
    """在 DataLoader 上评估，返回标签、预测和 logits"""
    all_labels, all_preds, all_probs = [], [], []
    for x, y in loader:
        x = x.to(DEVICE)
        logits = model(x)
        probs = torch.softmax(logits, dim=1)
        preds = torch.argmax(logits, dim=1)
        all_labels.extend(y.cpu().tolist())
        all_preds.extend(preds.cpu().tolist())
        all_probs.extend(probs.cpu().numpy())
    return np.array(all_labels), np.array(all_preds), np.array(all_probs)

def plot_confusion_matrix(labels, preds, class_names, save_path, title="混淆矩阵"):
    """绘制混淆矩阵（只显示有错误的类别，否则45x45太大）"""
    cm = confusion_matrix(labels, preds)
    
    # 计算每个类别的准确率，找出表现最差的15个类别
    per_class_acc = cm.diagonal() / cm.sum(axis=1)
    worst_idx = np.argsort(per_class_acc)[:15]  # 最差的15类
    
    # 只针对这些类别绘制子混淆矩阵
    worst_idx = sorted(worst_idx)
    cm_sub = cm[np.ix_(worst_idx, worst_idx)]
    
    fig, axes = plt.subplots(1, 2, figsize=(20, 9))
    
    # 图1: 完整混淆矩阵（归一化热力图）
    cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    mask = np.eye(len(class_names), dtype=bool)
    
    im = axes[0].imshow(cm_norm, cmap='Blues', aspect='auto', vmin=0, vmax=1)
    axes[0].set_title(f'{title} - 完整 (45类)', fontsize=14, fontweight='bold')
    axes[0].set_xlabel('预测类别', fontsize=12)
    axes[0].set_ylabel('真实类别', fontsize=12)
    fig.colorbar(im, ax=axes[0], fraction=0.046, pad=0.04)
    
    # 图2: 最容易混淆的15个类别的混淆矩阵
    short_names = [f"{i}:{class_names[i][:10]}" for i in worst_idx]
    sns.heatmap(cm_sub, annot=True, fmt='d', cmap='OrRd', ax=axes[1],
                xticklabels=short_names, yticklabels=short_names,
                cbar_kws={'label': '样本数'})
    axes[1].set_title(f'{title} - Top-15 易混淆类别', fontsize=14, fontweight='bold')
    axes[1].set_xlabel('预测类别', fontsize=12)
    axes[1].set_ylabel('真实类别', fontsize=12)
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  [保存] {save_path}")
    
    # 返回类别准确率
    return {class_names[i]: float(per_class_acc[i]) for i in range(len(class_names))}

def plot_per_class_performance(class_names, class_names_cn, metrics_dict, save_path):
    """绘制各类别精确率、召回率、F1 对比柱状图"""
    labels = [f"{cn}\n({en[:8]})" for cn, en in zip(class_names_cn, class_names)]
    
    x = np.arange(len(labels))
    width = 0.25
    
    fig, ax = plt.subplots(figsize=(22, 8))
    
    ax.bar(x - width, [metrics_dict[c]['precision'] for c in class_names],
           width, label='精确率 (Precision)', color='#4ECDC4', alpha=0.85)
    ax.bar(x, [metrics_dict[c]['recall'] for c in class_names],
           width, label='召回率 (Recall)', color='#45B7D1', alpha=0.85)
    ax.bar(x + width, [metrics_dict[c]['f1'] for c in class_names],
           width, label='F1-Score', color='#96CEB4', alpha=0.85)
    
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45, ha='right', fontsize=7)
    ax.set_ylabel('分数', fontsize=12)
    ax.set_title('各类别性能对比 (Precision / Recall / F1)', fontsize=14, fontweight='bold')
    ax.legend(fontsize=11)
    ax.set_ylim(0, 1.1)
    ax.axhline(y=0.9, color='red', linestyle='--', alpha=0.3, label='90% 线')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  [保存] {save_path}")

def plot_model_comparison(results, save_path):
    """绘制模型对比柱状图"""
    names = [r['name'] for r in results]
    accs = [r['accuracy'] for r in results]
    precs = [r['precision_weighted'] for r in results]
    recs = [r['recall_weighted'] for r in results]
    f1s = [r['f1_weighted'] for r in results]
    params = [r['params_m'] for r in results]
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    colors = ['#4ECDC4', '#FF6B6B']
    
    # 左图：准确率对比
    metrics = [('Accuracy', accs), ('Precision', precs), ('Recall', recs), ('F1-Score', f1s)]
    bar_width = 0.3
    x = np.arange(len(metrics))
    for i, (name, vals) in enumerate(zip(names, zip(*[m[1] for m in metrics]))):
        offset = (i - 0.5) * bar_width
        axes[0].bar(x + offset, vals, bar_width, label=name, color=colors[i], alpha=0.85)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([m[0] for m in metrics], fontsize=12)
    axes[0].set_ylim(0, 1.1)
    axes[0].set_ylabel('分数', fontsize=12)
    axes[0].set_title('模型性能对比', fontsize=14, fontweight='bold')
    axes[0].legend(fontsize=10)
    for i in range(len(metrics)):        # 每个指标位置 (Accuracy, Precision, Recall, F1)
        for mi in range(len(names)):     # 每个模型 (CustomCNN, ViT)
            val = metrics[i][1][mi]      # 该指标下该模型的值
            offset = (mi - 0.5) * bar_width
            axes[0].text(i + offset, val + 0.02,
                        f'{val:.2%}', fontsize=8, fontweight='bold',
                        ha='center', color=colors[mi])
    
    # 右图：参数量对比
    axes[1].bar(names, params, color=colors, alpha=0.85, edgecolor='white', linewidth=1.5)
    axes[1].set_ylabel('参数量 (百万)', fontsize=12)
    axes[1].set_title('模型参数量对比', fontsize=14, fontweight='bold')
    for i, v in enumerate(params):
        axes[1].text(i, v + 0.5, f'{v:.2f}M', ha='center', fontsize=12, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  [保存] {save_path}")

def plot_category_accuracy_bar(class_names, class_names_cn, acc_dict, save_path):
    """绘制各类别准确率排序条形图"""
    sorted_items = sorted(acc_dict.items(), key=lambda x: x[1])
    names = [x[0] for x in sorted_items]
    accs = [x[1] for x in sorted_items]
    
    # 构建标签：中文 (英文)
    name_map = {en: cn for en, cn in zip(class_names, class_names_cn)}
    labels = [f"{name_map.get(n, n)} ({n})" for n in names]
    
    colors = ['#FF6B6B' if a < 0.7 else '#FFD93D' if a < 0.85 else '#6BCB77' for a in accs]
    
    fig, ax = plt.subplots(figsize=(12, 14))
    bars = ax.barh(range(len(labels)), accs, color=colors, edgecolor='white', linewidth=0.5)
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_xlabel('准确率', fontsize=12)
    ax.set_title('各类别准确率排序', fontsize=14, fontweight='bold')
    ax.set_xlim(0, 1.05)
    
    for i, (bar, acc) in enumerate(zip(bars, accs)):
        ax.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height()/2,
                f'{acc:.1%}', va='center', fontsize=7)
    
    # 添加图例
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor='#6BCB77', label='高准确率 (≥85%)'),
        Patch(facecolor='#FFD93D', label='中等准确率 (70-85%)'),
        Patch(facecolor='#FF6B6B', label='低准确率 (<70%)'),
    ]
    ax.legend(handles=legend_elements, loc='lower right', fontsize=9)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  [保存] {save_path}")

def plot_error_cases(labels, preds, probs, dataset, class_names_cn, num_samples=20, save_path=None):
    """
    找出错误分类样本并绘制成网格图
    每个样本显示：图像 + 真实标签 → 预测标签 (置信度)
    """
    errors_idx = np.where(labels != preds)[0]
    if len(errors_idx) == 0:
        print("  [提示] 无错误样本")
        return
    
    # 随机选取 num_samples 个
    if len(errors_idx) > num_samples:
        selected = np.random.choice(errors_idx, num_samples, replace=False)
    else:
        selected = errors_idx
    
    n_cols = 5
    n_rows = int(np.ceil(len(selected) / n_cols))
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols * 4, n_rows * 3.5))
    axes = axes.flatten()
    
    # 反归一化
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    
    for idx, ax_idx in enumerate(selected):
        ax = axes[idx]
        img_tensor, true_label = dataset[idx]
        # 反归一化
        img = img_tensor.permute(1, 2, 0).cpu().numpy()
        img = std * img + mean
        img = np.clip(img, 0, 1)
        
        pred_label = preds[ax_idx]
        confidence = probs[ax_idx][pred_label]
        
        ax.imshow(img)
        title = f"真实: {class_names_cn[true_label][:8]}\n预测: {class_names_cn[pred_label][:8]} ({confidence:.1%})"
        ax.set_title(title, fontsize=8, fontweight='bold',
                     color='#FF6B6B' if true_label != pred_label else 'green')
        ax.axis('off')
    
    # 隐藏多余的轴
    for j in range(len(selected), len(axes)):
        axes[j].axis('off')
    
    plt.suptitle('错误分类样本分析', fontsize=14, fontweight='bold', y=1.01)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"  [保存] {save_path}")
    plt.close()


def save_metrics_json(results, path):
    """保存评估指标为 JSON"""
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"  [保存] {path}")

def main():
    print("=" * 60)
    print("  NWPU-RESISC45 — 训练结果可视化")
    print("=" * 60)
    print(f"  设备: {DEVICE}")
    print(f"  测试集大小: {len(RESISC45Dataset('test', transform))} 张")
    print("=" * 60)
    
    # ── 加载数据 ────────────────────────────────────────────────
    print("\n[1/5] 加载测试数据...")
    test_ds = RESISC45Dataset("test", transform)
    test_ld = DataLoader(test_ds, BATCH_SIZE, num_workers=0, pin_memory=False)
    
    # ── 定义模型 ────────────────────────────────────────────────
    models_to_eval = [
        ("CustomCNN (NWPU)", CustomCNN, "CustomCNN_NWPU"),
        ("VisionTransformer (NWPU)", VisionTransformer, "ViT_NWPU"),
    ]
    
    results = []
    all_acc_dicts = {}
    
    for display_name, model_class, weight_name in models_to_eval:
        print(f"\n[2/5] 加载模型: {display_name} ...")
        model = load_trained_model(model_class, weight_name, NUM_CLASSES)
        if model is None:
            continue
        
        # ── 评估 ────────────────────────────────────────────────
        print(f"  推理中 ({len(test_ds)} 张, 设备: {DEVICE})...")
        import time as _tmod
        _t0 = _tmod.time()
        labels, preds, probs = evaluate_model(model, test_ld)
        _t1 = _tmod.time()
        print(f"  推理完成! 耗时: {_t1-_t0:.1f}s ({len(test_ds)/(_t1-_t0):.1f} 张/秒)")
        
        acc = accuracy_score(labels, preds)
        precision, recall, f1, _ = precision_recall_fscore_support(
            labels, preds, average='weighted')
        macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
            labels, preds, average='macro')
        
        print(f"  准确率: {acc:.2%} | 加权 F1: {f1:.4f} | Macro F1: {macro_f1:.4f}")
        
        # ── 各类别指标 ──────────────────────────────────────────
        per_prec, per_rec, per_f1, per_sup = precision_recall_fscore_support(
            labels, preds, labels=range(NUM_CLASSES))
        
        metrics_detail = {}
        for i, cls_name in enumerate(CLASS_NAMES):
            metrics_detail[cls_name] = {
                'precision': float(per_prec[i]),
                'recall': float(per_rec[i]),
                'f1': float(per_f1[i]),
                'support': int(per_sup[i]),
            }
        
        params_m = count_parameters(model) / 1e6
        
        result_entry = {
            'name': display_name,
            'accuracy': float(acc),
            'precision_weighted': float(precision),
            'recall_weighted': float(recall),
            'f1_weighted': float(f1),
            'precision_macro': float(macro_p),
            'recall_macro': float(macro_r),
            'f1_macro': float(macro_f1),
            'params_m': params_m,
            'per_class': metrics_detail,
        }
        results.append(result_entry)
        all_acc_dicts[display_name] = {
            CLASS_NAMES[i]: float(per_prec[i]) for i in range(NUM_CLASSES)
        }
        
        # ── 混淆矩阵 ────────────────────────────────────────────
        print(f"\n[3/5] 生成混淆矩阵: {display_name} ...")
        acc_dict = plot_confusion_matrix(
            labels, preds, CLASS_NAMES,
            os.path.join(_OUT_DIR, f'confusion_matrix_{display_name}.png'),
            title=f'混淆矩阵 - {display_name}'
        )
        
        # ── 类别准确率排序图 ────────────────────────────────────
        print(f"\n[4/5] 生成类别准确率排序图: {display_name} ...")
        plot_category_accuracy_bar(
            CLASS_NAMES, CLASS_NAMES_CN, acc_dict,
            os.path.join(_OUT_DIR, f'category_accuracy_{display_name}.png')
        )
        
        # ── 错误案例图 ───────────────────────────────────────────
        print(f"  [补充] 生成错误案例图: {display_name} ...")
        plot_error_cases(
            labels, preds, probs, test_ds, CLASS_NAMES_CN, num_samples=20,
            save_path=os.path.join(_OUT_DIR, f'error_cases_{display_name}.png')
        )
    
    # ── 模型对比 ────────────────────────────────────────────────
    if len(results) >= 2:
        print(f"\n[5/5] 生成模型对比图...")
        
        # 各类别性能对比
        plot_per_class_performance(
            CLASS_NAMES, CLASS_NAMES_CN,
            results[0]['per_class'],
            os.path.join(_OUT_DIR, 'per_class_performance_CustomCNN.png')
        )
        plot_per_class_performance(
            CLASS_NAMES, CLASS_NAMES_CN,
            results[1]['per_class'],
            os.path.join(_OUT_DIR, 'per_class_performance_VisionTransformer.png')
        )
        
        # 模型对比总结图
        plot_model_comparison(
            results,
            os.path.join(_OUT_DIR, 'model_comparison.png')
        )
        
        # 两个模型对比：各类别准确率差异
        fig, ax = plt.subplots(figsize=(14, 10))
        diff = {}
        for cls in CLASS_NAMES:
            diff[cls] = (results[1]['per_class'][cls]['precision'] - 
                        results[0]['per_class'][cls]['precision'])
        sorted_diff = sorted(diff.items(), key=lambda x: x[1])
        
        name_map = {en: cn for en, cn in zip(CLASS_NAMES, CLASS_NAMES_CN)}
        labels = [f"{name_map.get(n, n)} ({n})" for n, _ in sorted_diff]
        vals = [v for _, v in sorted_diff]
        colors = ['#FF6B6B' if v < 0 else '#4ECDC4' for v in vals]
        
        ax.barh(range(len(labels)), vals, color=colors, edgecolor='white', linewidth=0.5)
        ax.set_yticks(range(len(labels)))
        ax.set_yticklabels(labels, fontsize=8)
        ax.set_xlabel('ViT - CNN 精确率差异', fontsize=12)
        ax.set_title('ViT vs CNN 各类别精确率差异 (正值表示 ViT 更优)', fontsize=13, fontweight='bold')
        ax.axvline(x=0, color='gray', linestyle='-', linewidth=0.8)
        
        plt.tight_layout()
        plt.savefig(os.path.join(_OUT_DIR, 'model_comparison_per_class_diff.png'), dpi=150, bbox_inches='tight')
        plt.close()
        print(f"  [保存] {os.path.join(_OUT_DIR, 'model_comparison_per_class_diff.png')}")
    
    # ── 保存 JSON 指标 ─────────────────────────────────────────
    save_metrics_json({
        'models': results,
        'class_names': CLASS_NAMES,
        'class_names_cn': CLASS_NAMES_CN,
    }, os.path.join(_OUT_DIR, 'evaluation_results.json'))
    
    # ── 汇总 ────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("  可视化完成！生成的文件：")
    print("=" * 60)
    for r in results:
        print(f"  {r['name']:20s} | 准确率: {r['accuracy']:.2%} | F1: {r['f1_weighted']:.4f} | 参数量: {r['params_m']:.2f}M")
    print("=" * 60)
    print(f"  图表已保存至: {_OUT_DIR}")
    print("=" * 60)


if __name__ == "__main__":
    main()
