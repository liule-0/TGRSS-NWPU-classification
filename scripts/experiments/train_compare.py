"""
主对比实验：CustomCNN vs VisionTransformer
复用已有训练权重，在测试集上全面对比
"""
import os, sys, json
import torch, torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'WenQuanYi Zen Hei', 'Noto Sans CJK SC', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
import numpy as np
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support,
                             confusion_matrix, classification_report)

_PROJ_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, _PROJ_ROOT)
_OUT_DIR = os.path.join(_PROJ_ROOT, 'output', 'compare_experiment')
os.makedirs(_OUT_DIR, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
IMG_SIZE, BATCH_SIZE = 224, 32

transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

from models.torch_models import CustomCNN, VisionTransformer, count_parameters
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


@torch.no_grad()
def evaluate(model, loader):
    model.eval()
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


def main():
    print("=" * 60)
    print("  CustomCNN vs VisionTransformer — 主对比实验")
    print("=" * 60)
    print(f"  设备: {DEVICE}")
    
    # 数据
    test_ds = RESISC45Dataset("test", transform)
    test_ld = DataLoader(test_ds, BATCH_SIZE, num_workers=0, pin_memory=False)
    print(f"  测试集: {len(test_ds)} 张\n")
    
    # ─── 模型配置 ──────────────────────────────────────────────
    models_config = [
        ("CustomCNN (NWPU)", CustomCNN, "CustomCNN_NWPU_best.pth"),
        ("VisionTransformer (NWPU)", VisionTransformer, "ViT_NWPU_best.pth"),
    ]
    
    all_results = []
    
    for display_name, model_class, weight_name in models_config:
        weight_path = os.path.join(_PROJ_ROOT, 'output', weight_name)
        if not os.path.exists(weight_path):
            print(f"  [跳过] {weight_name} 不存在")
            continue
        
        print(f"[{display_name}]")
        print(f"  加载权重: {weight_name} ({os.path.getsize(weight_path)/1024/1024:.0f}MB)")
        
        model = model_class(num_classes=NUM_CLASSES, pretrained=False).to(DEVICE)
        state = torch.load(weight_path, map_location=DEVICE, weights_only=True)
        model.load_state_dict(state, strict=False)
        model.eval()
        
        params_m = count_parameters(model) / 1e6
        print(f"  参数量: {params_m:.2f}M")
        
        # 推理
        labels, preds, probs = evaluate(model, test_ld)
        acc = accuracy_score(labels, preds)
        precision, recall, f1, _ = precision_recall_fscore_support(
            labels, preds, average='weighted')
        macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
            labels, preds, average='macro')
        
        per_prec, per_rec, per_f1, per_sup = precision_recall_fscore_support(
            labels, preds, labels=range(NUM_CLASSES))
        
        print(f"  准确率: {acc:.2%}")
        print(f"  加权 F1: {f1:.4f} | Macro F1: {macro_f1:.4f}")
        print()
        
        # 构建 per_class 字典
        per_class = {}
        for i, cls in enumerate(CLASS_NAMES):
            per_class[cls] = {
                'precision': float(per_prec[i]),
                'recall': float(per_rec[i]),
                'f1': float(per_f1[i]),
                'support': int(per_sup[i]),
            }
        
        all_results.append({
            'name': display_name,
            'accuracy': float(acc),
            'precision_weighted': float(precision),
            'recall_weighted': float(recall),
            'f1_weighted': float(f1),
            'precision_macro': float(macro_p),
            'recall_macro': float(macro_r),
            'f1_macro': float(macro_f1),
            'params_m': params_m,
            'per_class': per_class,
        })
    
    # ─── 生成对比图 ────────────────────────────────────────────
    if len(all_results) == 2:
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))
        colors = ['#4ECDC4', '#FF6B6B']
        
        # 图1：主要指标对比
        metrics_names = ['Accuracy', 'Precision\n(weighted)', 'Recall\n(weighted)', 'F1\n(weighted)']
        x = np.arange(len(metrics_names))
        bar_width = 0.3
        for i, r in enumerate(all_results):
            vals = [r['accuracy'], r['precision_weighted'], r['recall_weighted'], r['f1_weighted']]
            offset = (i - 0.5) * bar_width
            axes[0].bar(x + offset, vals, bar_width, label=r['name'], color=colors[i], alpha=0.85)
            for j, v in enumerate(vals):
                axes[0].text(j + offset, v + 0.01, f'{v:.2%}', ha='center', fontsize=7, fontweight='bold', color=colors[i])
        axes[0].set_xticks(x)
        axes[0].set_xticklabels(metrics_names, fontsize=10)
        axes[0].set_ylim(0, 1.15)
        axes[0].set_title('模型性能指标对比', fontsize=14, fontweight='bold')
        axes[0].legend(fontsize=9)
        axes[0].grid(alpha=0.2, axis='y')
        
        # 图2：参数量对比
        names = [r['name'].replace(' (NWPU)', '') for r in all_results]
        params = [r['params_m'] for r in all_results]
        bars = axes[1].bar(names, params, color=colors, alpha=0.85, edgecolor='white', linewidth=1.5)
        for bar, v in zip(bars, params):
            axes[1].text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.5,
                        f'{v:.2f}M', ha='center', fontsize=12, fontweight='bold')
        axes[1].set_ylabel('参数量 (百万)', fontsize=12)
        axes[1].set_title('模型参数量对比', fontsize=14, fontweight='bold')
        
        # 图3：Macro F1 vs Weighted F1
        metrics_2 = ['F1 (weighted)', 'F1 (macro)']
        x2 = np.arange(len(metrics_2))
        for i, r in enumerate(all_results):
            vals = [r['f1_weighted'], r['f1_macro']]
            offset = (i - 0.5) * bar_width
            axes[2].bar(x2 + offset, vals, bar_width, label=r['name'], color=colors[i], alpha=0.85)
            for j, v in enumerate(vals):
                axes[2].text(j + offset, v + 0.005, f'{v:.4f}', ha='center', fontsize=8, fontweight='bold', color=colors[i])
        axes[2].set_xticks(x2)
        axes[2].set_xticklabels(metrics_2, fontsize=10)
        axes[2].set_ylim(0, 1.15)
        axes[2].set_title('F1-Score 对比', fontsize=14, fontweight='bold')
        axes[2].legend(fontsize=9)
        axes[2].grid(alpha=0.2, axis='y')
        
        plt.tight_layout()
        save_path = os.path.join(_OUT_DIR, 'train_compare.png')
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"[保存] {save_path}")
    
    # ─── 保存 JSON ────────────────────────────────────────────
    output = {
        'experiment': 'CustomCNN vs VisionTransformer 主对比',
        'models': all_results,
        'class_names': CLASS_NAMES,
        'class_names_cn': CLASS_NAMES_CN,
    }
    with open(os.path.join(_OUT_DIR, 'train_compare.json'), 'w', encoding='utf-8') as f:
        json.dump(output, f, ensure_ascii=False, indent=2)
    
    # ─── 汇总 ──────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("  主对比实验完成！")
    print("=" * 60)
    for r in all_results:
        print(f"  {r['name']:25s}")
        print(f"    准确率:      {r['accuracy']:.2%}")
        print(f"    加权 F1:     {r['f1_weighted']:.4f}")
        print(f"    Macro F1:    {r['f1_macro']:.4f}")
        print(f"    参数量:      {r['params_m']:.2f}M")
    if len(all_results) == 2:
        acc_diff = all_results[0]['accuracy'] - all_results[1]['accuracy']
        print(f"\n  准确率差异: {acc_diff*100:+.2f} 个百分点")
    print("=" * 60)


if __name__ == "__main__":
    main()
