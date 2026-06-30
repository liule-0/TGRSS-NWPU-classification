"""
类别不平衡对比实验
比较：原始平衡数据 vs 类别不平衡数据 对模型性能的影响
"""
import os, sys, copy, json
import torch, torch.nn as nn, torch.optim as optim
from torch.utils.data import DataLoader, Subset
from torchvision import transforms
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'WenQuanYi Zen Hei', 'Noto Sans CJK SC', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
import numpy as np
from collections import Counter
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

_PROJ_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, _PROJ_ROOT)
_OUT_DIR = os.path.join(_PROJ_ROOT, 'output', 'compare_experiment')
os.makedirs(_OUT_DIR, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
IMG_SIZE, BATCH_SIZE, EPOCHS, LR = 224, 32, 20, 0.001

transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

from scripts.nwpu_dataset import RESISC45Dataset, CLASS_NAMES, NUM_CLASSES


class SimpleCNN(nn.Module):
    def __init__(self, num_classes=45):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(128, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(256, 512, 3, padding=1), nn.BatchNorm2d(512), nn.ReLU(), nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
            nn.Dropout(0.5), nn.Linear(512, 256), nn.ReLU(),
            nn.Dropout(0.3), nn.Linear(256, num_classes),
        )
    def forward(self, x):
        return self.classifier(self.features(x))


def train_and_eval(train_ds, val_ds, test_ds, name, epochs=EPOCHS):
    """训练模型并返回指标"""
    train_ld = DataLoader(train_ds, BATCH_SIZE, shuffle=True, num_workers=0)
    val_ld = DataLoader(val_ds, BATCH_SIZE, num_workers=0)
    test_ld = DataLoader(test_ds, BATCH_SIZE, num_workers=0)
    
    model = SimpleCNN(NUM_CLASSES).to(DEVICE)
    crit = nn.CrossEntropyLoss()
    opt = optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    
    best_acc, best_w = 0.0, None
    hist = {"train_loss": [], "val_acc": []}
    
    for ep in range(1, epochs+1):
        model.train()
        total_loss, total = 0, 0
        for x, y in train_ld:
            x, y = x.to(DEVICE), y.to(DEVICE)
            opt.zero_grad()
            loss = crit(model(x), y)
            loss.backward()
            opt.step()
            total_loss += loss.item() * x.size(0)
            total += x.size(0)
        sched.step()
        
        model.eval()
        preds, labs = [], []
        with torch.no_grad():
            for x, y in val_ld:
                x = x.to(DEVICE)
                preds.extend(torch.argmax(model(x), 1).cpu().tolist())
                labs.extend(y.tolist())
        val_acc = accuracy_score(labs, preds)
        hist["train_loss"].append(total_loss / max(total, 1))
        hist["val_acc"].append(val_acc)
        
        if val_acc > best_acc:
            best_acc = val_acc
            best_w = copy.deepcopy(model.state_dict())
        print(f"  [{name:12s}] Ep {ep:2d}: loss={total_loss/max(total,1):.4f}, val_acc={val_acc:.4f}")
    
    model.load_state_dict(best_w)
    
    # 测试
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for x, y in test_ld:
            x = x.to(DEVICE)
            all_preds.extend(torch.argmax(model(x), 1).cpu().tolist())
            all_labels.extend(y.tolist())
    test_acc = accuracy_score(all_labels, all_preds)
    test_f1 = f1_score(all_labels, all_preds, average='weighted')
    per_class_acc = {}
    for cls in range(NUM_CLASSES):
        mask = np.array(all_labels) == cls
        if mask.sum() > 0:
            per_class_acc[CLASS_NAMES[cls]] = np.mean(np.array(all_preds)[mask] == cls)
    
    return hist, test_acc, test_f1, per_class_acc


def main():
    print("=" * 60)
    print("  类别不平衡对比实验")
    print("  平衡数据 vs 不平衡数据")
    print("=" * 60)
    print(f"  设备: {DEVICE}")
    
    # ── 数据 ────────────────────────────────────────────────
    test_ds = RESISC45Dataset("test", transform)
    val_ds = RESISC45Dataset("val", transform)
    
    # 平衡版本
    print("\n[1/2] 加载平衡数据...")
    balanced_ds = RESISC45Dataset("train", transform, challenge=None)
    
    # 不平衡版本
    import os as _os
    if not _os.path.exists(_os.path.join(_PROJ_ROOT, 'data', 'resisc45-train-imbalanced.txt')):
        print("\n  不平衡 txt 不存在，先生成...")
        sys.path.insert(0, _PROJ_ROOT)
        import scripts.add_challenges as ac
        ac.main()
    print("\n[2/2] 加载不平衡数据...")
    imbalanced_ds = RESISC45Dataset("train", transform, challenge='imbalanced')
    
    # ── 训练和评估 ──────────────────────────────────────────
    hist_bal, acc_bal, f1_bal, per_class_bal = train_and_eval(balanced_ds, val_ds, test_ds, "平衡数据")
    print(f"\n  平衡数据 → 测试准确率: {acc_bal:.2%}, 加权 F1: {f1_bal:.4f}")
    
    hist_imb, acc_imb, f1_imb, per_class_imb = train_and_eval(imbalanced_ds, val_ds, test_ds, "不平衡数据")
    print(f"\n  不平衡数据 → 测试准确率: {acc_imb:.2%}, 加权 F1: {f1_imb:.4f}")
    
    # ── 对比图 ──────────────────────────────────────────────
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    # 左：训练损失
    axes[0].plot(hist_bal['train_loss'], 'o-', label='平衡数据', color='#4ECDC4', linewidth=2)
    axes[0].plot(hist_imb['train_loss'], 's--', label='不平衡数据', color='#FF6B6B', linewidth=2)
    axes[0].set_xlabel('Epoch', fontsize=12)
    axes[0].set_ylabel('训练损失', fontsize=12)
    axes[0].set_title('训练损失收敛对比', fontsize=13, fontweight='bold')
    axes[0].legend(fontsize=10)
    axes[0].grid(alpha=0.3)
    
    # 中：验证准确率
    axes[1].plot(hist_bal['val_acc'], 'o-', label='平衡数据', color='#4ECDC4', linewidth=2)
    axes[1].plot(hist_imb['val_acc'], 's--', label='不平衡数据', color='#FF6B6B', linewidth=2)
    axes[1].set_xlabel('Epoch', fontsize=12)
    axes[1].set_ylabel('验证准确率', fontsize=12)
    axes[1].set_title('验证准确率对比', fontsize=13, fontweight='bold')
    axes[1].legend(fontsize=10)
    axes[1].grid(alpha=0.3)
    
    # 右：最终指标对比
    x = np.arange(2)
    width = 0.3
    axes[2].bar(x[0], acc_bal, width, label='平衡数据', color='#4ECDC4', alpha=0.85)
    axes[2].bar(x[0]+width, acc_imb, width, label='不平衡数据', color='#FF6B6B', alpha=0.85)
    axes[2].bar(x[1], f1_bal, width, color='#4ECDC4', alpha=0.6)
    axes[2].bar(x[1]+width, f1_imb, width, color='#FF6B6B', alpha=0.6)
    axes[2].set_xticks(x + width/2)
    axes[2].set_xticklabels(['Accuracy', 'F1 (weighted)'], fontsize=11)
    for i, (bal, imb) in enumerate([(acc_bal, acc_imb), (f1_bal, f1_imb)]):
        axes[2].text(x[i], bal+0.01, f'{bal:.2%}', ha='center', fontsize=9, fontweight='bold', color='#4ECDC4')
        axes[2].text(x[i]+width, imb+0.01, f'{imb:.2%}', ha='center', fontsize=9, fontweight='bold', color='#FF6B6B')
    axes[2].set_ylim(0, 1.15)
    axes[2].set_title('最终测试指标对比', fontsize=13, fontweight='bold')
    axes[2].legend(fontsize=10)
    axes[2].grid(alpha=0.2, axis='y')
    
    plt.tight_layout()
    save_path = os.path.join(_OUT_DIR, 'compare_imbalance.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\n[保存] {save_path}")
    
    # ── 保存结果 ────────────────────────────────────────────
    result = {
        'experiment': '类别不平衡对比',
        'balanced': {'test_accuracy': float(acc_bal), 'f1_weighted': float(f1_bal)},
        'imbalanced': {'test_accuracy': float(acc_imb), 'f1_weighted': float(f1_imb)},
        'degradation': {
            'accuracy': float(acc_bal - acc_imb),
            'f1': float(f1_bal - f1_imb),
        }
    }
    with open(os.path.join(_OUT_DIR, 'compare_imbalance.json'), 'w') as f:
        json.dump(result, f, indent=2)
    
    print("\n" + "=" * 60)
    print("  结果汇总：")
    print(f"  平衡数据:    准确率={acc_bal:.2%}, F1={f1_bal:.4f}")
    print(f"  不平衡数据:  准确率={acc_imb:.2%}, F1={f1_imb:.4f}")
    print(f"  性能下降:    准确率-{(acc_bal-acc_imb)*100:.2f}pp, F1-{(f1_bal-f1_imb):.4f}")
    print("=" * 60)


if __name__ == "__main__":
    main()
