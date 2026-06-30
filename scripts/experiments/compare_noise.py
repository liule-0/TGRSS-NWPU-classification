"""
噪声标注对比实验
比较：原始干净数据 vs 含噪声标注数据 对模型性能的影响
"""
import os, sys, copy, json
import torch, torch.nn as nn, torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import transforms
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'WenQuanYi Zen Hei', 'Noto Sans CJK SC', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
import numpy as np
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
    
    return hist, test_acc, test_f1


def main():
    print("=" * 60)
    print("  噪声标注对比实验")
    print("  干净数据 vs 含噪声标注数据")
    print("=" * 60)
    print(f"  设备: {DEVICE}")
    
    # ── 数据 ────────────────────────────────────────────────
    test_ds = RESISC45Dataset("test", transform)
    val_ds = RESISC45Dataset("val", transform)
    
    # 干净版本
    print("\n[1/2] 加载干净数据...")
    clean_ds = RESISC45Dataset("train", transform, challenge=None)
    
    # 噪声版本
    import os as _os
    if not _os.path.exists(_os.path.join(_PROJ_ROOT, 'data', 'resisc45-train-noisy.txt')):
        print("\n  噪声 txt 不存在，先生成...")
        sys.path.insert(0, _PROJ_ROOT)
        import scripts.add_challenges as ac
        ac.main()
    print("\n[2/2] 加载噪声标注数据...")
    noisy_ds = RESISC45Dataset("train", transform, challenge='noisy')
    
    # ── 训练和评估 ──────────────────────────────────────────
    hist_clean, acc_clean, f1_clean = train_and_eval(clean_ds, val_ds, test_ds, "干净数据")
    print(f"\n  干净数据 → 测试准确率: {acc_clean:.2%}, 加权 F1: {f1_clean:.4f}")
    
    hist_noisy, acc_noisy, f1_noisy = train_and_eval(noisy_ds, val_ds, test_ds, "含噪声")
    print(f"\n  含噪声 → 测试准确率: {acc_noisy:.2%}, 加权 F1: {f1_noisy:.4f}")
    
    # ── 对比图 ──────────────────────────────────────────────
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    # 左：训练损失
    axes[0].plot(hist_clean['train_loss'], 'o-', label='干净数据', color='#4ECDC4', linewidth=2)
    axes[0].plot(hist_noisy['train_loss'], 's--', label='含噪声(25%)', color='#FF6B6B', linewidth=2)
    axes[0].set_xlabel('Epoch', fontsize=12)
    axes[0].set_ylabel('训练损失', fontsize=12)
    axes[0].set_title('训练损失收敛对比', fontsize=13, fontweight='bold')
    axes[0].legend(fontsize=10)
    axes[0].grid(alpha=0.3)
    
    # 中：验证准确率
    axes[1].plot(hist_clean['val_acc'], 'o-', label='干净数据', color='#4ECDC4', linewidth=2)
    axes[1].plot(hist_noisy['val_acc'], 's--', label='含噪声(25%)', color='#FF6B6B', linewidth=2)
    axes[1].set_xlabel('Epoch', fontsize=12)
    axes[1].set_ylabel('验证准确率', fontsize=12)
    axes[1].set_title('验证准确率对比', fontsize=13, fontweight='bold')
    axes[1].legend(fontsize=10)
    axes[1].grid(alpha=0.3)
    
    # 右：最终指标
    x = np.arange(2)
    width = 0.3
    axes[2].bar(x[0], acc_clean, width, label='干净数据', color='#4ECDC4', alpha=0.85)
    axes[2].bar(x[0]+width, acc_noisy, width, label='含噪声(25%)', color='#FF6B6B', alpha=0.85)
    axes[2].bar(x[1], f1_clean, width, color='#4ECDC4', alpha=0.6)
    axes[2].bar(x[1]+width, f1_noisy, width, color='#FF6B6B', alpha=0.6)
    axes[2].set_xticks(x + width/2)
    axes[2].set_xticklabels(['Accuracy', 'F1 (weighted)'], fontsize=11)
    for i, (clean, noisy) in enumerate([(acc_clean, acc_noisy), (f1_clean, f1_noisy)]):
        axes[2].text(x[i], clean+0.01, f'{clean:.2%}', ha='center', fontsize=9, fontweight='bold', color='#4ECDC4')
        axes[2].text(x[i]+width, noisy+0.01, f'{noisy:.2%}', ha='center', fontsize=9, fontweight='bold', color='#FF6B6B')
    axes[2].set_ylim(0, 1.15)
    axes[2].set_title('最终测试指标对比', fontsize=13, fontweight='bold')
    axes[2].legend(fontsize=10)
    axes[2].grid(alpha=0.2, axis='y')
    
    plt.tight_layout()
    save_path = os.path.join(_OUT_DIR, 'compare_noise.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\n[保存] {save_path}")
    
    # ── 保存结果 ────────────────────────────────────────────
    result = {
        'experiment': '噪声标注对比',
        'noise_rate': 0.25,
        'clean': {'test_accuracy': float(acc_clean), 'f1_weighted': float(f1_clean)},
        'noisy': {'test_accuracy': float(acc_noisy), 'f1_weighted': float(f1_noisy)},
        'degradation': {
            'accuracy': float(acc_clean - acc_noisy),
            'f1': float(f1_clean - f1_noisy),
        }
    }
    with open(os.path.join(_OUT_DIR, 'compare_noise.json'), 'w') as f:
        json.dump(result, f, indent=2)
    
    print("\n" + "=" * 60)
    print("  结果汇总：")
    print(f"  干净数据:    准确率={acc_clean:.2%}, F1={f1_clean:.4f}")
    print(f"  含噪声(25%): 准确率={acc_noisy:.2%}, F1={f1_noisy:.4f}")
    print(f"  性能下降:    准确率-{(acc_clean-acc_noisy)*100:.2f}pp, F1-{(f1_clean-f1_noisy):.4f}")
    print("=" * 60)


if __name__ == "__main__":
    main()
