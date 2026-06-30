"""
归一化对比实验（Batch Normalization）
比较：有 BN 层的 CNN vs 无 BN 层的 CNN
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
from sklearn.metrics import accuracy_score

_PROJ_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, _PROJ_ROOT)
_OUT_DIR = os.path.join(_PROJ_ROOT, 'output', 'compare_experiment')
os.makedirs(_OUT_DIR, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
IMG_SIZE, BATCH_SIZE, EPOCHS, LR = 224, 32, 15, 0.001

transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

from scripts.nwpu_dataset import RESISC45Dataset, CLASS_NAMES, NUM_CLASSES


# ─── 模型 A：含 BN 层 ───────────────────────────────────────
class CNNWithBN(nn.Module):
    """卷积 + BN + ReLU + Pool"""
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


# ─── 模型 B：不含 BN 层 ─────────────────────────────────────
class CNNWithoutBN(nn.Module):
    """卷积 + ReLU + Pool（无 BN）"""
    def __init__(self, num_classes=45):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(128, 256, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(256, 512, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
            nn.Dropout(0.5), nn.Linear(512, 256), nn.ReLU(),
            nn.Dropout(0.3), nn.Linear(256, num_classes),
        )
    def forward(self, x):
        return self.classifier(self.features(x))


def train_and_eval(model, loader, val_loader, name, epochs=EPOCHS):
    """训练并返回历史曲线"""
    crit = nn.CrossEntropyLoss()
    opt = optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    hist = {"train_loss": [], "val_acc": []}
    best_acc, best_w = 0.0, None
    for ep in range(1, epochs+1):
        model.train()
        total_loss, total = 0, 0
        for x, y in loader:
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
            for x, y in val_loader:
                x = x.to(DEVICE)
                preds.extend(torch.argmax(model(x), 1).cpu().tolist())
                labs.extend(y.tolist())
        val_acc = accuracy_score(labs, preds)
        hist["train_loss"].append(total_loss/total)
        hist["val_acc"].append(val_acc)
        if val_acc > best_acc:
            best_acc = val_acc
            best_w = copy.deepcopy(model.state_dict())
        print(f"  [{name}] Ep {ep}: loss={total_loss/total:.4f}, val_acc={val_acc:.4f}")
    model.load_state_dict(best_w)
    
    # 测试集评估
    model.eval()
    preds, labs = [], []
    with torch.no_grad():
        for x, y in val_loader:
            x = x.to(DEVICE)
            preds.extend(torch.argmax(model(x), 1).cpu().tolist())
            labs.extend(y.tolist())
    test_acc = accuracy_score(labs, preds)
    return hist, test_acc


def main():
    print("=" * 60)
    print("  Batch Normalization 对比实验")
    print("  CNN+BN vs CNN (无 BN)")
    print("=" * 60)
    print(f"  设备: {DEVICE}")
    
    # 数据子集（加速训练）
    full_train = RESISC45Dataset("train", transform)
    full_test = RESISC45Dataset("test", transform)
    from collections import defaultdict
    cls_indices = defaultdict(list)
    for i, (_, label) in enumerate(full_train.samples):
        cls_indices[label].append(i)
    indices = []
    for cls_id in range(NUM_CLASSES):
        indices.extend(cls_indices[cls_id][:20])
    train_sub = Subset(full_train, indices)
    train_ld = DataLoader(train_sub, BATCH_SIZE, shuffle=True, num_workers=0)
    test_ld = DataLoader(full_test, BATCH_SIZE, num_workers=0)
    
    # ─── 模型 A：有 BN ────────────────────────────────────────
    print("\n[1/2] 含 Batch Normalization 的 CNN...")
    model_a = CNNWithBN(NUM_CLASSES).to(DEVICE)
    hist_a, acc_a = train_and_eval(model_a, train_ld, test_ld, "CNN+BN")
    print(f"  测试准确率: {acc_a:.2%}")
    
    # ─── 模型 B：无 BN ────────────────────────────────────────
    print("\n[2/2] 不含 Batch Normalization 的 CNN...")
    model_b = CNNWithoutBN(NUM_CLASSES).to(DEVICE)
    hist_b, acc_b = train_and_eval(model_b, train_ld, test_ld, "CNN(no BN)")
    print(f"  测试准确率: {acc_b:.2%}")
    
    # ─── 对比图 ────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # 左：训练损失曲线
    axes[0].plot(hist_a['train_loss'], 'o-', label='CNN+BN', color='#4ECDC4', linewidth=2)
    axes[0].plot(hist_b['train_loss'], 's--', label='CNN(no BN)', color='#FF6B6B', linewidth=2)
    axes[0].set_xlabel('Epoch', fontsize=12)
    axes[0].set_ylabel('训练损失', fontsize=12)
    axes[0].set_title('训练损失收敛对比', fontsize=14, fontweight='bold')
    axes[0].legend(fontsize=11)
    axes[0].grid(alpha=0.3)
    
    # 右：验证准确率曲线 + 最终对比
    axes[1].plot(hist_a['val_acc'], 'o-', label='CNN+BN', color='#4ECDC4', linewidth=2)
    axes[1].plot(hist_b['val_acc'], 's--', label='CNN(no BN)', color='#FF6B6B', linewidth=2)
    axes[1].set_xlabel('Epoch', fontsize=12)
    axes[1].set_ylabel('验证准确率', fontsize=12)
    axes[1].set_title('验证准确率对比', fontsize=14, fontweight='bold')
    axes[1].legend(fontsize=11)
    axes[1].grid(alpha=0.3)
    
    plt.tight_layout()
    save_path = os.path.join(_OUT_DIR, 'compare_normalization.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\n[保存] {save_path}")
    
    # ─── 保存结果 ──────────────────────────────────────────────
    result = {
        'experiment': 'Batch Normalization 对比',
        'model_with_BN': {'name': 'CNN+BN', 'test_accuracy': float(acc_a)},
        'model_without_BN': {'name': 'CNN(no BN)', 'test_accuracy': float(acc_b)},
    }
    with open(os.path.join(_OUT_DIR, 'compare_normalization.json'), 'w') as f:
        json.dump(result, f, indent=2)
    
    print("\n" + "=" * 60)
    print(f"  含 BN: {acc_a:.2%}  |  不含 BN: {acc_b:.2%}")
    print(f"  差异: {(acc_a - acc_b)*100:+.2f} 个百分点")
    print("=" * 60)


if __name__ == "__main__":
    main()
