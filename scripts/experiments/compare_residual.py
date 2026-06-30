"""
残差连接对比实验
比较：有残差连接的 CNN (ResNet18) vs 无残差连接的 Plain CNN
"""
import os, sys, copy, time, json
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


# ─── 模型 A：有残差连接的 CNN（ResNet18）─────────────────────
class ResNetWithResidual(nn.Module):
    """使用预训练 ResNet18（含残差连接）"""
    def __init__(self, num_classes=45):
        super().__init__()
        import torchvision
        self.backbone = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1)
        in_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(in_features, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes),
        )
    def forward(self, x):
        return self.backbone(x)


# ─── 模型 B：无残差连接的 Plain CNN ──────────────────────────
class PlainCNN(nn.Module):
    """简单 CNN，无残差连接，但含 Conv + BN + Pool"""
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


def train_quick(model, loader, val_loader, name, epochs=EPOCHS):
    """快速训练模型用于对比"""
    crit = nn.CrossEntropyLoss()
    opt = optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    best_acc, best_w, hist = 0.0, None, {"train_loss": [], "val_acc": []}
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
        # 验证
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
    return model, hist, best_acc


@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    preds, labels = [], []
    for x, y in loader:
        x = x.to(DEVICE)
        preds.extend(torch.argmax(model(x), 1).cpu().tolist())
        labels.extend(y.tolist())
    return accuracy_score(labels, preds)


def main():
    print("=" * 60)
    print("  残差连接对比实验")
    print("  ResNet18 (有残差) vs PlainCNN (无残差)")
    print("=" * 60)
    print(f"  设备: {DEVICE}")
    
    # 数据 — 用子集加速
    full_train = RESISC45Dataset("train", transform)
    full_test = RESISC45Dataset("test", transform)
    # 取子集：每类取少量样本
    indices = []
    from collections import defaultdict
    cls_indices = defaultdict(list)
    for i, (_, label) in enumerate(full_train.samples):
        cls_indices[label].append(i)
    for cls_id in range(NUM_CLASSES):
        indices.extend(cls_indices[cls_id][:20])  # 每类20张 = 900张训练
    train_sub = Subset(full_train, indices)
    train_ld = DataLoader(train_sub, BATCH_SIZE, shuffle=True, num_workers=0)
    test_ld = DataLoader(full_test, BATCH_SIZE, num_workers=0)
    
    results = []
    
    # ─── 模型 A：有残差 ────────────────────────────────────────
    print("\n[1/2] 有残差连接 (ResNet18)...")
    model_res = ResNetWithResidual(NUM_CLASSES).to(DEVICE)
    # 尝试加载已有权重
    weight_path = os.path.join(_PROJ_ROOT, 'output', 'CustomCNN_NWPU_best.pth')
    if os.path.exists(weight_path):
        state = torch.load(weight_path, map_location=DEVICE, weights_only=True)
        model_res.load_state_dict(state, strict=False)
        print("  → 使用已有训练权重")
    else:
        print("  → 从头训练")
        model_res, hist_res, acc_res = train_quick(model_res, train_ld, test_ld, "ResNet18")
    test_acc_res = evaluate(model_res, test_ld)
    print(f"  测试准确率: {test_acc_res:.2%}")
    
    # ─── 模型 B：无残差 ────────────────────────────────────────
    print("\n[2/2] 无残差连接 (PlainCNN)...")
    model_plain = PlainCNN(NUM_CLASSES).to(DEVICE)
    model_plain, hist_plain, acc_plain = train_quick(model_plain, train_ld, test_ld, "PlainCNN")
    test_acc_plain = evaluate(model_plain, test_ld)
    print(f"  测试准确率: {test_acc_plain:.2%}")
    
    # ─── 对比图 ────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # 左：验证准确率曲线
    if 'hist_res' in dir():
        axes[0].plot(hist_res['val_acc'], 'o-', label='ResNet18 (有残差)', color='#4ECDC4', linewidth=2)
    axes[0].plot(hist_plain['val_acc'], 's--', label='PlainCNN (无残差)', color='#FF6B6B', linewidth=2)
    axes[0].set_xlabel('Epoch', fontsize=12)
    axes[0].set_ylabel('验证准确率', fontsize=12)
    axes[0].set_title('验证准确率对比', fontsize=14, fontweight='bold')
    axes[0].legend(fontsize=11)
    axes[0].grid(alpha=0.3)
    
    # 右：最终测试准确率柱状图
    accs = [test_acc_res, test_acc_plain]
    names = ['ResNet18\n(有残差)', 'PlainCNN\n(无残差)']
    colors = ['#4ECDC4', '#FF6B6B']
    bars = axes[1].bar(names, accs, color=colors, alpha=0.85, edgecolor='white', linewidth=1.5)
    for bar, acc in zip(bars, accs):
        axes[1].text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.01,
                    f'{acc:.2%}', ha='center', fontsize=12, fontweight='bold')
    axes[1].set_ylabel('测试准确率', fontsize=12)
    axes[1].set_title('最终测试准确率对比', fontsize=14, fontweight='bold')
    axes[1].set_ylim(0, 1.1)
    
    plt.tight_layout()
    save_path = os.path.join(_OUT_DIR, 'compare_residual.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\n[保存] {save_path}")
    
    # ─── 保存结果 ──────────────────────────────────────────────
    result = {
        'experiment': '残差连接对比',
        'model_with_residual': {'name': 'ResNet18', 'test_accuracy': float(test_acc_res)},
        'model_without_residual': {'name': 'PlainCNN', 'test_accuracy': float(test_acc_plain)},
    }
    with open(os.path.join(_OUT_DIR, 'compare_residual.json'), 'w') as f:
        json.dump(result, f, indent=2)
    
    print("\n" + "=" * 60)
    print(f"  有残差: {test_acc_res:.2%}  |  无残差: {test_acc_plain:.2%}")
    print(f"  提升: {(test_acc_res - test_acc_plain)*100:.2f} 个百分点")
    print("=" * 60)


if __name__ == "__main__":
    main()
