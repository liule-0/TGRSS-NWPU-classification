"""
学习率调度器对比实验
比较：CosineAnnealingLR vs StepLR vs 固定学习率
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
IMG_SIZE, BATCH_SIZE, EPOCHS, LR = 224, 32, 20, 0.001

transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

from scripts.nwpu_dataset import RESISC45Dataset, CLASS_NAMES, NUM_CLASSES


class SimpleCNN(nn.Module):
    """基准 CNN 结构（用于对比调度器）"""
    def __init__(self, num_classes=45):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(128, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(), nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
            nn.Dropout(0.5), nn.Linear(256, num_classes),
        )
    def forward(self, x):
        return self.classifier(self.features(x))


def train_with_scheduler(scheduler_name, scheduler_fn, epochs=EPOCHS):
    """使用指定调度器训练模型"""
    full_train = RESISC45Dataset("train", transform)
    full_test = RESISC45Dataset("test", transform)
    from collections import defaultdict
    cls_indices = defaultdict(list)
    for i, (_, label) in enumerate(full_train.samples):
        cls_indices[label].append(i)
    indices = []
    for cls_id in range(NUM_CLASSES):
        indices.extend(cls_indices[cls_id][:15])  # 每类15张
    train_ld = DataLoader(Subset(full_train, indices), BATCH_SIZE, shuffle=True, num_workers=0)
    test_ld = DataLoader(full_test, BATCH_SIZE, num_workers=0)
    
    model = SimpleCNN(NUM_CLASSES).to(DEVICE)
    crit = nn.CrossEntropyLoss()
    opt = optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    sched = scheduler_fn(opt)
    
    hist = {"train_loss": [], "val_acc": [], "lr": []}
    best_acc, best_w = 0.0, None
    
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
        
        current_lr = opt.param_groups[0]['lr']
        if sched:
            sched.step()
        
        model.eval()
        preds, labs = [], []
        with torch.no_grad():
            for x, y in test_ld:
                x = x.to(DEVICE)
                preds.extend(torch.argmax(model(x), 1).cpu().tolist())
                labs.extend(y.tolist())
        val_acc = accuracy_score(labs, preds)
        hist["train_loss"].append(total_loss/total)
        hist["val_acc"].append(val_acc)
        hist["lr"].append(current_lr)
        
        if val_acc > best_acc:
            best_acc = val_acc
            best_w = copy.deepcopy(model.state_dict())
        
        print(f"  [{scheduler_name:20s}] Ep {ep:2d}: loss={total_loss/total:.4f}, "
              f"val_acc={val_acc:.4f}, lr={current_lr:.6f}")
    
    model.load_state_dict(best_w)
    return hist, best_acc


def main():
    print("=" * 60)
    print("  学习率调度器对比实验")
    print("=" * 60)
    print(f"  设备: {DEVICE}")
    
    # ─── 定义 3 种调度器 ──────────────────────────────────────
    schedulers = {
        "CosineAnnealingLR": lambda opt: optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS),
        "StepLR(step=5)": lambda opt: optim.lr_scheduler.StepLR(opt, step_size=5, gamma=0.5),
        "固定学习率": lambda opt: None,  # 无调度器
    }
    
    results = {}
    histories = {}
    
    for name, sched_fn in schedulers.items():
        print(f"\n[{list(schedulers.keys()).index(name)+1}/{len(schedulers)}] {name}")
        hist, best_acc = train_with_scheduler(name, sched_fn)
        histories[name] = hist
        results[name] = {
            'best_val_acc': float(best_acc),
            'final_val_acc': float(hist['val_acc'][-1]),
        }
    
    # ─── 对比图 ────────────────────────────────────────────────
    colors = {'CosineAnnealingLR': '#4ECDC4', 'StepLR(step=5)': '#45B7D1', '固定学习率': '#FF6B6B'}
    styles = {'CosineAnnealingLR': 'o-', 'StepLR(step=5)': 's--', '固定学习率': '^:'}
    
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    for name in schedulers.keys():
        h = histories[name]
        # 左：学习率曲线
        axes[0].plot(h['lr'], styles[name], label=name, color=colors[name], linewidth=2)
        # 中：训练损失
        axes[1].plot(h['train_loss'], styles[name], label=name, color=colors[name], linewidth=2)
        # 右：验证准确率
        axes[2].plot(h['val_acc'], styles[name], label=name, color=colors[name], linewidth=2)
    
    axes[0].set_xlabel('Epoch', fontsize=12)
    axes[0].set_ylabel('学习率', fontsize=12)
    axes[0].set_title('学习率变化曲线', fontsize=14, fontweight='bold')
    axes[0].legend(fontsize=9)
    axes[0].grid(alpha=0.3)
    
    axes[1].set_xlabel('Epoch', fontsize=12)
    axes[1].set_ylabel('训练损失', fontsize=12)
    axes[1].set_title('训练损失收敛对比', fontsize=14, fontweight='bold')
    axes[1].legend(fontsize=9)
    axes[1].grid(alpha=0.3)
    
    axes[2].set_xlabel('Epoch', fontsize=12)
    axes[2].set_ylabel('验证准确率', fontsize=12)
    axes[2].set_title('验证准确率对比', fontsize=14, fontweight='bold')
    axes[2].legend(fontsize=9)
    axes[2].grid(alpha=0.3)
    
    plt.tight_layout()
    save_path = os.path.join(_OUT_DIR, 'compare_schedulers.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\n[保存] {save_path}")
    
    # ─── 保存结果 ──────────────────────────────────────────────
    with open(os.path.join(_OUT_DIR, 'compare_schedulers.json'), 'w') as f:
        json.dump(results, f, indent=2)
    
    print("\n" + "=" * 60)
    print("  调度器对比结果汇总：")
    for name, r in results.items():
        print(f"  {name:20s} → 最佳验证准确率: {r['best_val_acc']:.2%}")
    print("=" * 60)


if __name__ == "__main__":
    main()
