"""
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
训练 CNN + LSTM 混合架构
将 ResNet18 空间特征图视为序列，用双向 LSTM 建模空间依赖
"""
import os, sys, time, copy, json
import torch, torch.nn as nn, torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import transforms
from sklearn.metrics import accuracy_score, classification_report
import matplotlib.pyplot as plt, seaborn as sns
from tqdm import tqdm
from models.torch_models import CNNWithLSTM, count_parameters
from scripts.nwpu_dataset import RESISC45Dataset, CLASS_NAMES, NUM_CLASSES

_OUT_DIR = os.path.join(os.path.dirname(__file__), '..', 'output')
os.makedirs(_OUT_DIR, exist_ok=True)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

IMG_SIZE, BATCH_SIZE, EPOCHS, LR = 224, 64, 50, 0.001

train_tf = transforms.Compose([
    transforms.Resize((IMG_SIZE,IMG_SIZE)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandAugment(num_ops=2, magnitude=9),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
])
eval_tf = transforms.Compose([
    transforms.Resize((IMG_SIZE,IMG_SIZE)), transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
])

def train_epoch(model, loader, crit, opt):
    model.train(); total_loss, preds, labels = 0, [], []
    for x, y in tqdm(loader, desc="  Train", leave=False):
        x, y = x.to(DEVICE), y.to(DEVICE)
        opt.zero_grad(); loss = crit(model(x), y)
        loss.backward(); opt.step()
        total_loss += loss.item() * len(x)
        preds.extend(model(x).argmax(1).cpu().numpy())
        labels.extend(y.cpu().numpy())
    return total_loss / len(loader.dataset), accuracy_score(labels, preds)

def evaluate(model, loader, crit):
    model.eval(); total_loss, preds, labels = 0, [], []
    with torch.no_grad():
        for x, y in tqdm(loader, desc="  Eval", leave=False):
            x, y = x.to(DEVICE), y.to(DEVICE)
            out = model(x); loss = crit(out, y)
            total_loss += loss.item() * len(x)
            preds.extend(out.argmax(1).cpu().numpy())
            labels.extend(y.cpu().numpy())
    return total_loss / len(loader.dataset), accuracy_score(labels, preds), labels, preds

def train_model(model, tr_ld, val_ld, name):
    crit = nn.CrossEntropyLoss(label_smoothing=0.1)
    opt = optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    best_acc, best_w, patience, counter = 0, None, 8, 0
    history = {'loss': [], 'acc': [], 'val_loss': [], 'val_acc': []}
    for ep in range(1, EPOCHS+1):
        tl, ta = train_epoch(model, tr_ld, crit, opt)
        vl, va, _, _ = evaluate(model, val_ld, crit)
        sched.step()
        history['loss'].append(tl); history['acc'].append(ta)
        history['val_loss'].append(vl); history['val_acc'].append(va)
        is_best = va > best_acc
        if is_best: best_acc, best_w, counter = va, copy.deepcopy(model.state_dict()), 0
        else: counter += 1
        print(f"Ep {ep}/{EPOCHS} | TL:{tl:.4f} TA:{ta:.4f} | VL:{vl:.4f} VA:{va:.4f} {'*' if is_best else ''}")
        if counter >= patience: print("早停"); break
    model.load_state_dict(best_w)
    torch.save(best_w, os.path.join(_OUT_DIR, f"{name}_best.pth"))
    print(f"  [保存] {name}_best.pth (val_acc={best_acc:.4f})")
    return model, history, best_acc

def main():
    print("=" * 60)
    print("  CNN + LSTM (混合架构) — NWPU-RESISC45 (45类)")
    print("=" * 60)
    model = CNNWithLSTM(num_classes=NUM_CLASSES).to(DEVICE)
    count_parameters(model)
    print(f"  Batch: {BATCH_SIZE}, Epochs: {EPOCHS}, LR: {LR}")
    print(f"  Device: {DEVICE}")
    tr_ds = RESISC45Dataset("train", transform=train_tf)
    val_ds = RESISC45Dataset("val", transform=eval_tf)
    test_ds = RESISC45Dataset("test", transform=eval_tf)
    tr_ld = DataLoader(tr_ds, BATCH_SIZE, shuffle=True, num_workers=2, pin_memory=True)
    val_ld = DataLoader(val_ds, BATCH_SIZE, num_workers=2, pin_memory=True)
    test_ld = DataLoader(test_ds, BATCH_SIZE, num_workers=2, pin_memory=True)
    print(f"  训练: {len(tr_ds)}  验证: {len(val_ds)}  测试: {len(test_ds)}")
    model, hist, ba = train_model(model, tr_ld, val_ld, "CNN_LSTM_NWPU")
    # 保存训练历史
    with open(os.path.join(_OUT_DIR, "CNN_LSTM_NWPU_history.json"), "w") as f:
        json.dump(hist, f, indent=2)
    # 测试
    _, acc, labs, preds = evaluate(model, test_ld, nn.CrossEntropyLoss())
    print(f"\n  Test Acc: {acc:.4f}")
    print("\n" + classification_report(labs, preds, target_names=CLASS_NAMES, digits=4, zero_division=0))
    print("=" * 60)
    print("  完成！")

if __name__ == "__main__":
    main()
