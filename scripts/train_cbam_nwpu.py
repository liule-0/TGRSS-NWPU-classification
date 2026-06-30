"""
训练 CNN + CBAM 混合架构
在 ResNet18 中插入通道注意力 + 空间注意力模块
"""
import os, sys, time, copy, json
import torch, torch.nn as nn, torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import transforms
from sklearn.metrics import accuracy_score, classification_report
import matplotlib.pyplot as plt, seaborn as sns
from tqdm import tqdm
from models.torch_models import CNNWithCBAM, count_parameters
from scripts.nwpu_dataset import RESISC45Dataset, CLASS_NAMES, NUM_CLASSES

_OUT_DIR = os.path.join(os.path.dirname(__file__), '..', 'output')
os.makedirs(_OUT_DIR, exist_ok=True)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

IMG_SIZE, BATCH_SIZE, EPOCHS, LR = 224, 128, 50, 0.001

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
    for x,y in tqdm(loader, desc=" Train", leave=False):
        x,y = x.to(DEVICE), y.to(DEVICE)
        opt.zero_grad(); loss = crit(model(x), y)
        loss.backward(); opt.step()
        total_loss += loss.item()
        preds.extend(torch.argmax(model(x),1).cpu().tolist())
        labels.extend(y.cpu().tolist())
    return total_loss/len(loader), accuracy_score(labels, preds)

@torch.no_grad()
def evaluate(model, loader, crit):
    model.eval(); total_loss, preds, labels = 0, [], []
    for x,y in tqdm(loader, desc=" Eval", leave=False):
        x,y = x.to(DEVICE), y.to(DEVICE)
        out = model(x); loss = crit(out, y)
        total_loss += loss.item()
        preds.extend(torch.argmax(out,1).cpu().tolist())
        labels.extend(y.cpu().tolist())
    return total_loss/len(loader), accuracy_score(labels, preds), labels, preds

def train_model(model, tr_ld, val_ld, name):
    crit = nn.CrossEntropyLoss(label_smoothing=0.1)
    opt = optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    best_acc, best_w = 0.0, copy.deepcopy(model.state_dict())
    hist = {"train_loss":[],"train_acc":[],"val_loss":[],"val_acc":[]}
    patience, counter = 8, 0
    for ep in range(1, EPOCHS+1):
        tl, ta = train_epoch(model, tr_ld, crit, opt)
        vl, va, _, _ = evaluate(model, val_ld, crit)
        sched.step()
        hist["train_loss"].append(tl); hist["train_acc"].append(ta)
        hist["val_loss"].append(vl); hist["val_acc"].append(va)
        is_best = va > best_acc
        if is_best: best_acc = va; best_w = copy.deepcopy(model.state_dict()); counter=0
        else: counter += 1
        print(f"Ep {ep}/{EPOCHS} | TL:{tl:.4f} TA:{ta:.4f} | VL:{vl:.4f} VA:{va:.4f} {'*' if is_best else ''}")
        if counter >= patience: print("早停"); break
    model.load_state_dict(best_w)
    torch.save(model.state_dict(), os.path.join(_OUT_DIR, f"{name}_best.pth"))
    return model, hist, best_acc

def main():
    print("CNN+CBAM (混合架构) — NWPU-RESISC45 (45类)")
    tr_ds = RESISC45Dataset("train", train_tf)
    val_ds = RESISC45Dataset("val", eval_tf)
    test_ds = RESISC45Dataset("test", eval_tf)
    tr_ld = DataLoader(tr_ds, BATCH_SIZE, shuffle=True, num_workers=2, pin_memory=True)
    val_ld = DataLoader(val_ds, BATCH_SIZE, num_workers=2, pin_memory=True)
    test_ld = DataLoader(test_ds, BATCH_SIZE, num_workers=2, pin_memory=True)
    model = CNNWithCBAM(num_classes=NUM_CLASSES).to(DEVICE)
    params_m = count_parameters(model) / 1e6
    print(f"参数量: {params_m:.2f}M")
    model, hist, ba = train_model(model, tr_ld, val_ld, "CNN_CBAM_NWPU")
    # 保存训练历史
    with open(os.path.join(_OUT_DIR, "CNN_CBAM_NWPU_history.json"), "w") as f:
        json.dump(hist, f, indent=2)
    print(f"训练历史已保存至: {os.path.join(_OUT_DIR, 'CNN_CBAM_NWPU_history.json')}")
    _, acc, labs, preds = evaluate(model, test_ld, nn.CrossEntropyLoss())
    print(f"测试准确率: {acc*100:.2f}%")
    print(classification_report(labs, preds, target_names=CLASS_NAMES, digits=4))
if __name__ == "__main__":
    main()
