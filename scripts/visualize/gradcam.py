"""
Grad-CAM 可解释性分析
生成热力图，可视化模型在分类时关注的图像区域
"""
import os, sys, copy
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import transforms
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'WenQuanYi Zen Hei', 'Noto Sans CJK SC', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
import numpy as np
from PIL import Image

_PROJ_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, _PROJ_ROOT)
_OUT_DIR = os.path.join(_PROJ_ROOT, 'output', 'gradcam')
os.makedirs(_OUT_DIR, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
IMG_SIZE = 224

transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])
# 用于显示的反归一化
denorm = transforms.Normalize(
    mean=[-0.485/0.229, -0.456/0.224, -0.406/0.225],
    std=[1/0.229, 1/0.224, 1/0.225]
)

from models.torch_models import CustomCNN, CNNWithCBAM, count_parameters
from scripts.nwpu_dataset import RESISC45Dataset, CLASS_NAMES, CLASS_TO_IDX, NUM_CLASSES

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


# ═══════════════════════════════════════════════════════════
# Grad-CAM 实现
# ═══════════════════════════════════════════════════════════
class GradCAM:
    """
    Grad-CAM: Gradient-weighted Class Activation Mapping
    
    原理：
    1. 对目标类别 c 计算得分 y_c
    2. 获取最后一层卷积的特征图 A^k (k 为通道索引)
    3. 计算梯度 ∂y_c/∂A^k，全局平均池化得权重 α_k^c
    4. 计算加权和 L_c = ReLU(∑_k α_k^c · A^k)
    5. 上采样到输入尺寸，生成热力图
    
    参考文献：Grad-CAM: Visual Explanations from Deep Networks
               via Gradient-based Localization (Selvaraju et al., 2017)
    """
    def __init__(self, model, target_layer):
        """
        model: PyTorch 模型
        target_layer: 目标卷积层（如 model.layer4[-1].conv2）
        """
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        
        # 注册前向钩子（捕获特征图）
        self.forward_handle = target_layer.register_forward_hook(self._forward_hook)
        # 注册反向钩子（捕获梯度）
        self.backward_handle = target_layer.register_full_backward_hook(self._backward_hook)
    
    def _forward_hook(self, module, input, output):
        self.activations = output.detach()
    
    def _backward_hook(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()
    
    def generate(self, x, class_idx=None):
        """
        生成 Grad-CAM 热力图
        
        参数:
            x: 输入图像 (1, 3, H, W)
            class_idx: 目标类别索引（None 表示取预测的最高类别）
        
        返回:
            heatmap: (H, W) 的 numpy 数组，范围 [0, 1]
            pred_idx: 预测类别索引
            pred_prob: 预测概率
        """
        # 前向传播
        self.model.zero_grad()
        out = self.model(x)
        
        if class_idx is None:
            probs = F.softmax(out, dim=1)
            pred_prob, pred_idx = probs.max(1)
            pred_idx = pred_idx.item()
            pred_prob = pred_prob.item()
        else:
            pred_idx = class_idx
            pred_prob = float(F.softmax(out, dim=1)[0, class_idx].item())
        
        # 反向传播：目标类别的得分
        self.model.zero_grad()
        out[0, pred_idx].backward(retain_graph=True)
        
        # 获取梯度 and 特征图
        gradients = self.gradients  # (1, C, H, W)
        activations = self.activations  # (1, C, H, W)
        
        # 全局平均池化梯度得到权重
        weights = gradients.mean(dim=(2, 3), keepdim=True)  # (1, C, 1, 1)
        
        # 加权求和 + ReLU
        cam = (weights * activations).sum(dim=1)  # (1, H, W)
        cam = F.relu(cam)  # 只保留正贡献
        
        # 归一化到 [0, 1]
        cam = cam.squeeze().cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        
        # 上采样到输入尺寸
        cam = np.array(Image.fromarray(cam).resize((x.shape[3], x.shape[2]), 
                      Image.BICUBIC))
        
        # 再次归一化
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        
        return cam, pred_idx, pred_prob
    
    def remove_hooks(self):
        self.forward_handle.remove()
        self.backward_handle.remove()


def get_target_layer(model):
    """根据模型类型获取目标层"""
    if isinstance(model, CustomCNN):
        # ResNet18 的最后一个卷积层
        return model.backbone.layer4[-1].conv2
    elif isinstance(model, CNNWithCBAM):
        # CNN-CBAM 在 cbam 之前的 layer4 输出
        return model.layer4[-1].conv2
    else:
        # 默认：找到最后一个 Conv2d
        for module in reversed(list(model.modules())):
            if isinstance(module, nn.Conv2d):
                return module
    return None


def load_trained_model(model_class, weight_name):
    """加载已训练的模型权重"""
    weight_path = os.path.join(_PROJ_ROOT, 'output', f"{weight_name}_best.pth")
    if not os.path.exists(weight_path):
        # 尝试不带 _best 后缀
        weight_path = os.path.join(_PROJ_ROOT, 'output', f"{weight_name}.pth")
    if not os.path.exists(weight_path):
        print(f"  [跳过] 权重不存在: {weight_path}")
        return None
    model = model_class(num_classes=NUM_CLASSES, pretrained=False)
    state = torch.load(weight_path, map_location=DEVICE, weights_only=True)
    model.load_state_dict(state, strict=False)
    model.to(DEVICE)
    model.eval()
    print(f"  [加载] {weight_name:25s} | {os.path.getsize(weight_path)/1024/1024:.0f}MB")
    return model


@torch.no_grad()
def get_misclassified(model, loader, n=10):
    """找出模型分类错误的样本"""
    model.eval()
    errors = []
    for x, y in loader:
        x, y = x.to(DEVICE), y.to(DEVICE)
        out = model(x)
        preds = torch.argmax(out, 1)
        mask = preds != y
        for i in range(x.size(0)):
            if mask[i]:
                errors.append((x[i].cpu(), y[i].item(), preds[i].item()))
                if len(errors) >= n:
                    return errors
    return errors


def plot_gradcam(x, cam, true_label, pred_label, pred_prob, class_names_cn, save_path):
    """绘制 Grad-CAM 对比图：原图 / 热力图 / 叠加图"""
    # 反归一化显示原图
    img = denorm(x).clamp(0, 1).permute(1, 2, 0).cpu().numpy()
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    # 原图
    axes[0].imshow(img)
    axes[0].set_title(f'原图', fontsize=13, fontweight='bold')
    axes[0].axis('off')
    
    # 热力图
    axes[1].imshow(cam, cmap='jet', vmin=0, vmax=1)
    axes[1].set_title(f'Grad-CAM 热力图', fontsize=13, fontweight='bold')
    axes[1].axis('off')
    
    # 叠加图
    axes[2].imshow(img)
    axes[2].imshow(cam, cmap='jet', alpha=0.5, vmin=0, vmax=1)
    title = f'叠加图\n真实: {class_names_cn[true_label][:10]} | 预测: {class_names_cn[pred_label][:10]} ({pred_prob:.1%})'
    axes[2].set_title(title, fontsize=11, fontweight='bold')
    axes[2].axis('off')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight', pad_inches=0.1)
    plt.close()


def plot_multi_gradcam(samples, model_gradcams, class_names_cn, save_path):
    """
    绘制多模型对比 Grad-CAM
    
    参数:
        samples: [(x, true_label), ...]
        model_gradcams: [(name, gradcam), ...]
    """
    n_samples = len(samples)
    n_models = len(model_gradcams)
    
    fig, axes = plt.subplots(n_samples, n_models + 1, figsize=(4*(n_models+1), 4*n_samples))
    
    if n_samples == 1:
        axes = axes.reshape(1, -1)
    
    for row, (x, true_label) in enumerate(samples):
        img = denorm(x).clamp(0, 1).permute(1, 2, 0).cpu().numpy()
        
        # 第一列：原图
        axes[row][0].imshow(img)
        axes[row][0].set_title(f'原图\n{class_names_cn[true_label][:12]}', fontsize=10, fontweight='bold')
        axes[row][0].axis('off')
        
        # 后续列：各模型的 Grad-CAM
        for col, (name, gradcam) in enumerate(model_gradcams):
            x_input = x.unsqueeze(0).to(DEVICE)
            cam, pred_idx, pred_prob = gradcam.generate(x_input)
            
            overlay = img.copy()
            axes[row][col+1].imshow(overlay)
            axes[row][col+1].imshow(cam, cmap='jet', alpha=0.5, vmin=0, vmax=1)
            axes[row][col+1].set_title(f'{name}\n预测: {class_names_cn[pred_idx][:10]}\n{pred_prob:.1%}', 
                                      fontsize=9, fontweight='bold')
            axes[row][col+1].axis('off')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight', pad_inches=0.2)
    plt.close()
    print(f"  [保存] {save_path}")


def main():
    print("=" * 60)
    print("  Grad-CAM 可解释性分析")
    print("=" * 60)
    print(f"  设备: {DEVICE}")
    
    # ── 加载模型 ────────────────────────────────────────────
    models_to_viz = [
        ("CustomCNN (ResNet18)", CustomCNN, "CustomCNN_NWPU"),
        ("CNN+CBAM (混合架构)", CNNWithCBAM, "CNN_CBAM_NWPU"),
    ]
    
    loaded_models = []
    for display_name, model_class, weight_name in models_to_viz:
        model = load_trained_model(model_class, weight_name)
        if model:
            target_layer = get_target_layer(model)
            if target_layer:
                gradcam = GradCAM(model, target_layer)
                loaded_models.append((display_name, gradcam))
                print(f"  目标层: {target_layer.__class__.__name__}")
    
    if not loaded_models:
        print("\n  [错误] 没有可用的模型权重。请先训练模型。")
        return
    
    # ── 准备测试样本 ────────────────────────────────────────
    print("\n[1/3] 加载测试数据...")
    test_ds = RESISC45Dataset("test", transform)
    test_ld = DataLoader(test_ds, batch_size=32, shuffle=False, num_workers=0)
    
    # 选取各类别的样本
    # 使用第一个模型获取分类错误的样本
    first_model = loaded_models[0][1].model
    first_model.eval()
    
    # 找一些正确分类和错误分类的样本
    correct_samples = []
    error_samples = []
    
    # 先取所有测试图像，找一些有趣的样本
    with torch.no_grad():
        for x, y in test_ld:
            x, y = x.to(DEVICE), y.to(DEVICE)
            out = first_model(x)
            preds = torch.argmax(out, 1)
            
            for i in range(x.size(0)):
                if preds[i] == y[i] and len(correct_samples) < 8:
                    correct_samples.append((x[i].cpu(), y[i].item(), "正确"))
                elif preds[i] != y[i] and len(error_samples) < 8:
                    error_samples.append((x[i].cpu(), y[i].item(), preds[i].item(), "错误"))
    
    print(f"  找到 {len(correct_samples)} 正确样本, {len(error_samples)} 错误样本")
    
    # ── 生成 Grad-CAM ├───────────────────────────────────────
    print("\n[2/3] 生成 Grad-CAM 热力图...")
    
    # 对每个样本生成单张热力图
    for model_name, gradcam in loaded_models:
        model_dir = os.path.join(_OUT_DIR, model_name.replace(" ", "_"))
        os.makedirs(model_dir, exist_ok=True)
        
        # 正确分类样本
        for i, (x, y, _) in enumerate(correct_samples[:4]):
            cam, pred_idx, pred_prob = gradcam.generate(x.unsqueeze(0).to(DEVICE))
            save_path = os.path.join(model_dir, f'correct_{i}_{CLASS_NAMES_CN[y][:10]}.png')
            plot_gradcam(x, cam, y, pred_idx, pred_prob, CLASS_NAMES_CN, save_path)
        
        # 错误分类样本
        for i, (x, y, pred, _) in enumerate(error_samples[:4]):
            cam, pred_idx, pred_prob = gradcam.generate(x.unsqueeze(0).to(DEVICE))
            save_path = os.path.join(model_dir, f'error_{i}_{CLASS_NAMES_CN[y]}_vs_{CLASS_NAMES_CN[pred]}.png')
            plot_gradcam(x, cam, y, pred_idx, pred_prob, CLASS_NAMES_CN, save_path)
    
    # ── 多模型对比图 ────────────────────────────────────────
    print("\n[3/3] 生成多模型 Grad-CAM 对比图...")
    samples_for_compare = []
    for i, (x, y, *_) in enumerate(correct_samples[:3]):
        samples_for_compare.append((x, y))
    for i, (x, y, *_) in enumerate(error_samples[:3]):
        samples_for_compare.append((x, y))
    
    if len(loaded_models) >= 2 and samples_for_compare:
        plot_multi_gradcam(samples_for_compare, loaded_models, CLASS_NAMES_CN,
                          os.path.join(_OUT_DIR, 'gradcam_comparison.png'))
    
    # ── 汇总 ────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("  Grad-CAM 可视化完成！")
    print("=" * 60)
    print(f"  输出目录: {_OUT_DIR}")
    print(f"  生成内容:")
    for model_name, _ in loaded_models:
        print(f"    {model_name}/")
        print(f"      correct_*.png — 正确分类样本")
        print(f"      error_*.png — 错误分类样本")
    if len(loaded_models) >= 2:
        print(f"    gradcam_comparison.png — 多模型对比")
    print("=" * 60)


if __name__ == "__main__":
    main()
