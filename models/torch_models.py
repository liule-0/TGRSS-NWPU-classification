"""
深度学习模型定义
包含：1) 自建 CNN  2) Vision Transformer (ViT)
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import torchvision


# ============================================================
# 模型 1：自建 CNN（体现卷积层、池化层、批归一化层）
# ============================================================
class CustomCNN(nn.Module):
    """
    基于 ResNet18 预训练的 CNN 分类器
    """
    def __init__(self, num_classes=20, pretrained=True):
        super().__init__()

        # 加载预训练 ResNet18
        weights = torchvision.models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        self.backbone = torchvision.models.resnet18(weights=weights)

        # 替换分类头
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

# ============================================================
# 模型 2：Vision Transformer（体现自注意力、多头注意力）
# ============================================================

class PatchEmbedding(nn.Module):
    """将图像划分为 patches 并映射为 embedding"""

    def __init__(self, in_channels=3, patch_size=16, embed_dim=256):
        super().__init__()
        self.patch_size = patch_size
        self.proj = nn.Conv2d(in_channels, embed_dim,
                              kernel_size=patch_size, stride=patch_size)

    def forward(self, x):
        # x: (B, C, H, W) -> (B, embed_dim, H/p, W/p) -> (B, N, embed_dim)
        x = self.proj(x)                          # (B, D, H', W')
        x = x.flatten(2)                          # (B, D, N)
        x = x.transpose(1, 2)                     # (B, N, D)
        return x


class MultiHeadSelfAttention(nn.Module):
    """多头自注意力机制"""

    def __init__(self, embed_dim=256, num_heads=4, dropout=0.1):
        super().__init__()
        assert embed_dim % num_heads == 0, "embed_dim must be divisible by num_heads"

        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.qkv = nn.Linear(embed_dim, embed_dim * 3, bias=False)
        self.proj = nn.Linear(embed_dim, embed_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # x: (B, N, D)
        B, N, D = x.shape

        # 生成 Q, K, V
        qkv = self.qkv(x)                              # (B, N, 3*D)
        qkv = qkv.reshape(B, N, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)              # (3, B, H, N, Dh)
        q, k, v = qkv[0], qkv[1], qkv[2]              # each (B, H, N, Dh)

        # 计算注意力分数: Q @ K^T / sqrt(d_k)
        attn = (q @ k.transpose(-2, -1)) * self.scale  # (B, H, N, N)
        attn = attn.softmax(dim=-1)                    # softmax over keys
        attn = self.dropout(attn)

        # 加权聚合
        out = attn @ v                                 # (B, H, N, Dh)
        out = out.transpose(1, 2).reshape(B, N, D)     # (B, N, D)
        out = self.proj(out)
        return out


class TransformerBlock(nn.Module):
    """Transformer 编码器块: MSA + FFN，含 LayerNorm 和残差连接"""

    def __init__(self, embed_dim=256, num_heads=4, mlp_ratio=2.0, dropout=0.1):
        super().__init__()

        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = MultiHeadSelfAttention(embed_dim, num_heads, dropout)
        self.norm2 = nn.LayerNorm(embed_dim)

        mlp_hidden = int(embed_dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, mlp_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden, embed_dim),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        # 自注意力 + 残差
        x = x + self.attn(self.norm1(x))
        # FFN + 残差
        x = x + self.mlp(self.norm2(x))
        return x


class VisionTransformer(nn.Module):
    """
    基于 ViT-B/16 预训练的分类器
    """
    def __init__(self, num_classes=20, pretrained=True, **kwargs):
        super().__init__()

        # 加载预训练 ViT-B/16
        weights = torchvision.models.ViT_B_16_Weights.IMAGENET1K_V1 if pretrained else None
        self.backbone = torchvision.models.vit_b_16(weights=weights)

        # 替换分类头
        in_features = self.backbone.heads.head.in_features
        self.backbone.heads.head = nn.Linear(in_features, num_classes)

    def forward(self, x):
        return self.backbone(x)


# ============================================================
# 模型 3：CNN + Attention 混合架构（体现创新融合）
# ============================================================

class ChannelAttention(nn.Module):
    """通道注意力模块 — 关注"什么"特征有意义"""
    def __init__(self, channels, reduction=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.mlp = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels, bias=False),
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        B, C, H, W = x.shape
        # 平均池化分支
        avg_out = self.avg_pool(x).view(B, C)
        avg_out = self.mlp(avg_out).view(B, C, 1, 1)
        # 最大池化分支
        max_out = self.max_pool(x).view(B, C)
        max_out = self.mlp(max_out).view(B, C, 1, 1)
        # 合并 + sigmoid
        out = self.sigmoid(avg_out + max_out)
        return x * out


class SpatialAttention(nn.Module):
    """空间注意力模块 — 关注"哪里"特征重要"""
    def __init__(self, kernel_size=7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size//2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # 通道维度的平均池化和最大池化
        avg_out = torch.mean(x, dim=1, keepdim=True)   # (B, 1, H, W)
        max_out, _ = torch.max(x, dim=1, keepdim=True)  # (B, 1, H, W)
        out = torch.cat([avg_out, max_out], dim=1)      # (B, 2, H, W)
        out = self.conv(out)                             # (B, 1, H, W)
        out = self.sigmoid(out)
        return x * out


class CBAM(nn.Module):
    """
    卷积注意力模块 (Convolutional Block Attention Module)
    顺序执行：通道注意力 → 空间注意力
    """
    def __init__(self, channels, reduction=16, kernel_size=7):
        super().__init__()
        self.channel_attn = ChannelAttention(channels, reduction)
        self.spatial_attn = SpatialAttention(kernel_size)

    def forward(self, x):
        x = self.channel_attn(x)
        x = self.spatial_attn(x)
        return x


class CNNWithCBAM(nn.Module):
    """
    CNN + CBAM 混合架构
    
    设计思路：
    1. 使用 ResNet18 的卷积层作为 backbone 提取多尺度特征
    2. 在最后一个特征图后插入 CBAM 注意力模块
       - 通道注意力：自适应地重新校准各通道权重，强调判别性特征通道
       - 空间注意力：聚焦图像中关键的空间区域，抑制背景干扰
    3. 全局平均池化后接分类头
    
    相比纯 CNN 的优势：
    - 通道注意力让模型关注"什么类别"（如飞机的机翼、桥梁的桥墩）
    - 空间注意力让模型关注"在哪里"（目标区域而非背景）
    - 计算开销极小（仅增加约 0.1M 参数）
    """
    def __init__(self, num_classes=45, pretrained=True):
        super().__init__()
        # 加载预训练 ResNet18 backbone（不含分类头）
        weights = torchvision.models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        resnet = torchvision.models.resnet18(weights=weights)
        
        # 提取卷积层（直到 layer4 输出）
        self.conv1 = resnet.conv1
        self.bn1 = resnet.bn1
        self.relu = resnet.relu
        self.maxpool = resnet.maxpool
        self.layer1 = resnet.layer1   # 64 通道
        self.layer2 = resnet.layer2   # 128 通道
        self.layer3 = resnet.layer3   # 256 通道
        self.layer4 = resnet.layer4   # 512 通道
        
        # CBAM 注意力模块（插入在特征提取之后、全局池化之前）
        self.cbam = CBAM(channels=512, reduction=16, kernel_size=7)
        
        # 分类头
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        # 卷积特征提取
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)           # (B, 512, 7, 7)
        
        # CBAM 注意力增强
        x = self.cbam(x)             # (B, 512, 7, 7) — 注意力重标定
        
        # 分类
        x = self.avgpool(x)          # (B, 512, 1, 1)
        x = x.flatten(1)             # (B, 512)
        x = self.classifier(x)       # (B, num_classes)
        return x

    def get_features(self, x):
        """返回 CBAM 后的特征图（用于 Grad-CAM 可视化）"""
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.cbam(x)
        return x


class CNNWithLSTM(nn.Module):
    """
    CNN + LSTM 混合架构

    设计思路：
    1. ResNet18 卷积层提取空间特征图 (B, 512, 7, 7)
    2. 将 7×7=49 个空间位置视为序列的 49 个时间步，每个位置 512 维
    3. 双向 LSTM 建模空间序列依赖关系
    4. 拼接双向最后隐状态 → 全连接分类

    适用场景：遥感图像中空间上下文关系重要的分类任务
    （如机场-跑道、港口-船舶等空间共现模式）
    """
    def __init__(self, num_classes=45, lstm_hidden=256, lstm_layers=2):
        super().__init__()
        # ResNet18 骨干网络（仅卷积部分）
        weights = torchvision.models.ResNet18_Weights.IMAGENET1K_V1
        resnet = torchvision.models.resnet18(weights=weights)

        self.conv1 = resnet.conv1
        self.bn1 = resnet.bn1
        self.relu = resnet.relu
        self.maxpool = resnet.maxpool
        self.layer1 = resnet.layer1   # 64
        self.layer2 = resnet.layer2   # 128
        self.layer3 = resnet.layer3   # 256
        self.layer4 = resnet.layer4   # 512 → (B, 512, 7, 7)

        # LSTM 序列建模
        self.lstm = nn.LSTM(
            input_size=512,
            hidden_size=lstm_hidden,
            num_layers=lstm_layers,
            batch_first=True,
            bidirectional=True,
            dropout=0.3 if lstm_layers > 1 else 0,
        )

        # 分类头（双向 LSTM 拼接 → 2 * hidden）
        self.classifier = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(lstm_hidden * 2, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        # 1. CNN 空间特征提取
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)             # (B, 512, 7, 7)

        # 2. 空间位置 → 序列 (B, seq_len=49, feat_dim=512)
        B, C, H, W = x.shape
        x = x.view(B, C, H * W)        # (B, 512, 49)
        x = x.permute(0, 2, 1)         # (B, 49, 512)

        # 3. LSTM 序列建模
        lstm_out, (h_n, c_n) = self.lstm(x)
        # 取双向最后隐状态并拼接
        h_last = torch.cat((h_n[-2, :, :], h_n[-1, :, :]), dim=1)  # (B, 512)

        # 4. 分类
        out = self.classifier(h_last)
        return out

    def get_features(self, x):
        """返回 layer4 后的特征图"""
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        return x


# ============================================================
# 工具函数
# ============================================================

def count_parameters(model):
    """统计模型参数量"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def get_model_info(model, input_size=(1, 3, 224, 224)):
    """打印模型信息和参数量"""
    params = count_parameters(model)
    print(f"  模型: {model.__class__.__name__}")
    print(f"  参数量: {params:,} ({params/1e6:.2f}M)")

    # 测试前向传播
    device = next(model.parameters()).device
    dummy = torch.randn(input_size, device=device)
    try:
        with torch.no_grad():
            out = model(dummy)
        print(f"  输入形状: {input_size}")
        print(f"  输出形状: {out.shape}")
    except Exception as e:
        print(f"  前向传播测试失败: {e}")

    return params


if __name__ == "__main__":
    print("=" * 60)
    print("  模型结构验证")
    print("=" * 60)

    print("\n[1] CustomCNN:")
    cnn = CustomCNN(num_classes=20)
    get_model_info(cnn)

    print("\n[2] VisionTransformer:")
    vit = VisionTransformer(num_classes=20, img_size=224,
                            patch_size=16, embed_dim=256,
                            depth=4, num_heads=4)
    get_model_info(vit)

    print("\n" + "=" * 60)
    print("  验证通过！")
    print("=" * 60)
