"""
模型定义包
=============
包含所有模型架构：预训练模型、自定义模型、混合架构、迁移学习模型

使用方式：
  from models.torch_models import CustomCNN, VisionTransformer
  from models.cnn_model import CustomCNN as CustomCNNFromScratch
  from models.vit_model import VisionTransformer as ViTFromScratch
  from models.hybrid_model import CnnAttentionHybrid
  from models.resnet_transfer import ResNetTransfer
"""

from .torch_models import CustomCNN, VisionTransformer, count_parameters, get_model_info
