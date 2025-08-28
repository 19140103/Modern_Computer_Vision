import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
#安装统计数据包：pip install torch_summary
import torchvision
import torch.nn as nn
import torch
import torch.nn.functional as F
from torchvision import transforms,models,datasets
from torchsummary import summary
device = 'cuda' if torch.cuda.is_available() else 'cpu'
#加载并查看一个预训练的 VGG16 模型
model = models.vgg16(pretrained=True).to(device)#加载预训练模型，利用大规模图像数据训练好的特征提取能力。
summary(model, torch.zeros(1,3,224,224));#(批量大小, 通道数, 高度, 宽度)->（单张 224×224 的 RGB 图像）
print(model)
#因无法注册www.kaggle.com，无法查看数据集，故无法展示数据集的预处理过程，只写了模型结构。
def get_model():#目标是适配分类而不是重新提取特征，vgg-16卷积层和卷积核不需要重新学习。特征提取->分类。
    model = models.vgg16(pretrained=True)#从 PyTorch 模型库加载预训练的 VGG16 模型（在 ImageNet 上训练过的权重）。
    for param in model.parameters():#将 VGG16 原有层的参数设置为 “不参与训练”（冻结）,减少训练参数数量，降低计算成本，防止过拟合。
        param.requires_grad = False#当我需要fine-tune(微调)模型特征提取部分时，可以部分解冻True，重新训练。
    model.avgpool = nn.AdaptiveAvgPool2d(output_size=(1,1))#将 VGG16 原有的池化层替换为自适应平均池化层，无论输入特征图的尺寸如何，都能输出固定的1×1大小的特征图（通道数仍为 512，与 VGG16 最后一层卷积输出一致）。
    model.classifier = nn.Sequential(# 重新定义分类器
    nn.Flatten(),#展平：将512×1×1的特征图转换为512维向量
    nn.Linear(512, 128),#全连接层：将512维特征降维至128维
    nn.ReLU(),
    nn.Dropout(0.2),
    nn.Linear(128, 1),#输出层：将128维特征映射到1个输出值
    nn.Sigmoid()) # Sigmoid激活：将输出值压缩至[0,1]范围，代表属于正类的概率
    loss_fn = nn.BCELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr= 1e-3)# Adam优化器：更新未冻结层（新添加的分类器等）的参数，学习率0.001
    return model.to(device), loss_fn, optimizer