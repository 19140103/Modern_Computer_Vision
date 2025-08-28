#卷积是小矩阵与大矩阵的乘法运算，小矩阵通常成为滤波器或者卷积核，它与大矩阵（原始图像）卷积，产生一个新的矩阵。输出数据的通道数channels与滤波器的个数相同！！每个通道代表滤波器的输出,滤波器越多学习到的图像特征就越丰富。
#对于输入为 112×112 的彩色图像（3 个通道），使用 512 个 3 通道滤波器进行卷积操作时：特征映射深度等于滤波器的数量（512），每个滤波器会输出一个单通道特征图。若使用的是3×3 滤波器且无填充（padding=0）、步长 = 1，输出尺寸公式为：输出尺寸 = floor((输入尺寸 - 滤波器尺寸 + 2×填充) / 步长) + 1 = 112 - 3 + 1 = 110。
#paddiing大小核心原则，保持图像的尺寸不变，通过padding扩充图像，使得卷积输出尺寸与输入一致，并且使得图像最右侧元素与滤波器左侧元素进行卷积运算。
#池化（Pooling）是一种降维操作，它通过对输入数据进行非线性变换，提取其中的特征，并降低数据量。池化操作的目的是为了减少参数数量，提高模型的泛化能力。池化操作的主要方法有最大池化、平均池化、区域池化等，对池化后的输出扁平化，再通过全连接层Fully Connected layer，就可以作为输入数据送入全连接层得到最终的输出。
#输入图像 → 卷积 → BatchNorm → ReLU → 池化 →  卷积 → BatchNorm → ReLU → 池化 → 扁平化(Flatten层) → “Linear + ReLU（全连接层） → Dropout → 全连接层 →（输出logits） → Softmax（可选，看损失函数） → 输出
#传统神经网络中model = nn.Sequential就是二层全连接网络（也称为 “多层感知机，MLP（Multi-Layer Perceptron）”）。
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import torch
from torch import nn
from torch.utils.data import TensorDataset, Dataset, DataLoader
from torch.optim import SGD, Adam
device = 'cuda' if torch.cuda.is_available() else 'cpu'
#数据定义和处理
X_train = torch.tensor([[[[1,2,3,4],[2,3,4,5],[5,6,7,8],[1,3,4,5]]],[[[-1,2,3,-4],[2,-3,4,5],[-5,6,-7,8],[-1,-3,-4,-5]]]]).to(device).float()#(2,1,4,4)两个样本，1个通道，4行4列
#print(X_train.shape)#torch.Size([2, 1, 4, 4])，2个样本，1个通道，4行4列（NCHW）
X_train /= 8#归一化
y_train = torch.tensor([0,1]).to(device).float().unsqueeze(1)#2个样本标签，二分类任务,因为损失函数BCELoss()要求predition和标签的shape一致，所以这里需要先unsqueeze(1)，将(2,)=[0,1]->(2,1)[[0],[1]]]
#构建模型
def get_model():
    model = nn.Sequential(
        nn.Conv2d(1, 1, kernel_size=3),#卷积层:输入4*4，滤波器大小为3*3，经过 3×3 卷积（无填充）后变为 形状变为[batch_size, 1, 2, 2]（4-3+1=2）。
        nn.MaxPool2d(2),#池化层：步长为2，特征图尺寸减半,此时特征图的形状是 [batch_size, 1, 1, 1]。
        nn.ReLU(),#激活层
        nn.Flatten(),#展平层：“为全连接层准备的一维向量” 是 “2 维张量格式下的一维特征”—— 即 “样本数 + 1 维特征” 的结构（(N, 1)），而非纯 1 维的 (N,):（2,1,1,1）->(2,1)
        nn.Linear(1, 1),#全连接层：输入维度=1（每个样本有一个特征），输出维度=1（每个样本的预测值）。输出形状为[batch_size, 1]。
        nn.Sigmoid(),#激活层：sigmoid(x) = 1 / (1 + exp(-x))，将输出压缩到0-1之间，输出值是[batch_size, 1],适合二分类任务。
    ).to(device)
    loss_fn = nn.BCELoss()#二分类交叉熵损失函数，预测值和标签的shape一致，可以直接计算损失值。
    optimizer = Adam(model.parameters(), lr=1e-2)
    return model, loss_fn, optimizer

from torchsummary import summary
model, loss_fn, optimizer = get_model()
#参数总数=（输入通道数 × 卷积核高度 × 卷积核宽度 × 输出通道数） + 输出通道数（偏置项）
print(summary(model, X_train));#打印模型结构
#训练模型
def train_batch(x, y, model, optimizer, loss_fn):
    model.train()
    prediction = model(x)
    batch_loss = loss_fn(prediction, y)
    batch_loss.backward()
    optimizer.step()
    optimizer.zero_grad()
    return batch_loss.item()

trn_dl = DataLoader(TensorDataset(X_train, y_train))#把输入特征X和标签y打包成数据集,将训练数据包装成 PyTorch 的 DataLoader对象。
#训练模型
for epoch in range(2000):
    for ix, batch in enumerate(iter(trn_dl)):
        x, y = batch
        batch_loss = train_batch(x, y, model, optimizer, loss_fn)
print(model(X_train[:1]));#用训练好的模型对第一个样本进行预测,>0.5 预测为 1，<0.5 预测为 0
print(list(model.children()));#打印模型结构，包括每一层的类型和参数数量