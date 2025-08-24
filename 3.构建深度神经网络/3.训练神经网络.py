import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"  # 添加这行，放在所有库导入之前,避免遇到OMP错误
from torch.utils.data import Dataset, DataLoader
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
##1.准备数据集
device = "cuda" if torch.cuda.is_available() else "cpu"
from torchvision import datasets
data_folder = '~/data/FMNIST' # This can be any directory you want to
# download FMNIST to
fmnist = datasets.FashionMNIST(data_folder, download=True, train=True)
tr_images = fmnist.data
tr_targets = fmnist.targets
##2.实现自定义数据集的基本接口，用于标准化数据加载流程
class FMNISTDataset(Dataset):
    def __init__(self, x, y):
        x = x.float() / 255.0 # normalize pixel values to [0,1]，将像素值归一化到[0,1]，标准化后的数据分布更稳定，能让梯度下降更平滑，模型更容易学习到有效特征,参考sigmoid函数。可以将/255去掉执行，看对比效果。
        x = x.view(-1,28*28)#-1匹配样本数量，将28*28图片大小，展平为一维
        self.x, self.y = x, y
    def __getitem__(self, ix):
        x, y = self.x[ix], self.y[ix]
        return x.to(device), y.to(device)
    def __len__(self):
        return len(self.x)
##3.生成训练数据集的DataLoader，批次大小为32，随机打乱数据集，随机获取32个样本。
def get_data():
    train = FMNISTDataset(tr_images, tr_targets)
    trn_dl = DataLoader(train, batch_size=32, shuffle=True)#batch_size=32,则每一轮有60000/32=1875个批次，也就是有1875个权重更新。可以尝试验证批次大小1000时，执行效果。
    return trn_dl
##4.定义网络结构
from torch.optim import SGD
def get_model():
    model = nn.Sequential(
        nn.Linear(28 * 28, 1000),#全连接层，输入28*28，输出1000
        #nn.BatchNorm1d(1000),#批归一化层，对输入进行归一化（标准化）处理，提高模型训练的鲁棒性（稳定性）
        nn.ReLU(),
        #nn.Dropout(0.3),#dropout层，随机丢弃30%的神经元
        nn.Linear(1000, 10)
        #nn.Softmax(dim=-1)#softmax层，将输出转换为概率值，输出范围为0-1，表示模型对各个类别的“置信度”。dim=-1表示在类别维度上归一化。
    ).to(device)
    loss_fn = nn.CrossEntropyLoss()#分类问题建议使用交叉熵损失函数，如果使用softmax作为输出层，则使用nn.NLLLoss()。
    optimizer = SGD(model.parameters(), lr=1e-2)#优化器为随机梯度下降，学习率为0.01，如果收敛缓慢，可以尝试增加动量参数momentum=0.9。
    return model, loss_fn, optimizer
##5.训练网络
def train_batch(x, y, model, opt, loss_fn):#训练一个批次
    model.train() # 切换到训练模式，此为良好习惯。启用 BatchNormalization 和 Dropout，但模型代码示例中没写。
    prediction = model(x)
    # compute loss
    batch_loss = loss_fn(prediction, y)
    # based on the forward pass in `model(x)` compute all the gradients of
    # 'model.parameters()'
    batch_loss.backward()
    # apply new-weights = f(old-weights, old-weight-gradients) where
    # "f" is the optimizer
    opt.step()#参数更新：优化器 opt 根据计算出的梯度更新模型参数（例如 SGD 会执行 w = w - lr * gradient）
    # Flush gradients memory for next batch of calculations
    opt.zero_grad()#梯度清零
    return batch_loss.item()
##6.评估网络精确度accuracy
@torch.no_grad()#禁用梯度计算，提高效率,作用于整个函数:评估阶段不需要反向传播更新参数，只需要前向传播和计算损失即可。是评估 / 预测阶段的常用优化手段。
def accuracy(x, y, model):
    model.eval() # 切换到评估模式
    prediction = model(x)#前向传播,prediction的 shape 为 (batch_size, num_classes)（例如32,10），num_classes为10个分类数对应的预测概率
    # compute if the location of maximum in each row coincides
    # with ground truth
    max_values, argmaxes = prediction.max(-1)#“-1”为在num_classes维度上进行操作。返回每行最大值对应的具体类别和最大值所在位置索引。此处max_values的值并非概率值，因为没有接softmax层。
    is_correct = argmaxes == y#argmaxes为预测类别，y为真实类别ground truth。返回一个布尔值列表，每个元素对应一个样本的预测是否正确。
    return is_correct.cpu().numpy().tolist()#将 NumPy 数组转换为 Python 原生列表，由 True 和 False 组成的 Python 列表，每个元素对应一个样本的预测是否正确。
##7.训练和评估网络
trn_dl = get_data()#获取训练数据集的DataLoader
model, loss_fn, optimizer = get_model()#获取网络结构、损失函数和优化器
losses, accuracies = [], []
for epoch in range(5):#训练5个epoch
    print(epoch)
    epoch_losses, epoch_accuracies = [], []
    for ix, batch in enumerate(iter(trn_dl)):#将可迭代对象trn_dl转换为迭代器，遍历每个批次
        x, y = batch#获取一个批次的输入和输出
        batch_loss = train_batch(x, y, model, optimizer, loss_fn)#训练一个批次
        epoch_losses.append(batch_loss)#将一个批次的损失追加到列表中
    epoch_loss = np.array(epoch_losses).mean()#计算一个epoch的平均损失
    for ix, batch in enumerate(iter(trn_dl)):
        x, y = batch
        is_correct = accuracy(x, y, model)
        epoch_accuracies.extend(is_correct)#此处用extend方法将列表扩展到epoch_accuracies列表中，而不是用append方法。
    epoch_accuracy = np.mean(epoch_accuracies)#计算一个epoch的平均精确度，此处np.mean()函数将布尔值列表转换为0或1，再求平均值。
    losses.append(epoch_loss)
    accuracies.append(epoch_accuracy)
##8.可视化训练过程
epochs = np.arange(5)+1#生成1-5的数组作为x轴坐标
plt.figure(figsize=(20,5))#设置画布大小
plt.subplot(1,2,1)#创建一行两列的子图，当前为第一子图
plt.title('Loss value over increasing epochs')
plt.plot(epochs, losses, label='Training Loss')
plt.legend()#显示图例
plt.subplot(1,2,2)#创建一行两列的子图，当前为第二子图
plt.title('Accuracy value over increasing epochs')
plt.plot(epochs, accuracies, label='Training Accuracy')
plt.gca().set_yticklabels(['{:.0f}%'.format(x*100) for x in plt.gca().get_yticks()])#gca 是 “Get Current Axes” ,获取当前坐标轴，set_yticklabels设置新刻度标签。plt.gca().get_yticks()获取后，设置y轴刻度为百分比格式。
plt.legend()#显示图例
plt.show()