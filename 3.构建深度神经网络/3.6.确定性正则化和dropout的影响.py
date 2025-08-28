#损失是模型预测值与目标真实值之间差距的量化指标。我们通过反向传播计算损失对权重的梯度（可近似为 “（参数微调后的新损失 - 原损失）/ 微调步长”），再基于梯度更新权重以减小预测误差，这个过程称为梯度下降。
# 更新权重的核心公式是：新权重 = 旧权重 - 学习率 × 梯度。其中，梯度的大小决定了权重更新的幅度（梯度越大，更新幅度越大），梯度的正负决定了权重的更新方向（正梯度让权重减小，负梯度让权重增大）。
# 当我们加入 L1 正则化时，总损失变为 “原始预测损失 + λ×L1 惩罚项”（并非单纯 “扩大损失”，而是在损失中额外加入了对权重绝对值的约束）。此时，梯度也相应变为两部分的总和：总梯度 = 原始损失对权重的梯度 + L1 惩罚项对权重的梯度。
# L1 惩罚项的梯度是固定的（权重为正时梯度 =+λ，为负时梯度 =-λ），这会显著影响不同大小权重的更新：
# 对于小权重（绝对值小）：原始损失的梯度通常很小（因小权重对预测影响弱），总梯度主要由 L1 的梯度主导。此时，权重会被强力推向 0（正权重因正梯度持续减小，负权重因负梯度持续增大），更新幅度相对其自身大小更显著，因此更快接近 0；
# 对于大权重（绝对值大）：原始损失的梯度通常较大（因大权重对预测影响强），L1 梯度的占比被稀释，总梯度主要由原始损失梯度主导，因此大权重的更新幅度相对其自身大小更温和，不会被快速压缩（但会被持续抑制，避免过度增长）。
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"  # 添加这行，放在所有库导入之前,避免遇到OMP错误
from torchvision import datasets
import torch
data_folder = 'dataset2' # This can be any directory you want to download FMNIST to
fmnist = datasets.FashionMNIST(data_folder, download=True, train=True)
tr_images = fmnist.data
tr_targets = fmnist.targets
val_fmnist = datasets.FashionMNIST(data_folder, download=True, train=False)
val_images = val_fmnist.data
val_targets = val_fmnist.targets
import matplotlib.pyplot as plt
import numpy as np
from torch.utils.data import Dataset, DataLoader
import torch
import torch.nn as nn
device = 'cuda' if torch.cuda.is_available() else 'cpu'
class FMNISTDataset(Dataset):
    def __init__(self, x, y):
        x = x.float()/255
        x = x.view(-1,28*28)
        self.x, self.y = x, y
    def __getitem__(self, ix):
        x, y = self.x[ix], self.y[ix]
        return x.to(device), y.to(device)
    def __len__(self):
        return len(self.x)

from torch.optim import SGD, Adam
def get_model():
    model = nn.Sequential(
        nn.Dropout(0.25),## dropout层，随机将原始图像展平后的784个像素值中的25%设置为0，防止模型过于依赖某些特征，如一个红色的数字3和一个黑色的数字3，我们不应该关注颜色，而是应该关注数字的形状。
        nn.Linear(28 * 28, 1000),
        nn.ReLU(),
        nn.Dropout(0.25),## 本质属于随机性正则化，防止过拟合，不过于依赖某几个特征,正常情况0.25，根据实验结果可适当增大。另外还有L1/L2确定性正则化，可以组合使用。
        nn.Linear(1000, 10)
    ).to(device)

    loss_fn = nn.CrossEntropyLoss()
    optimizer = Adam(model.parameters(), lr=1e-3)
    return model, loss_fn, optimizer

def train_batch(x, y, model, opt, loss_fn):
    model.train()
    prediction = model(x)
    #1.正常计算交叉熵损失
    batch_loss = loss_fn(prediction, y)#用交叉熵作为损失函数计算损失
    #2.L1正则化Regularization，给模型参数添加“绝对值惩罚项”，模型关注真正有用的东西，避免过拟合
    # l1_regularization = 0#初始化L1正则化的总惩罚项为0
    # for param in model.parameters():#遍历模型返回的所有参数
    #     l1_regularization += torch.norm(param, 1)#1是指计算L1范数，即参数绝对值之和[w1,w2,b]->[2,-3,1]=6
    # batch_loss = loss_fn(prediction, y) + 0.0001 * l1_regularization,#正则化让大参数变小，小参数变0。总损失 = 原始预测损失 + λ×|w|（比如 5.0 + 0.0001×|w|）
    #3.L2正则化Regularization，模型关注真正有用的东西，避免过拟合
    # l2_regularization = 0
    # for param in model.parameters():
    #   l2_regularization += torch.norm(param,2)#2是指计算L2范数，即参数平方和的开方[2,-3,1]=3.7417
    # batch_loss = loss_fn(prediction, y) + 0.01*l2_regularization#适当提高正则化参数


    batch_loss.backward()#反向传播，梯度更新
    optimizer.step()#更新参数
    optimizer.zero_grad()
    return batch_loss.item()

def accuracy(x, y, model):
    with torch.no_grad():
        prediction = model(x)
    max_values, argmaxes = prediction.max(-1)
    is_correct = argmaxes == y
    return is_correct.cpu().numpy().tolist()

def get_data():
    train = FMNISTDataset(tr_images, tr_targets)
    trn_dl = DataLoader(train, batch_size=32, shuffle=True)
    val = FMNISTDataset(val_images, val_targets)
    val_dl = DataLoader(val, batch_size=len(val_images), shuffle=True)
    return trn_dl, val_dl

@torch.no_grad()
def val_loss(x, y, model, loss_fn):
    model.eval()
    prediction = model(x)
    val_loss = loss_fn(prediction, y)
    return val_loss.item()

trn_dl, val_dl = get_data()
model, loss_fn, optimizer = get_model()

trn_dl, val_dl = get_data()
model, loss_fn, optimizer = get_model()
train_losses, train_accuracies = [], []# 训练集：所有epoch的损失和准确率
val_losses, val_accuracies = [], []# 验证集：所有epoch的损失和准确率
for epoch in range(30):
    print(epoch)
    train_epoch_losses, train_epoch_accuracies = [], []# 临时存储当前epoch的训练批次损失和样本准确率
    for ix, batch in enumerate(iter(trn_dl)):
        x, y = batch
        batch_loss = train_batch(x, y, model, optimizer, loss_fn)
        train_epoch_losses.append(batch_loss)
    train_epoch_loss = np.array(train_epoch_losses).mean()#计算当前epoch的训练集平均损失
    train_losses.append(train_epoch_loss)  # 将当前epoch的训练集损失保存到列表中

    for ix, batch in enumerate(iter(trn_dl)):
        x, y = batch
        is_correct = accuracy(x, y, model)#计算当前批次的样本准确度
        train_epoch_accuracies.extend(is_correct)#将当前批次的样本准确度True/False添加到列表中
    train_epoch_accuracy = np.mean(train_epoch_accuracies)#计算当前epoch的训练集平均准确度，将布尔转为0-1的浮点数，然后求平均
    train_accuracies.append(train_epoch_accuracy)  # 将当前epoch的训练集准确度添加到列表中

    val_epoch_losses, val_epoch_accuracies = [], []  # 初始化测试集的损失和准确度列表
    for ix, batch in enumerate(iter(val_dl)):
        x, y = batch
        val_batch_loss = val_loss(x, y, model, loss_fn)  # 仅向前传播，不更新参数
        val_epoch_losses.append(val_batch_loss)  # 将当前epoch的测试集损失添加到列表中
        val_is_correct = accuracy(x, y, model)  # 计算当前批次的样本准确度
        val_epoch_accuracies.extend(val_is_correct)  # 将当前批次的样本准确度True/False添加到列表中
    val_epoch_loss = np.mean(val_epoch_losses)  # 计算当前epoch的测试集平均损失
    val_losses.append(val_epoch_loss)  # 将当前epoch的测试集损失和准确度添加到列表中
    val_epoch_accuracy = np.mean(val_epoch_accuracies)  # 计算当前epoch的测试集平均准确度，将布尔转为0-1的浮点数，然后求平均
    val_accuracies.append(val_epoch_accuracy)  # 之所以不用extend,是因为val_epoch_accuracy是一个浮点数，而train_epoch_accuracies是一个列表
#绘制神经网络中不同参数（权重和偏置）的数值分布直方图
for ix, par in enumerate(model.parameters()):
    if (ix == 0):#连接输入层到隐藏层的权重分布
        plt.hist(par.cpu().detach().numpy().flatten())
        # plt.xlim(-2,2)
        plt.title('Distribution of weights conencting input to hidden layer')
        plt.show()
    elif (ix == 1):#隐藏层的偏置分布
        plt.hist(par.cpu().detach().numpy().flatten())
        # plt.xlim(-2,2)
        plt.title('Distribution of biases of hidden layer')
        plt.show()
    elif (ix == 2):#连接隐藏层到输出层的权重分布
        plt.hist(par.cpu().detach().numpy().flatten())
        # plt.xlim(-2,2)
        plt.title('Distribution of weights conencting hidden to output layer')
        plt.show()
    elif (ix == 3):#输出层的偏置分布
        plt.hist(par.cpu().detach().numpy().flatten())
        # plt.xlim(-2,2)
        plt.title('Distribution of biases of output layer')
        plt.show()

epochs = np.arange(30)+1
import matplotlib.ticker as mtick
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
plt.subplot(211)#训练与验证损失对比图
plt.plot(epochs, train_losses, 'bo', label='Training loss')
plt.plot(epochs, val_losses, 'r', label='Validation loss')
#plt.gca().xaxis.set_major_locator(mticker.MultipleLocator(1))
plt.title('Training and validation loss with dropout')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.legend()
plt.grid('off')
plt.show()
plt.subplot(212)#下方的图（plt.subplot(212)）：训练与验证准确率对比图
plt.plot(epochs, train_accuracies, 'bo', label='Training accuracy')
plt.plot(epochs, val_accuracies, 'r', label='Validation accuracy')
#plt.gca().xaxis.set_major_locator(mticker.MultipleLocator(1))
plt.title('Training and validation accuracy with dropout')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
#plt.ylim(0.8,1)
plt.gca().set_yticklabels(['{:.0f}%'.format(x*100) for x in plt.gca().get_yticks()])
plt.legend()
plt.grid('off')
plt.show()