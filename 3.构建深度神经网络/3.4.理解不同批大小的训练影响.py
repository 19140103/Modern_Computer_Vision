#沿用第3节的代码，实现不同批大小的影响,课后作业是明白什么是混淆矩阵，准确率、精确度、召回率、F1-score等概念，并能够解释它们的含义。
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"  # 添加这行，放在所有库导入之前,避免遇到OMP错误
from torchvision import datasets
import torch
##下载训练集
data_folder = 'dataset2'
fmnist = datasets.FashionMNIST(data_folder, download=True, train=True)
tr_images = fmnist.data
tr_targets = fmnist.targets
##下载测试集
val_fmnist = datasets.FashionMNIST(data_folder, download=True, train=False)
val_images = val_fmnist.data
val_targets = val_fmnist.targets
##转到cuda
import matplotlib.pyplot as plt
import numpy as np
from torch.utils.data import Dataset, DataLoader
import torch
import torch.nn as nn
device = 'cuda' if torch.cuda.is_available() else 'cpu'
##定义数据集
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
##定义模型
from torch.optim import SGD, Adam
def get_model():
    model = nn.Sequential(
        nn.Linear(28 * 28, 1000),#输入n个样本点，展平28*28=784个特征，1000个隐藏层节点，得到隐藏层输出（n,1000）输出1000个特征。偏置为（1000,）一维张量[一行1000个逗号分隔的数据]而不是（1,1000）二维张量[[一行1000个逗号分隔的数据]]
        nn.ReLU(),
        #nn.Linear(1000, 1000),#构建更深的2层隐藏层神经网络
        #nn.ReLU(),
        nn.Linear(1000, 10)
    ).to(device)

    loss_fn = nn.CrossEntropyLoss()
    optimizer = Adam(model.parameters(), lr=1e-2)#Adam优化器,收敛快，适用于大规模数据集,数量不足可能因快速拟合细节而导致过拟合。SGD收敛较慢，泛化性优于Adam,不易过拟合。
    return model, loss_fn, optimizer
##定义训练函数
def train_batch(x, y, model, opt, loss_fn):#训练一个批次
    model.train()
    prediction = model(x)
    batch_loss = loss_fn(prediction, y)
    batch_loss.backward()
    opt.step()#更新参数
    opt.zero_grad()
    return batch_loss.item()#返回损失值
##评估网络精确度accuracy
def accuracy(x, y, model):
    model.eval()# 切换到评估模式,model.train()切换到训练模式
    # this is the same as @torch.no_grad
    # at the top of function, only difference
    # being, grad is not computed in the with scope
    with torch.no_grad():#不计算梯度
        prediction = model(x)
    max_values, argmaxes = prediction.max(-1)
    is_correct = argmaxes == y
    return is_correct.cpu().numpy().tolist()
##生成训练数据集的DataLoader，和测试数据集的DataLoader
def get_data():
    train = FMNISTDataset(tr_images, tr_targets)
    trn_dl = DataLoader(train, batch_size=1000, shuffle=True)
    val = FMNISTDataset(val_images, val_targets)
    val_dl = DataLoader(val, batch_size=len(val_images), shuffle=False)#加入独立验证集，测试模型泛化能力。测试集的批大小为整个测试集大小10000，为了和训练集一致，也是用DataLoader,shuffle=False主要是为了保证评估可复现性和结果可解释性
    return trn_dl, val_dl
##定义测试集损失函数
@torch.no_grad()
def val_loss(x, y, model, loss_fn):
    prediction = model(x)
    val_loss = loss_fn(prediction, y)
    return val_loss.item()
##变量赋值
trn_dl, val_dl = get_data()
model, loss_fn, optimizer = get_model()
##训练
train_losses, train_accuracies = [], []# 训练集：所有epoch的损失和准确率
val_losses, val_accuracies = [], []# 验证集：所有epoch的损失和准确率
for epoch in range(5):
    print(epoch)
    train_epoch_losses, train_epoch_accuracies = [], []# 临时存储当前epoch的训练批次损失和样本准确率
    for ix, batch in enumerate(iter(trn_dl)):
        x, y = batch
        train_batch_loss = train_batch(x, y, model, optimizer, loss_fn)
        train_epoch_losses.append(train_batch_loss)
    train_epoch_loss = np.array(train_epoch_losses).mean()#计算当前epoch的训练集平均损失
    train_losses.append(train_epoch_loss)  # 将当前epoch的训练集损失保存到列表中

    for ix, batch in enumerate(iter(trn_dl)):
        x, y = batch
        train_is_correct = accuracy(x, y, model)#计算当前批次的样本准确度
        train_epoch_accuracies.extend(train_is_correct)#将当前批次的样本准确度True/False添加到列表中
    train_epoch_accuracy = np.mean(train_epoch_accuracies)#计算当前epoch的训练集平均准确度，将布尔转为0-1的浮点数，然后求平均
    train_accuracies.append(train_epoch_accuracy)  # 将当前epoch的训练集准确度添加到列表中

    val_epoch_losses, val_epoch_accuracies = [], []#初始化测试集的损失和准确度列表
    for ix, batch in enumerate(iter(val_dl)):
        x, y = batch
        val_batch_loss = val_loss(x, y, model, loss_fn)#仅向前传播，不更新参数
        val_epoch_losses.append(val_batch_loss)  # 将当前epoch的测试集损失添加到列表中
        val_is_correct = accuracy(x, y, model)#计算当前批次的样本准确度
        val_epoch_accuracies.extend(val_is_correct)#将当前批次的样本准确度True/False添加到列表中
    val_epoch_loss = np.mean(val_epoch_losses)  # 计算当前epoch的测试集平均损失
    val_losses.append(val_epoch_loss)  # 将当前epoch的测试集损失和准确度添加到列表中
    val_epoch_accuracy = np.mean(val_epoch_accuracies)  # 计算当前epoch的测试集平均准确度，将布尔转为0-1的浮点数，然后求平均
    val_accuracies.append(val_epoch_accuracy)#之所以不用extend,是因为val_epoch_accuracy是一个浮点数，而train_epoch_accuracies是一个列表
###绘制损失和准确度曲线
epochs = np.arange(5)+1
import matplotlib.ticker as mtick
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
plt.figure(figsize=(10,10))# 设置画布大小，也可以不设置
plt.subplot(2,1,1)# 创建2行1列的子图，当前绘制第1个（上半部分）
plt.plot(epochs, train_losses, 'bo', label='Training loss')
plt.plot(epochs, val_losses, 'r', label='Validation loss')
plt.gca().xaxis.set_major_locator(mticker.MultipleLocator(1))#设置x轴刻度为整数（每1个epoch显示一个刻度）
plt.title('Training and validation loss when batch size is 32')# 设置标题、坐标轴标签和图例
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.legend()#显示图例（区分训练/验证曲线）
plt.grid('off')# 关闭网格线
#plt.show()# 显示图形
plt.subplot(2,1,2)
plt.plot(epochs, train_accuracies, 'bo', label='Training accuracy')#o表示圆点，b表示蓝色实线
plt.plot(epochs, val_accuracies, 'r', label='Validation accuracy')#r表示红色实线
plt.gca().xaxis.set_major_locator(mticker.MultipleLocator(1))
plt.title('Training and validation accuracy when batch size is 32')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.gca().set_yticklabels(['{:.0f}%'.format(x*100) for x in plt.gca().get_yticks()])
plt.legend()
plt.grid('off')
plt.show()
##过拟合问题
# 过拟合问题是指模型在训练集上表现良好，但是在测试集上性能很差，原因可能是模型过于复杂，或者训练数据不足，迭代次数过多等。
# 训练集损失（Train Loss）：持续下降，最终达到很低的水平（甚至接近 0）
# 测试集损失（Val Loss）：初期随训练集损失一起下降（模型泛化能力提升），但在某个迭代点后开始上升，可能被噪声干扰
# 训练集准确度（Train Accuracy）：持续上升，但最终达到很高的水平（甚至接近 100%）
# 测试集准确度（Val Accuracy）：初期随训练集准确度一起上升，但在某个迭代点后开始下降，可能被噪声干扰
##欠拟合问题
# 欠拟合问题是指模型在训练集上表现很差，在测试集上性能很差，原因可能是模型过于简单，或者训练数据不足，迭代次数过少等。





