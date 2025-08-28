import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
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
        x = x.view(-1,1,28,28)#reshape to [batch_size, channels, height, width]
        self.x, self.y = x, y
    def __getitem__(self, ix):
        x, y = self.x[ix], self.y[ix]
        return x.to(device), y.to(device)
    def __len__(self):
        return len(self.x)

from torch.optim import SGD, Adam
def get_model():
    model = nn.Sequential(#输出尺寸 = floor((输入尺寸 - 滤波器尺寸 + 2×填充) / 步长) + 1
        nn.Conv2d(1, 64, kernel_size=3),#输入尺寸为28*28，输出尺寸为28-3+1=26
        nn.MaxPool2d(2),#输出尺寸为13*13
        nn.ReLU(),
        nn.Conv2d(64, 128, kernel_size=3),#输出尺寸为13-3+1=11
        nn.MaxPool2d(2),#输出尺寸为5*5
        nn.ReLU(),
        nn.Flatten(),#展平为一维数据128*5*5=3200
        nn.Linear(3200, 256),#全连接层输入必须是一维数据，所以这里输入大小为（3200,)，输出大小为(256,)--2 维张量格式为(B, 256)
        nn.ReLU(),
        nn.Linear(256, 10)#全连接层输入必须是一维数据，所以这里输入大小为(256,)，输出大小为(10,)
    ).to(device)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = Adam(model.parameters(), lr=1e-3)
    return model, loss_fn, optimizer

def train_batch(x, y, model, optimizer, loss_fn):
    prediction = model(x)
    batch_loss = loss_fn(prediction, y)
    batch_loss.backward()
    optimizer.step()
    optimizer.zero_grad()
    return batch_loss.item()

@torch.no_grad()
def accuracy(x, y, model):
    model.eval()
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

from torchsummary import summary
model, loss_fn, optimizer = get_model()
summary(model, torch.zeros(1,1,28,28));#模型输入格式的 “形状模板”:大小为[batch_size, channels, height, width], 关注的是 “单样本的维度流转”，与批量大小无关,因此batch_size=1。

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

epochs = np.arange(5)+1
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
plt.subplot(211)
plt.plot(epochs, train_losses, 'bo', label='Training loss')
plt.plot(epochs, val_losses, 'r', label='Validation loss')
plt.gca().xaxis.set_major_locator(mticker.MultipleLocator(1))#获取当前图表的坐标轴对象（gca 是 get current axes 的缩写），mticker.MultipleLocator(1)：创建一个 “间隔定位器”，参数 1 表示刻度之间的间隔为 1 个单位。
plt.title('Training and validation loss with CNN')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.legend()# 显示图例
plt.grid('off')
plt.show()
plt.subplot(212)
plt.plot(epochs, train_accuracies, 'bo', label='Training accuracy')
plt.plot(epochs, val_accuracies, 'r', label='Validation accuracy')
plt.gca().xaxis.set_major_locator(mticker.MultipleLocator(1))
plt.title('Training and validation accuracy with CNN')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
#plt.ylim(0.8,1)
plt.gca().set_yticklabels(['{:.0f}%'.format(x*100) for x in plt.gca().get_yticks()])
plt.legend()#
plt.grid('off')
plt.show()

preds = []#预测结果
ix = 24300#对 24300 号样本进行鲁棒性测试
for px in range(-5,6):
  img = tr_images[ix]/255.
  img = img.view(28, 28)#这个可以注释掉，因为我们已经reshape过了
  img2 = np.roll(img, px, axis=1)
  img3 = torch.Tensor(img2).view(-1,1,28,28).to(device)
  np_output = model(img3).cpu().detach().numpy()
  pred = np.exp(np_output)/np.sum(np.exp(np_output))#softmax函数
  preds.append(pred)
  plt.imshow(img2)
  plt.title(fmnist.classes[pred[0].argmax()])#fmnist.classes：获取该索引对应的类别名称；pred[0].argmax()：获取预测结果中概率最大的索引。
  plt.show()

#输出preds的形状
print(np.array(preds).shape)
#preds的形状为(11,1,10)，11是因为我们取了-5到5的5个像素值，所以有11个预测结果。1是因为我们只输入了一张图片。10是因为有10个类别。
#下面画出不同平移的概率分布图
import seaborn as sns
fig, ax = plt.subplots(1, 1, figsize=(12, 10))#创建一个 1 行 1 列的图表，figsize=(12,10) 设置图表大小为宽 12（经验性的 “舒适尺寸”，因为x的轴标签文字太长了）、高 10 英寸，返回图表对象 fig 和坐标轴对象 ax。
plt.title('Probability of each class for various translations')
sns.heatmap(np.array(preds).reshape(11, 10), annot=True, ax=ax, fmt='.2f', xticklabels=fmnist.classes,#np.array(preds).reshape(11, 10)将预测概率值转为矩阵格式
            yticklabels=[str(i) + str(' pixels') for i in range(-5, 6)], cmap='gray')

