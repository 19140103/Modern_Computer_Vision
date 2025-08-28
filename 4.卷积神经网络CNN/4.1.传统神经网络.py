import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
from torchvision import datasets
import torch
data_folder = 'dataset2'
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
        nn.Linear(28 * 28, 1000),
        nn.ReLU(),
        nn.Linear(1000, 10)
    ).to(device)

    loss_fn = nn.CrossEntropyLoss()
    optimizer = Adam(model.parameters(), lr=1e-3)
    return model, loss_fn, optimizer

def train_batch(x, y, model, opt, loss_fn):
    prediction = model(x)
    batch_loss = loss_fn(prediction, y)
    batch_loss.backward()
    opt.step()
    opt.zero_grad()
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

def val_loss(x, y, model, loss_fn):
    with torch.no_grad():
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

ix = 24300#选择一个样本进行鲁棒性测试
plt.imshow(tr_images[ix], cmap='gray')
plt.title(fmnist.classes[tr_targets[ix]])
plt.show()
#对图像进行预处理，执行模型构建时的处理步骤
img = tr_images[ix]/255.#与训练时预处理一致
img = img.view(-1,28*28)
img = img.to(device)

np_output = model(img).cpu().detach().numpy()#model(img)得到原始 logits（未经过归一化），再将张量从计算图中分离出来（不算梯度），转化为numpy数组
a = np.exp(np_output)/np.sum(np.exp(np_output))#softmax 概率分布，将模型的原始输出（logits）转换为表示各类别概率的数值（所有类别概率之和为 1）。
print(a)

#将图像像素从左边第5个，移动到右边第5个，并预测其类别，并将预测结果存储到preds中。
preds = []
for px in range(-5,6):#px为正数时，图像向右移动px个像素，px为负数时，图像向左移动px个像素。即向左平移5个像素，然后逐渐向右平移，直到右边第5个像素。
  #对图像进行预处理
  img = tr_images[ix]/255.#与训练时预处理一致
  img = img.view(28, 28)
  img2 = np.roll(img, px, axis=1)#axis=1表示水平方向移动（0表示竖直方向移动），右侧超出的部分会从左侧补回（循环平移）
  plt.imshow(img2)#显示移动后的图像
  plt.show()
  img3 = torch.Tensor(img2).view(-1,28*28).to(device)#将平移后的图像展平为（784,）的一维张量，也叫784维向量
  np_output = model(img3).cpu().detach().numpy()#softmax概率分布
  preds.append(np.exp(np_output)/np.sum(np.exp(np_output)))
print(preds)
#将预测结果存储到preds中，并绘制热力图。
import seaborn as sns#导入seaborn库，用于绘制热力图。
fig, ax = plt.subplots(1,1, figsize=(12,10))#设置画布大小，1行1列，figsize为画布大小，单位为英寸，12为宽，10为高。fig为画布对象，ax为画布上的子图对象。
plt.title('Probability of each class for various translations')#设置标题
sns.heatmap(np.array(preds), annot=True, ax=ax, fmt='.2f', xticklabels=fmnist.classes, yticklabels=[str(i)+str(' pixels') for i in range(-5,6)], cmap='gray')
#np.array(preds)表示将preds转换为numpy数组，annot=True表示显示每个格子的值，ax=ax表示将热力图绘制在ax上，fmt='.2f'表示小数点后保留两位，xticklabels表示x轴上的标签，yticklabels表示y轴上的标签，cmap='gray'表示使用灰度色彩。
#设置x轴标签为fmnist.classes，y轴标签为[-5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5]+字符串' pixels'，即平移5个像素的结果。
plt.show()
#我们发现，平移后，模型预测的概率分布发生了变化，且变化幅度较大，这是传统神经网络存在的问题，没有学习到平移不变性。