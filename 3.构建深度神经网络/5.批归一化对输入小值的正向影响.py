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
from torch.utils.data import Dataset, DataLoader# Utilities工具包
import torch
import torch.nn as nn
device = 'cuda' if torch.cuda.is_available() else 'cpu'
class FMNISTDataset(Dataset):
    def __init__(self, x, y):
        x = x.float()/(255*10000)#将输入值缩放到0-0.0001之间
        x = x.view(-1,28*28)
        self.x, self.y = x, y
    def __getitem__(self, ix):
        x, y = self.x[ix], self.y[ix]
        return x.to(device), y.to(device)
    def __len__(self):
        return len(self.x)

from torch.optim import SGD, Adam
def get_model():
    class neuralnet(nn.Module):#多层感知机（Multi-Layer Perceptron，MLP）是全连接层FC的 “有序组合”，通过多层全连接 + 非线性激活，实现对复杂非线性关系的拟合。
        def __init__(self):
            super().__init__()
            self.input_to_hidden_layer = nn.Linear(784,1000)
            self.batch_norm = nn.BatchNorm1d(1000)##新增批归一化层，一般归一化和x/255结合使用，解决不同阶段的问题
            self.hidden_layer_activation = nn.ReLU()
            self.hidden_to_output_layer = nn.Linear(1000,10)
        def forward(self, x):#返回输出层的值x2和隐藏层的激活值x1，稍微复杂的网络需要手动编写forward函数，简单网络可以直接使用sequencial
            x = self.input_to_hidden_layer(x)
            x1 = self.hidden_layer_activation(x)
            x2= self.hidden_to_output_layer(x1)
            return x2, x1
        # def forward(self, x):##对应新增批归一化层的前向传播
        #     x = self.input_to_hidden_layer(x)
        #     x0 = self.batch_norm(x)
        #     x1 = self.hidden_layer_activation(x0)
        #     x2= self.hidden_to_output_layer(x1)
        #     return x2, x1
    model = neuralnet().to(device)

    loss_fn = nn.CrossEntropyLoss()
    optimizer = Adam(model.parameters(), lr=1e-3)
    return model, loss_fn, optimizer

def train_batch(x, y, model, opt, loss_fn):
    prediction = model(x)[0]#多个 outputs 使用 [0] 索引
    batch_loss = loss_fn(prediction, y)
    batch_loss.backward()
    opt.step()
    opt.zero_grad()
    return batch_loss.item()

def accuracy(x, y, model):
    with torch.no_grad():#不计算梯度
        prediction = model(x)[0]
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
    prediction = model(x)[0]
    val_loss = loss_fn(prediction, y)
    return val_loss.item()

trn_dl, val_dl = get_data()
model, loss_fn, optimizer = get_model()
train_losses, train_accuracies = [], []# 训练集：所有epoch的损失和准确率
val_losses, val_accuracies = [], []# 验证集：所有epoch的损失和准确率
for epoch in range(100):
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
###绘制损失和准确度曲线
epochs = np.arange(100)+1
import matplotlib.ticker as mtick
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
plt.subplot(211)
plt.plot(epochs, train_losses, 'bo', label='Training loss')
plt.plot(epochs, val_losses, 'r', label='Validation loss')
#plt.gca().xaxis.set_major_locator(mticker.MultipleLocator(1))
plt.title('Training and validation loss with very small input values')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.legend()
plt.grid('off')
#plt.show()
plt.subplot(212)
plt.plot(epochs, train_accuracies, 'bo', label='Training accuracy')
plt.plot(epochs, val_accuracies, 'r', label='Validation accuracy')
#plt.gca().xaxis.set_major_locator(mticker.MultipleLocator(1))
plt.title('Training and validation accuracy with very small input values')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
#plt.ylim(0.8,1)
plt.gca().set_yticklabels(['{:.0f}%'.format(x*100) for x in plt.gca().get_yticks()])
plt.legend()
plt.grid('off')
plt.show()
#hist绘制隐藏层节点值的分布直方图,detach分离张量与计算图，避免后续操作影响梯度，通过展平为一维数组后绘制直方图
plt.hist(model(x)[1].cpu().detach().numpy().flatten())
plt.title("Hidden layer node values' distribution")
plt.show()
# 第一步：connecting input to hidden layer:输入到隐藏层的连接分布，x表示输入的原始值，y表示该值出现的频率。需要关注x轴的分布均匀，若高度集中在0附近呈尖峰状，无明显正负分化，单正 - 单负，说明特征极端，该层没有学到有效特征。
# 第二步：Hidden layer node values' distribution:隐藏层节点的激活值分布，x轴代表经过激活函数后的结果，y表示该值出现的频率。若集中在某一区间（如0），说明该区间的激活值比较集中，可能出现欠拟合现象，没有学到有效特征。若分布极端大且分散，说明该层的激活值没有被充分利用，且过拟合放大无关特征。
# 第三步：connecting hidden to output layer:隐藏层到输出层的连接分布，x轴表示不同类别的原始预测分数，也是需要均匀
##可视化神经网络中所有参数（权重和偏置）的分布
for ix, par in enumerate(model.parameters()):
  if(ix==0):#第一个参数是输入到隐藏层的连接权重，分布接近均值为 0 的正态分布（如[-0.5, 0.5]），数值分散但不过度极端
      plt.hist(par.cpu().detach().numpy().flatten())
      #plt.xlim(-2,2)
      plt.title('Distribution of weights conencting input to hidden layer')
      plt.show()
  elif(ix ==1):#第二个参数是隐藏层的偏置，分布接近均值为 0 的正态分布（如[-0.5, 0.5]），数值分散但不过度极端
      plt.hist(par.cpu().detach().numpy().flatten())
      #plt.xlim(-2,2)
      plt.title('Distribution of biases of hidden layer')
      plt.show()
  elif(ix==2):#第三个参数是隐藏层到输出层的连接权重，分布接近均值为 0 的正态分布（如[-1, 1]），数值分散但不过度极端
      plt.hist(par.cpu().detach().numpy().flatten())
      #plt.xlim(-2,2)
      plt.title('Distribution of weights conencting hidden to output layer')
      plt.show()
  elif(ix ==3):#第四个参数是输出层的偏置，分布与输出类别匹配（如 10 个类别对应 10 个偏置，数值分散在[-1, 1]），辅助调整类别预测的基准线。
      plt.hist(par.cpu().detach().numpy().flatten())
      #plt.xlim(-2,2)
      plt.title('Distribution of biases of output layer')
      plt.show()