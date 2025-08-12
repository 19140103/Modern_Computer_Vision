import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"  # 添加这行，放在所有库导入之前,避免遇到OMP错误
import torch
##定义输入值和输出值，输出值为输入值之和
x = [[1,2],[3,4],[5,6],[7,8]]
y = [[3],[7],[11],[15]]
##将输入值和输出值转化为tensor
X = torch.tensor(x, dtype=torch.float32)
Y = torch.tensor(y, dtype=torch.float32)
##将输入x和输出y数据点注册到GPU中
device = 'cuda' if torch.cuda.is_available() else 'cpu'
X = X.to(device)
Y = Y.to(device)
##定义 neural network
import torch.nn as nn
torch.manual_seed(1)#设置随机种子,确保 reproducible
class MyNeuralNet(nn.Module):#nn.Module是所有神经网络的基类,强制继承
    def __init__(self):
        super().__init__()#初始化父类，确保继承nn.Module的所有属性和方法
        ##定义 neural network layers
        self.input_to_hidden_layer = nn.Linear(2,8)#输入层到隐藏层的线性变换，2表示输入的特征数“x为4个样本2个特征”，8表示隐藏层的神经元数。权重矩阵的形状为(8,2)，转置为(2,8)。偏置为(8,)一维向量同输出特征一致。
        self.hidden_layer_activation = nn.ReLU()#nn.linear()只能学习线性变换，因此需要隐藏层的激活函数，这里使用ReLU对（4,8）的每个元素做非线性变换。
        self.hidden_to_output_layer = nn.Linear(8,1)#偏置为(1,)一维向量同输出特征一致。
    def forward(self, x):#定义前向传播过程
        x = self.input_to_hidden_layer(x)
        x = self.hidden_layer_activation(x)
        x = self.hidden_to_output_layer(x)
        return x
mynet = MyNeuralNet().to(device)#将神经网络实例化并转移到GPU中
############################################验证定义的神经网络Layers和参数#####################################################################
print(mynet.input_to_hidden_layer.weight)#打印“输入层到隐藏层” 这个线性层的权重矩阵，确认line21的结果
mynet.parameters()#可学习参数的迭代器，收集网络中所有需要被优化器更新的参数（权重和偏置），第一组权重（8,2），第二组偏置（8,），第三组权重（1,8），第四组偏置（1,）
for par in mynet.parameters():
    print(par)
##########################################################################################################################################

loss_func = nn.MSELoss()#均方误差损失函数
##定义优化器
from torch.optim import SGD#随机梯度下降优化器
opt = SGD(mynet.parameters(), lr = 0.001)#设置学习率为0.001,SGD优化器可以更新权重矩阵、biras，但是不更新超参数Lr
##训练神经网络
loss_history = []#记录每一轮的损失值
for _ in range(50):
    opt.zero_grad()#清空梯度累积
    loss_value = loss_func(mynet(X),Y)#mynet(X)表示前向传播计算输出值
    loss_value.backward()
    opt.step()#新参数 = 旧参数 - 学习率 × 梯度。
    loss_history.append(loss_value.item())#将损失值存入 loss_history 列表
##绘制损失值变化图
import matplotlib.pyplot as plt
plt.plot(loss_history)
plt.title('Loss variation over increasing epochs')
plt.xlabel('epochs')
plt.ylabel('loss value')
plt.show()