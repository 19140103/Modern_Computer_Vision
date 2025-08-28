import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"  # 添加这行，放在所有库导入之前,避免遇到OMP错误
from torch.utils.data import Dataset, DataLoader #数据加载和预处理的核心工具
import torch
import torch.nn as nn
torch.manual_seed(1)#设置随机种子,确保 reproducible
##1.导入数据并将数据转换为浮点数张量并将其放到GPU上
x = [[1,2],[3,4],[5,6],[7,8]]
y = [[3],[7],[11],[15]]
X = torch.tensor(x).float()
Y = torch.tensor(y).float()
device = 'cuda' if torch.cuda.is_available() else 'cpu'
X = X.to(device)
Y = Y.to(device)
##2.定义数据集类
class MyDataset(Dataset):#继承Dataset类,实现自定义数据集的基本接口
    def __init__(self, x, y):#初始化数据集，接收数据x和标签y存储为实例属性
        self.x = x
        self.y = y
    def __len__(self):#返回数据集的长度（样本总数4）
        return len(self.x)
    def __getitem__(self, ix):
        return self.x[ix], self.y[ix]#返回第ix个样本的输入和标签，当ix=0时，返回(tensor([1., 2.]), tensor([3.]))

ds = MyDataset(X, Y)# 创建数据集实例
##3.创建数据加载器，将数据集分成批大小为2的小批量，并打乱顺序。4个样本被分成2个批，每个批大小为2。
## 第一批可能是 ([[1,2], [5,6]], [[3], [11]])，第二批可能是 ([[3,4], [7,8]], [[7], [15]])，bach_size=2批次大小，bach=2表示分成2个批次。
# shuffle=True表示每个epoch开始时，将数据集打乱顺序
dl = DataLoader(ds, batch_size=2, shuffle=True)#dl为数据加载器实例，直接用批次数据训练
##4.定义模型，这里用一个简单的线性模型
class MyNeuralNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.input_to_hidden_layer = nn.Linear(2,8)
        self.hidden_layer_activation = nn.ReLU()
        self.hidden_to_output_layer = nn.Linear(8,1)
    def forward(self, x):
        x = self.input_to_hidden_layer(x)
        x = self.hidden_layer_activation(x)
        x = self.hidden_to_output_layer(x)
        return x
mynet = MyNeuralNet().to(device)
##5.定义损失函数和优化器
loss_func = nn.MSELoss()
from torch.optim import SGD
opt = SGD(mynet.parameters(), lr = 0.001)
##6.训练模型
import time
loss_history = []
start = time.time()
for _ in range(50):
    for data in dl:
        x, y = data#data是一批数据，x是输入，y是标签，见第24行描述
        opt.zero_grad()
        loss_value = loss_func(mynet(x),y)
        loss_value.backward()
        opt.step()
        loss_history.append(loss_value.cpu().item())#需要将loss值放入CPU中，方便可视化
end = time.time()
print(end - start)
##6.可视化训练过程
import matplotlib.pyplot as plt
plt.plot(loss_history)
plt.title('Loss variation over increasing epochs')
plt.xlabel('epochs')
plt.ylabel('loss value')
plt.show()
##7.验证模型效果，预测新的数据点
val_x = [[10,11]]
val_x = torch.tensor(val_x).float().to(device)
a = mynet(val_x)#原训练模型结果在内存中，这里直接调用
print(a)