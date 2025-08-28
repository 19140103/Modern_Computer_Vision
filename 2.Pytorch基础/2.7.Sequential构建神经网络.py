x = [[1,2],[3,4],[5,6],[7,8]]
y = [[3],[7],[11],[15]]
import torch
import torch.nn as nn
import numpy as np
from torch.utils.data import Dataset, DataLoader
device = 'cuda' if torch.cuda.is_available() else 'cpu'
class MyDataset(Dataset):
    def __init__(self, x, y):
        self.x = torch.tensor(x).float().to(device)
        self.y = torch.tensor(y).float().to(device)
    def __getitem__(self, ix):
        return self.x[ix], self.y[ix]
    def __len__(self):
        return len(self.x)
ds = MyDataset(x, y)
dl = DataLoader(ds, batch_size=2, shuffle=True)
##Sequential构建模型
model = nn.Sequential(
    nn.Linear(2, 8),
    nn.ReLU(),
    nn.Linear(8, 1)
).to(device)

##在终端执行如下命令安装torchsummary：pip install torchsummary
##可视化模型结构
from torchsummary import summary
summary(model, input_size=(2,))  # input_size：一维张量，包含两个特征， x 的每个样本 [1,2]、[3,4] 等，特征数 = 2,默认批次-1指的是任意批次大小
##输出结果：output Shape: [-1,8],"-1"表示batch size，表示批次大小可变，“8” 表示输出维度。
##训练模型
loss_func = nn.MSELoss()
from torch.optim import SGD
opt = SGD(model.parameters(), lr = 0.001)
import time
loss_history = []
start = time.time()
for _ in range(50):
    for ix, iy in dl:
        opt.zero_grad()
        loss_value = loss_func(model(ix),iy)
        loss_value.backward()
        opt.step()
        loss_history.append(loss_value)
end = time.time()
print(end - start)
##验证模型
val = [[8,9],[10,11],[1.5,2.5]]
val = torch.tensor(val).float().to(device)
pred = model(val)
print(pred)
print(val.sum(-1))#sum(-1)表示按最后1个 dimension 进行求和，pytorch中“-1” 表示最后一个维度