##在Sequence构建神经网络的基础上，我们可以保存并加载网络模型。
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
##输出模型摘要
from torchsummary import summary
summary(model, input_size=(2,))  # input_size仅需特征维度，这里是一维张量，表示2个元素的一维向量， “1 个样本的 2 个特征”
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
#############################保存模型#############################
torch.save(model.to('cpu').state_dict(), '8.net_train_20250812.pth')#将模型传输到cpu后保存state_dict,即保存可学习参数的字典文件
#############################加载模型#############################
load_path = '8.net_train_20250812.pth'
model.to(device)#将模型加载到gpu，不要因为map_location=device而漏掉这步，因为可能模型的部分缓冲区仍然在CPU上，导致计算时设备不匹配
model.load_state_dict(torch.load(load_path, map_location=device, weights_only=True))#map_location参数指定模型加载到cpu还是gpu，翻译为“执行位置映射”。weights_only参数指定是否只加载模型参数，而忽略优化器参数，中断后继续 training 时需要用到optimizer.state_dict()。
##验证模型
val = [[8,9],[10,11],[1.5,2.5]]
val = torch.tensor(val).float().to(device)
pred = model(val)
print(pred)
print(val.sum(-1))#sum(-1)表示按最后1个 dimension 进行求和，pytorch中“-1” 表示最后一个维度