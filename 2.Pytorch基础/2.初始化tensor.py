
#Ctrl+/表示注释的含义，再次按下，则取消注释
import torch
## 1.初始化tensor
# x = torch.tensor([[1,2]])
# y = torch.tensor([[1],[2]])
# print(x.shape)
# # # torch.Size([1,2]) # one entity of two items
# print(y.shape)
# # # torch.Size([2,1]) # two entities of one item each
#  print(x.dtype)
##2.张量内数据类型强制转换
# x = torch.tensor([False, 1, 2.0])
# print(x)
# # tensor([0., 1., 2.])
##3.生成全0或全1的张量
# t1 = torch.zeros((3, 4))
# t2 = torch.ones((2, 3, 4))
##4.生成随机数的张量0-10之间
#torch.randint(0, 10, (3, 4))
##5.生成随机数的张量0-1之间
# print(torch.rand(3, 4))
##6.从numpy数组转换为张量
# import numpy as np
# x = np.array([[10,20,30],[2,3,4]])
# y = torch.tensor(x)
# print(type(x), type(y), x, y)

