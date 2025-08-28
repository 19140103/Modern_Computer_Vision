import torch
import numpy as np
##1.元素级乘法
# x = torch.tensor([[1,2,3,4], [5,6,7,8]])
# print(x * 10)# 元素级乘法
##2.元素级加法
# x = torch.tensor([[1,2,3,4], [5,6,7,8]])
# y = x.add(10)
# print(y)
##3.重塑张量形状
# y = torch.tensor([2, 3, 1, 0]) # y.shape == (4)
# print(y)
# y = y.view(4,1)                # y.shape == (4, 1)
# print(y)
# y = y.reshape(2,2)                # y.shape == (2, 2)
# print(y)
##4.重塑张量形状(指定维度)
# x = torch.randn(10,1,10)# 10x1x10的张量
# print(x)
# z1 = torch.squeeze(x, 1) # similar to np.squeeze()，只能对维度为1的张量进行操作
# # The same operation can be directly performed on
# # x by calling squeeze and the dimension to squeeze out
# z2 = x.squeeze(1)
# print(z2)
# assert torch.all(z1 == z2) # all the elements in both tensors are equal
# print('Squeeze:\n', x.shape, z1.shape, z2.shape)
##5.增加维度的两种方式
# x = torch.randn(10,10)
# print(x.shape)
# # torch.size(10,10)
# z1 = x.unsqueeze(0) #第0个维度增加一个维度
# print(z1.shape)
# z5 = x.unsqueeze(1) #第1个维度增加一个维度
# # torch.size(1,10,10)
# # The same can be achieved using [None] indexing
# # Adding None will auto create a fake dim at the
# # specified axis
# x = torch.randn(10,10)
# z2, z3, z4 = x[None], x[:,None], x[:,:,None]
# print(z2.shape, z3.shape, z4.shape)
#6.不同张量的矩阵乘法
# x = torch.tensor([[1,2,3,4], [5,6,7,8]])
# y = torch.tensor([[1], [1], [1], [1]])
# print(torch.matmul(x, y))
# print(x@y)#等价于torch.matmul(x, y),dot(x, y)一般用于一维张量的乘法
##7.张量的连接
# x = torch.randn(10,10,10)
# z1 = torch.cat([x, x], dim=0) # 按行连接,dim也可以写成axis=0
# print('Cat axis 0:', x.shape, z1.shape)
# z2 = torch.cat([x, x], dim=1) # 按列连接,dim也可以写成axis=1
# print('Cat axis 1:', x.shape, z2.shape)
##8.张量的最大值和最小值
# x = torch.arange(25).reshape(5,5)#0-24的数字排列成5x5的矩阵
# print('Max:', x.shape, x.max())
# print('Max along dim 0:', x.shape, x.max(dim=0))#提取行里面的最大值，第一个元素是最大值，第二个元素是索引
# print('Max along dim 1:', x.shape, x.max(dim=1))#提取列里面的最大值，第一个元素是最大值，第二个元素是索引
##9.置换一个张量对象的维数
# x = torch.randn(10,20,30)
# z = x.permute(2,0,1) # np.permute() 2->0,0->1,1->2
# print('Permute dimensions:', x.shape, z.shape)

