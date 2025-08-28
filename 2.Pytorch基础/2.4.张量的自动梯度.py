import torch
import numpy as np
#1.张量对象的自动梯度
# x = torch.tensor([[2., -1.], [1., 1.]], requires_grad=True)# 定义张量x,并设置requires_grad=True
# print(x)
# out = x.pow(2).sum() # 当out是x的平方和,f(x)=x^2,f'(x)=2x
# print(out)
# out.backward()# 自动计算梯度，并保存在x.grad中，就是 df/dx = 2x
# print(x.grad)
#2.张量自动梯度的应用-链式法则实现反向传播
x = np.array([[1,1]])
y = np.array([[0]])
x, y = [torch.tensor(i).float() for i in [x,y]]# 转换为张量
W = [
    np.array([[-0.0053, 0.3793],
              [-0.5820, -0.5204],
              [-0.2723, 0.1896]], dtype=np.float32).T,
    np.array([-0.0140, 0.5607, -0.0628], dtype=np.float32),
    np.array([[0.1528, -0.1745, -0.1135]], dtype=np.float32).T,
    np.array([-0.5516], dtype=np.float32)
]

W = [torch.tensor(i, requires_grad=True) for i in W]# 转换为张量并设置requires_grad=True
def feed_forward(inputs, outputs, weights):
    pre_hidden = torch.matmul(inputs,weights[0])+ weights[1]
    hidden = 1/(1+torch.exp(-pre_hidden))# sigmoid激活函数
    out = torch.matmul(hidden, weights[2]) + weights[3]
    mean_squared_error = torch.mean(torch.square(out - outputs))
    return mean_squared_error

for epoch in range(3):  # 迭代3次
    loss = feed_forward(x, y, W)
    print(f"第{epoch + 1}次迭代，损失：{loss.item()}")
    loss.backward()  # 第1次反向传播：计算梯度并存在W[i].grad中
    # 反向传播***就是输出张量loss对输入张量w求偏导数***“（即 ∂loss/∂w,可以理解为∂y/∂x）。
    # 如果这里不清空梯度，下一次backward()会累加到W[i].grad中，导致梯度爆炸。
    with torch.no_grad():#关闭梯度计算，避免反向传播过程中计算梯度
        for i in range(len(W)):
            W[i] -= W[i].grad  # 参数更新 learning_rate * W[i].grad，学习率乘以W[i]的梯度
            W[i].grad.zero_()  # 清空当前参数的梯度，避免累加
            print(f"第{i+1}层参数更新后的值：{W[i]}")#注意定义原始W时，使用了转置T，所以注意输入和输出的维度是一样的。