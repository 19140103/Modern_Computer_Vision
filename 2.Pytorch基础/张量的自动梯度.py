import torch
import numpy as np
##1.张量对象的自动梯度
# x = torch.tensor([[2., -1.], [1., 1.]], requires_grad=True)# 定义张量x,并设置requires_grad=True
# print(x)
# out = x.pow(2).sum() # 当out是x的平方和,f(x)=x^2,f'(x)=2x
# print(out)
# out.backward()# 自动计算梯度，并保存在x.grad中，就是 df/dx = 2x
# print(x.grad)
##2.张量自动梯度的应用-链式法则实现反向传播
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
loss = feed_forward(x, y, W)
print(loss)
loss.backward() # 反向传播***就是输出张量loss对输入张量w求偏导数***“（即 ∂loss/∂w,可以理解为∂y/∂x）。
print([w.grad for w in W])# 打印各层的梯度
updated_W = [w-w.grad for w in W]#没有*lr学习率控制，简单的梯度下降
print([w for w in updated_W])# 打印更新后的各层参数