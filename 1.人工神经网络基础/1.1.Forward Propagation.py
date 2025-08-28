#前向传播算法
import numpy as np
def feed_forward(inputs, outputs, weights):
    pre_hidden = np.dot(inputs, weights[0]) + weights[1]#weights[1]隐藏层的偏置，weights[0]输入层到隐藏层的权重
    hidden = 1 / (1 + np.exp(-pre_hidden))#sigmoid函数
    pred_out = np.dot(hidden, weights[2]) + weights[3]#weights[3]输出层的偏置，weights[2]隐藏层到输出层的权重
    mean_squared_error = np.mean(np.square(pred_out - outputs))#均方误差MSE，作用于连续值输出，离散问题用交叉熵代替
    return mean_squared_error #返回MSE，也就是说前向传播返回的是损失函数的值，用于反向传播更新权重
