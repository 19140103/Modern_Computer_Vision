##https://github.com/PacktPublishing/Modern-Computer-Vision-with-PyTorch
from copy import deepcopy
import numpy as np
def line():
    print('='*80)
def feed_forward(inputs, outputs, weights):#计算损失
    pre_hidden = np.dot(inputs,weights[0])+ weights[1]
    hidden = 1/(1+np.exp(-pre_hidden))
    out = np.dot(hidden, weights[2]) + weights[3]
    mean_squared_error = np.mean(np.square(out - outputs))
    return mean_squared_error
def update_weights(inputs, outputs, weights, lr):#计算梯度并更新权重，数值微分朴素实现
    original_weights = deepcopy(weights)
    temp_weights = deepcopy(weights)
    updated_weights = deepcopy(weights)
    original_loss = feed_forward(inputs, outputs, original_weights)
    for i, layer in enumerate(original_weights):##同时获取索引和值，enumerate的固定用法
        for index, weight in np.ndenumerate(layer):
            temp_weights = deepcopy(weights)
            temp_weights[i][index] += 0.0001#增加一个很小的量，防止出现0
            _loss_plus = feed_forward(inputs, outputs, temp_weights)
            grad = (_loss_plus - original_loss)/(0.0001)#计算梯度
            updated_weights[i][index] -= grad*lr
    return updated_weights#返回更新后的权重
x = np.array([[1,1]]); y = np.array([[0]])
W = [
    np.array([[-0.0053, 0.3793],
              [-0.5820, -0.5204],
              [-0.2723, 0.1896]], dtype=np.float32).T,#转置
    np.array([-0.0140, 0.5607, -0.0628], dtype=np.float32),
    np.array([[ 0.1528, -0.1745, -0.1135]], dtype=np.float32).T,#转置
    np.array([-0.5516], dtype=np.float32)
]
line()
print('Loss:'.upper())
print(feed_forward(x,y,W))
line()
print('Weights:'.upper())
[print(w) for w in W]
line()
print('Updated Weights:'.upper())
for epx in range(2):##epoch = 2，即迭代2次
    updated_weights = update_weights(x,y,W,1)
    [print(w) for w in updated_weights]
    W = updated_weights#更新权重
print('Final Weights:'.upper())
[print(w) for w in W]