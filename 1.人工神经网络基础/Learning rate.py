##https://github.com/PacktPublishing/Modern-Computer-Vision-with-PyTorch
from copy import deepcopy
import numpy as np

x = [[1], [2], [3], [4]]
y = [[3], [6], [9], [12]]
#y = 3x + b

def feed_forward(inputs, outputs, weights):
    out = np.dot(inputs, weights[0]) + weights[1]
    mean_squared_error = np.mean(np.square(out - outputs))
    return mean_squared_error


def update_weights(inputs, outputs, weights, lr):
    original_weights = deepcopy(weights)
    org_loss = feed_forward(inputs, outputs, original_weights)
    updated_weights = deepcopy(weights)
    for i, layer in enumerate(original_weights):
        for index, weight in np.ndenumerate(layer):
            temp_weights = deepcopy(weights)
            temp_weights[i][index] += 0.0001
            _loss_plus = feed_forward(inputs, outputs, temp_weights)
            grad = (_loss_plus - org_loss) / (0.0001)# 扰动值
            updated_weights[i][index] -= grad * lr
    return updated_weights


W = [np.array([[0]], dtype=np.float32), np.array([[0]], dtype=np.float32)]# weight and bias initialization,输入4*1,输出4*1，则需要 1个权重矩阵，1个偏置矩阵，权重矩阵初始化为0，偏置矩阵初始化为0

weight_value = []
bias_value = []
for epx in range(1000):
    W = update_weights(x, y, W, 0.01)#学习率就是0.01（步长），一般都会用adm动态调整学习率，但这里为了简单，就用固定学习率。
    weight_value.append(W[0][0][0])# weight value,通过三次索引的方式，取出权重矩阵的第一个元素
    bias_value.append(W[1][0][0])# bias value,通过三次索引的方式，取出偏置矩阵的第一个元素



import matplotlib.pyplot as plt

plt.plot(weight_value)#权重变化曲线是判断学习率是否合适的关键，如果学习率过大，权重变化曲线会震荡，如果学习率过小，权重变化曲线会很平滑。当学习率合适时，权重变化曲线会呈现平滑曲线，即不太陡也不太平缓。
plt.title('Weight value over increasing epochs')
plt.xlabel('Epochs')
plt.ylabel('Weight value')

plt.plot(bias_value)# 偏置值变化曲线与权重值变化曲线类似，也是判断学习率是否合适的关键。相当于y = k * x + b，b为偏置。
plt.title('Bias value over increasing epochs')
plt.xlabel('Epochs')
plt.ylabel('Bias value/Weight value')
plt.show()
