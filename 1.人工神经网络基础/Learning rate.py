##https://github.com/PacktPublishing/Modern-Computer-Vision-with-PyTorch
from copy import deepcopy
import numpy as np

x = [[1], [2], [3], [4]]
y = [[3], [6], [9], [12]]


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
            grad = (_loss_plus - org_loss) / (0.0001)
            updated_weights[i][index] -= grad * lr
    return updated_weights


W = [np.array([[0]], dtype=np.float32), np.array([[0]], dtype=np.float32)]

weight_value = []
bias_value = []
for epx in range(1000):
    W = update_weights(x, y, W, 0.01)
    weight_value.append(W[0][0][0])
    bias_value.append(W[1][0][0])



import matplotlib.pyplot as plt

plt.plot(weight_value)
plt.title('Weight value over increasing epochs')
plt.xlabel('Epochs')
plt.ylabel('Weight value')

plt.plot(bias_value)
plt.title('Bias value over increasing epochs')
plt.xlabel('Epochs')
plt.ylabel('Bias value')
plt.show()
