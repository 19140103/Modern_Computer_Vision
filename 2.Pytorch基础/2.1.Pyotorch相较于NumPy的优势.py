import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"  # 添加这行，放在所有库导入之前,避免遇到OMP错误
import torch
import time
import numpy as np

# 1. 创建测试数据
x_torch = torch.rand(1, 6400)  # 1*6400,1行6400列
y_torch = torch.rand(6400, 5000)  # 6400*5000，6400行5000列

# 2. 检查GPU
device = 'cuda' if torch.cuda.is_available() else 'cpu'
assert device == 'cuda', "This exercise requires a GPU"# 断言，如果没有GPU，则退出程序

# 3. GPU上的PyTorch矩阵乘法（计时）
x_gpu, y_gpu = x_torch.to(device), y_torch.to(device)
start = time.time()
# 多次运行取平均（模拟%timeit的多次执行）
for _ in range(1000):
    z = x_gpu @ y_gpu
torch.cuda.synchronize()  # 等待GPU操作完成（关键：确保同步计时准确）
gpu_time = (time.time() - start) / 1000  # 平均每次耗时
print(f"GPU上PyTorch矩阵乘法：{gpu_time:.6f}秒/次")

# 4. CPU上的PyTorch矩阵乘法（计时）
x_cpu, y_cpu = x_torch.cpu(), y_torch.cpu()
start = time.time()
for _ in range(100):  # CPU较慢，减少循环次数
    z = x_cpu @ y_cpu
cpu_torch_time = (time.time() - start) / 100
print(f"CPU上PyTorch矩阵乘法：{cpu_torch_time:.6f}秒/次")
#
# CPU上的NumPy矩阵乘法（计时）
x_np = np.random.random((1, 6400))
y_np = np.random.random((6400, 5000))
start = time.time()  # 记录开始时间
for _ in range(100):  # 循环多次取平均
    z = np.matmul(x_np, y_np)  # 矩阵乘法
cpu_np_time = (time.time() - start) / 100  # 计算平均耗时
print(f"CPU上NumPy矩阵乘法：{cpu_np_time:.6f}秒/次")