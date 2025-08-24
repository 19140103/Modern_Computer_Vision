import torch
import torch.nn as nn
#转置卷积层（也称为反卷积层）,通常用于上采样（如 U-Net 的解码器部分）。
#output_size = (input_size - 1) × stride + kernel_size - 2 × padding + output_padding
m = nn.ConvTranspose2d(1, 1, 3, stride=2, padding=1, output_padding=1)
input = torch.randn(1, 1, 4, 4)#输入 (N, C, H, W) 维度大小为4x4
output = m(input)
print(output.shape) # torch.Size([1, 1, 8, 8])