import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"  # 添加这行，放在所有库导入之前,避免遇到OMP错误
from torchvision import datasets# We will use the FashionMNIST dataset
import torch
data_folder = 'dataset2' # This can be any directory you want
# to download FMNIST to
##1.下载数据集，数据集一般分为训练集、测试集、验证集，训练集用于训练模型，测试集用于评估模型的性能，训练集一般在训练集中选取一部分作为验证集，用于模型的超参数调优,训练过程中使用验证集进行超参数的调整，训练集效果好验证集效果差，一般就是出现了过拟合。一般训练出很多模型，用验证集做模型的选择。
fmnist = datasets.FashionMNIST(data_folder, download=True, train=True)#‘实例化’了FashionMNIST数据集，并下载数据集。train=True：表示加载的是训练集（包含 60,000 张图像），若设为False则加载测试集（10,000 张图像）。
##2.提取数据集中的图像和标签
tr_images = fmnist.data#获取训练集中的图像数据，返回一个 PyTorch 张量（Tensor）。张量的形状是 (60000, 28, 28)，表示包含 60000 张图像，每张图像是 28×28 像素的灰度图（单通道）。
tr_targets = fmnist.targets#获取训练集中的标签数据，返回一个 PyTorch 张量（Tensor）。
##3.打印数据集的基本信息
unique_values = tr_targets.unique()#获取训练集中标签的唯一值，返回一个 PyTorch 张量（Tensor）。FashionMNIST是 tensor([0, 1, 2, 3, 4, 5, 6, 7, 8, 9])，表示有 10 个不同的类别。
print(f'tr_images & tr_targets:\n\tX - {tr_images.shape}\n\tY - {tr_targets.shape}\n\tY - Unique Values : {unique_values}')#打印数据集的基本信息
print(f'TASK:\n\t{len(unique_values)} class Classification')
print(f'UNIQUE CLASSES:\n\t{fmnist.classes}')#打印数据集的类别信息，fmnist.classes是一个列表，包含 10 个类别的名称。
##4.为10个类别分别可视化给出10个随机图像样本
import matplotlib.pyplot as plt
import numpy as np
R, C = len(tr_targets.unique()), 10#设置每行显示10个图像，共有10个类别。固定每个类别展示10个样本图像。
fig, ax = plt.subplots(R, C, figsize=(10,10))#创建画布，设置画布大小为10x10。fig是整个画布对象，ax是一个包含所有子图的二维数组（10 行 10 列）。
for label_class, plot_row in enumerate(ax):#遍历每一行的子图的数组，label_class是当前循环中正处理的类别即行，plot_row是当前行的所有子图的数组。
    #获取数据集中所有属于特定类别的图像索引
    label_x_rows = np.where(tr_targets == label_class)[0]#lable_class是当前循环中正处理的类别，tr_targets == label_class 会生成一个布尔数组，其中为True的位置表示该索引对应的图像属于label_class这个类别，获取当前类别所有索引后，选取第0列即当前的元素，即为该类别的图像索引。
    for plot_cell in plot_row:#遍历每一行的子图的数组，plot_cell是当前循环中正处理的子图。
        plot_cell.grid(False); plot_cell.axis('off')#关闭子图的网格线和坐标轴。
        ix = np.random.choice(label_x_rows)#随机选到一个属于label_class的图像索引，“第22行的[0]”。
        x, y = tr_images[ix], tr_targets[ix]#获取当前类别的第ix个图像，x是图像数据，y是标签数据（grouth truth）。
        plot_cell.imshow(x, cmap='gray')
plt.tight_layout()#调整子图间的间距，使得子图紧凑。
plt.show()#显示图像。