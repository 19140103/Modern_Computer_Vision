# ==============================================
# 1. 导入依赖库
# ==============================================
import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm #显示 tqdm 进度条
from sklearn.model_selection import train_test_split  # 用于划分训练集和验证集
#PyTorch及相关库
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, Subset
from torchvision import transforms
# 医学图像增强库
import albumentations as A
from albumentations.pytorch import ToTensorV2
# 检查并下载DRIVE数据集，尺寸固定为584×565（宽 × 高），任务是分割细血管结构，属于像素级语义分割（需要捕捉局部细节和边缘信息）
# test文件下的1st_manual：常规评估时的 “真实标签”，2nd_manual：用于分析标注者差异（不同标注者标注的MASK），辅助判断任务难度和模型性能上限，是数据集提供的 “辅助评估资源”。
# mask文件为视盘文件，在train_epoch和evaluate函数中，使用视盘掩码过滤掉视盘区域的损失计算。计算DICE评估时也排除视盘区域。
#网盘：https://pan.baidu.com/s/1Tjkrx2B9FgoJk0KviA-rDw   密码：8no8

# ----------------------------
# 1. 数据集类定义
# ----------------------------
class SegmentationDataset(Dataset):#定义数据集类，可直接与DataLoader结合使用，方便进行批量加载和并行处理
    def __init__(self, images_dir, masks_dir, disc_masks_dir=None, transform=None):#transform=None默认值，是为了适应数据是否预处理/增强的操作，避免强制要求,main中定义则
        self.images_dir = images_dir#保存图像目录路径
        self.masks_dir = masks_dir#保存masks目录路径
        self.disc_masks_dir = disc_masks_dir#视盘掩码目录
        self.transform = transform#保存数据转换函数
        self.images = [f for f in os.listdir(images_dir) if f.endswith(('png', 'jpg', 'jpeg', 'tif', 'tiff'))]#获取图像文件名列表
        # 检查图像与掩码文件匹配性
        self._check_files()

    def __len__(self):#Dataset类要求实现该方法，返回数据集大小
        return len(self.images)

    def __getitem__(self, idx):#Dataset类要求实现该方法，建立图像文件与掩码文件的对应关系，根据索引 idx 加载并返回对应的图像和其分割掩码。
        img_name = self.images[idx]#根据索引获取图像文件名
        #提取前缀（如"01_training.tif" → "01"）
        prefix = img_name.split("_")[0]
        # 构建图像和血管掩码路径（DRIVE的1st_manual掩码格式为"01_manual1.gif"）
        img_path = os.path.join(self.images_dir, img_name)#构建图像文件路径
        mask_name = prefix + "_manual1.gif"
        mask_path = os.path.join(self.masks_dir, mask_name)#构建掩码文件路径
        # 读取图像和血管掩码
        image = cv2.imread(img_path)#使用 OpenCV 的imread函数读取图像
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)  # 默认读取的是BGR图像转换为RGB格式
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)  # 读取掩码文件，并转为灰度图，因为掩码的核心作用是标记每个像素的类别（如 0 = 背景、1 = 目标 A、2 = 目标 B），单通道完全能满足需求。
        if mask is None: # 添加错误提示
            raise ValueError(f"无法读取掩码文件：{mask_path}")
        # 调整尺寸
        image = cv2.resize(image, (448, 448))#将图像和掩码都调整为 224x224 的尺寸
        mask = cv2.resize(mask, (448, 448), interpolation=cv2.INTER_NEAREST)  # 掩码文件的格式通常与普通图像一致（如PNG、JPG），放缩用最近邻插值,不能有中间值，（如 0 = 背景、1 = 猫、2 = 狗），这些值是离散的整数，不能有中间值（如 1.5 是无意义的）。
        #将 mask 转换为 0-1 范围，因为原来是灰度图，在语义分割等任务中，计算损失函数（如交叉熵损失）时，框架要求标签必须是 0-1 范围的整数张量，不能简单的/255。
        mask = (mask > 0).astype(np.uint8)#将(mask > 0)的结果为布尔型，类型转换为uint8(无符号8位int)类型，即0或1，方便后续计算。

        # 读取视盘掩码（如果提供了目录）
        disc_mask = None#先进行变量初始化，避免后续判断时出错。逻辑是：如果没有提供视盘掩码目录，则视盘掩码为None，不进行任何处理；如果提供了视盘掩码目录，则读取视盘掩码文件，并调整尺寸，将视盘区域标记为0，非视盘区域标记为1。
        if self.disc_masks_dir is not None:#严格不等于None，因为None表示没有提供视盘掩码目录。不加is not none不够严谨。
            # 视盘掩码文件名格式：01_training_mask.gif 或 01_test_mask.gif
            if 'training' in self.images_dir:
                disc_mask_name = f"{prefix}_training_mask.gif"
            else:
                disc_mask_name = f"{prefix}_test_mask.gif"
            disc_mask_path = os.path.join(self.disc_masks_dir, disc_mask_name)
            disc_mask = cv2.imread(disc_mask_path, cv2.IMREAD_GRAYSCALE)
            if disc_mask is not None:
                disc_mask = cv2.resize(disc_mask, (448, 448), interpolation=cv2.INTER_NEAREST)
                # 视盘区域为0，非视盘区域为1（用于后续排除视盘）
                disc_mask = (disc_mask == 0).astype(np.uint8)#判断是否属于视盘区域，将其标记为0，非视盘区域标记为1。

        # 应用转换
        if self.transform:#如果有数据预处理/增强操作，则应用
            augmented = self.transform(image=image, mask=mask)  # 同步增强图像和掩码
            image = augmented['image']#取出增强后的图像，已被转为Tensor
            mask = augmented['mask'].long()  # 将增强后的MASK掩码转换为长整型张量，因为原来是uint8，在语义分割等任务中，计算损失函数（如交叉熵损失）时，框架要求标签必须是长整型张量。
            # 转换视盘掩码
            if disc_mask is not None:
                disc_mask = torch.from_numpy(disc_mask).long()#torch.from_numpy是将numpy数组转为Pytorch张量。要和Image和Mask保证空间性一致，所以就算不需要数据增强，也要在此转换成long类型。
        # 根据是否有视盘掩码返回不同结果
        if disc_mask is not None:
            return image, mask, disc_mask
        else:
            return image, mask

    def _check_files(self):#"_"开头表示私有方法，不建议直接调用，这里用于检查图像与掩码文件匹配性
        """检查掩码文件是否存在，避免运行时错误"""
        for img_name in self.images:
            prefix = img_name.split("_")[0]
            mask_name = f"{prefix}_manual1.gif"
            mask_path = os.path.join(self.masks_dir, mask_name)
            if not os.path.exists(mask_path):
                raise FileNotFoundError(f"血管掩码文件不存在：{mask_path}")

            # 检查视盘掩码
            if self.disc_masks_dir is not None:
                if 'training' in self.images_dir:
                    disc_mask_name = f"{prefix}_training_mask.gif"
                else:
                    disc_mask_name = f"{prefix}_test_mask.gif"

                disc_mask_path = os.path.join(self.disc_masks_dir, disc_mask_name)
                if not os.path.exists(disc_mask_path):
                    raise FileNotFoundError(f"视盘掩码文件不存在：{disc_mask_path}")


# ----------------------------
# 2. U-Net模型定义
# ----------------------------
# 1.双层卷积：对输入特征图进行两次连续的卷积操作，在保持空间尺寸不变的前提下，提取更复杂的特征。
class DoubleConv(nn.Module):
    """(卷积 => BN => ReLU) * 2"""
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),#BatchNorm2d网络层，对输入进行归一化处理，均值接近 0，方差接近 1，使得输入在各层之间具有相同的标准正正态分布，加速模型训练收敛，缓解梯度消失问题，增加模型稳定性。
            nn.ReLU(inplace=True),#inplace=True表示可以直接在原内存地址上修改，节省内存开销。
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
    def forward(self, x):
        return self.double_conv(x)

# 2.下采样模块：特征图尺寸宽和高各减半。 通道数翻倍（如 64→128→256→512），增加特征表达能力。
class Down(nn.Module):
    """下采样：MaxPool => DoubleConv"""
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.maxpool_conv = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv(in_channels, out_channels)
        )

    def forward(self, x):
        return self.maxpool_conv(x)

# 3.上采样模块：将上采样后的特征图与上一层的特征图拼接，并进行卷积操作。
class Up(nn.Module):
    """上采样 + 拼接 + DoubleConv"""
    def __init__(self, in_channels, out_channels, bilinear=True):
        super().__init__()
        # 如果使用双线性插值，就不需要转置卷积
        if bilinear:#布尔值，指定上采样方式，使用双线性插值。
            self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)#scale_factor=2，放大2倍。使用bilinear双线性插值算法计算新像素值（基于周围 4 个像素的加权平均），速度快，但精度低。align_corners=True确保上采样时角落像素的坐标对齐，减少边缘失真。
            self.conv = DoubleConv(in_channels, out_channels)#上采样后的特征图会与编码器的特征图拼接（通道数相加），再通过DoubleConv压缩通道数至out_channels。
        else:
            self.up = nn.ConvTranspose2d(in_channels // 2, in_channels // 2, kernel_size=2, stride=2)#转置卷积是可学习的（有训练参数），精度要求较高时，可以使用该方法。两个in_channel是因为需要保持输入通道和输出通道相同，只需要进行上采样，通道数在DoubleConv中进行压缩。
            self.conv = DoubleConv(in_channels, out_channels)
    def forward(self, x1, x2):# x1高级语义：解码器当前层的特征图（需要上采样）；x2低级细节：编码器的上一层特征图（需要拼接）。
        x1 = self.up(x1)# 上采样：将x1放大到与x2相同尺寸
        # 计算x2与上采样后x1的尺寸差异
        diffY = x2.size()[2] - x1.size()[2]# 高度方向的差异（PyTorch中维度2是高度）
        diffX = x2.size()[3] - x1.size()[3]# 宽度方向的差异（维度3是宽度）
        x1 = nn.functional.pad(x1, [diffX // 2, diffX - diffX // 2,
                                    diffY // 2, diffY - diffY // 2])#对x1进行边缘填充，参数是填充的像素数，顺序为[左, 右, 上, 下]。
        x = torch.cat([x2, x1], dim=1)#dim=1表示按通道拼接：将x2和x1的通道数相加，并拼接到一起。
        return self.conv(x)#使用类的conv属性(line 90)，将x2和x1拼接后，通过DoubleConv进行卷积操作。

# 4.输出卷积层：将特征映射到类别数。
class OutConv(nn.Module):
    """输出卷积层：将特征映射到类别数"""
    def __init__(self, in_channels, out_channels):#in_channels是解码器最后一层输出的通道数，out_channels是类别数。
        super(OutConv, self).__init__()#super()明确继承路径，可以简化为super().__init__()，因为类名是当前类名。
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)#定义了一个 1×1 卷积层，实现特征图到类别数的映射。
    def forward(self, x):
        return self.conv(x)#例如：[2, 64, 224, 224] -> [2, 1, 224, 224]（不带背景），[2, 64, 224, 224] -> [2, 2, 224, 224]（带背景）每一个像素点对应一个类别。

# 5.UNet模型：将上述模块组合成一个UNet模型。
class UNet(nn.Module):# nn.Module 是 PyTorch 框架为神经网络模块设计的基类，继承该类可以方便地实现网络的构建、训练、评估等功能。
    def __init__(self, n_channels, n_classes, bilinear=True):
        super(UNet, self).__init__()#子类 UNet 正确继承并初始化父类 nn.Module 的功能。
        self.n_channels = n_channels
        self.n_classes = n_classes
        self.bilinear = bilinear

        self.inc = DoubleConv(n_channels, 64)#创建类的实例属性inc，即编码器的第一层，输入通道数为n_channels，输出通道数为64。
        self.down1 = Down(64, 128)
        self.down2 = Down(128, 256)
        self.down3 = Down(256, 512)
        factor = 2 if bilinear else 1
        self.down4 = Down(512, 1024 // factor)

        self.up1 = Up(1024, 512 // factor, bilinear)#创建类的实例属性up1，即解码器的第一层，输入通道数为1024，编码器down4输出通道数512,+down3输出通道数512，输出通道数为512//factor。
        self.up2 = Up(512, 256 // factor, bilinear)#这个输入是前一层UP1的输出256+down2输出256，输出通道数为256//factor，符合跳跃连接的要求。
        self.up3 = Up(256, 128 // factor, bilinear)
        self.up4 = Up(128, 64, bilinear)
        self.outc = OutConv(64, n_classes)

    def forward(self, x):# 前向传播，展现跳跃连接的效果。
        x1 = self.inc(x)#是 DoubleConv 网络模块的实例，它包含了可执行的张量处理逻辑（在 forward 中定义）。
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)
        x = self.up1(x5, x4)# x5是解码器深层特征，x4是编码器对应层的浅层特征
        x = self.up2(x, x3)# x是解码器上一层的输出，x3是编码器对应层的浅层特征
        x = self.up3(x, x2)
        x = self.up4(x, x1)
        logits = self.outc(x)#logits 是网络输出的 “原始分数张量”，形状为 (批量大小, 类别数, 高度, 宽度)，包含了每个像素属于各类别的原始预测信息。是后续生成分割mask（预测）的基础。
        return logits


# ----------------------------
# 3. 训练和评估函数
# ----------------------------
def train_epoch(model, dataloader, criterion, optimizer):#单轮训练函数，model是UNet模型，dataloader是训练集数据加载器，criterion是损失函数，optimizer是优化器，外部定义内部使用提高代码灵活性。
    model.train()
    total_loss = 0.0
    for images, masks, disc_masks in tqdm(dataloader, desc="训练中"):#显示 tqdm 进度条，desc是进度条前面的文字。
        images, masks, disc_masks = images.to(device), masks.to(device), disc_masks.to(device)#images：输入图像（批量的眼底图像，形状为[batch_size, 3, 448, 448]）；masks：真实血管掩码（1 表示血管，0 表示背景，形状为[batch_size, 448, 448]）；disc_masks：视盘掩码（1 表示非视盘区域，0 表示视盘区域，形状同上）。

        # 前向传播
        outputs = model(images)#outputs形状为[batch_size, 2, 448, 448]，（背景 = 0，血管 = 1），原始LOGITS，未经过softmax激活。

        # 应用视盘掩码，排除视盘区域的损失
        # 将视盘区域的目标和预测都设为0（背景）
        masked_masks = masks * disc_masks#数据集__getitem__当中，对disc_mask进行了处理，将视盘区域的目标和预测都设为0（背景）。重命名disc_masks是为了有 better code readability。

        # 计算损失
        loss = criterion(outputs, masked_masks)

        # 反向传播和优化
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * images.size(0)#用于监控训练过程，累加当前批次的总损失（loss.item() 是将张量转换为 Python 数值，乘以批次大小 images.size(0) 得到该批次的总损失）

    return total_loss / len(dataloader.dataset)#返回整个Epoch的总损失的平均值（除以数据集大小）

# 添加医学分割核心指标Dice系数
def compute_dice(pred, mask, disc_mask=None, smooth=1e-5):#Dice 系数的本质是计算两个集合的重叠比例，医学分割任务中，血管像素仅占 5% 左右（背景占 95%），存在严重的类别不平衡，模型即使全部预测为背景，准确率也能95%，这显然是错的。
    """计算Dice系数（血管区域重叠度）"""
    pred = pred.float()
    mask = mask.float()

    # 如果提供了视盘掩码，应用它
    if disc_mask is not None:
        pred = pred * disc_mask.float()
        mask = mask * disc_mask.float()

    intersection = (pred * mask).sum()# 先计算交集，即只有两者均为1时，乘积才为1。对所有像素求和，得到重叠区的总像素数。
    return (2. * intersection + smooth) / (pred.sum() + mask.sum() + smooth) #根据Dice的计算公式，smooth只是为了让分母不为0，范围 0~1，值越大表示分割效果越好。

#单轮评估函数，训练过程监控函数，在每个 epoch 的训练后调用 1 次（多次调用），且使用的是 val_dataloader（验证集），相当于月考。
def evaluate(model, dataloader, criterion):#model是UNet模型，dataloader是验证集数据加载器，criterion是损失函数，外部定义内部使用提高代码灵活性。
    model.eval()
    total_loss = 0.0
    total_dice = 0.0  # Dice系数
    with torch.no_grad():
        for images, masks, disc_masks in tqdm(dataloader, desc="评估中"):
            images, masks, disc_masks = images.to(device), masks.to(device), disc_masks.to(device)
            outputs = model(images)
            # 应用视盘掩码
            masked_masks = masks * disc_masks
            loss = criterion(outputs, masked_masks)
            #用于监控泛化能力，反映模型在未见过的验证集上的表现。通过对比训练损失和验证损失，可以判断模型是否过拟合（如训练损失下降但验证损失上升，说明过拟合）。
            total_loss += loss.item() * images.size(0)#累加当前批次的总损失（loss.item() 是将张量转换为 Python 数值，乘以批次大小 images.size(0) 得到该批次的总损失）。

            # 计算预测结果
            _, preds = torch.max(outputs, 1)# 第一个分数是最大值（忽略），取每个像素的预测类别索引preds，在通道维度（dim=1，对应 n_classes）上取最大值及索引。
            # 累加Dice系数（按批次平均）
            total_dice += compute_dice(preds, masks, disc_masks) * images.size(0)#批次大小 images.size(0)

    avg_loss = total_loss / len(dataloader.dataset)
    avg_dice = total_dice / len(dataloader.dataset)  # 平均Dice
    return avg_loss, avg_dice  # 用Dice替代准确率（更可靠），avg_loss 越小，说明模型越好,若avg_loss较大，说明模型过拟合，在死记硬背，泛化能力下降，则需要停止训练或增加正则化。avg_dice 越大，说明模型预测的血管区域越准确,判断是否真的学会了。

#测试函数，用于最终评估,相当于期末考试
def test(model, dataloader):#仅在所有训练epoch结束后调用1次，使用的是test_dataloader，没有criterion（损失函数）参数，也不计算损失值。
    model.eval()
    total_dice = 0.0
    with torch.no_grad():
        for images, masks, disc_masks in tqdm(dataloader, desc="测试中"):

            images, masks, disc_masks = images.to(device), masks.to(device), disc_masks.to(device)

            outputs = model(images)
            _, preds = torch.max(outputs, 1)

            # 计算Dice系数（排除视盘区域）
            total_dice += compute_dice(preds, masks, disc_masks) * images.size(0)

    avg_dice = total_dice / len(dataloader.dataset)
    return avg_dice

# #######################################################其他多分割用此方法#####################################################
# def evaluate(model, dataloader, criterion):##单轮评估函数，model是UNet模型，dataloader是验证集数据加载器，criterion是损失函数，外部定义内部使用提高代码灵活性。
#     model.eval()
#     total_loss = 0.0
#     correct = 0
#     total = 0
#     with torch.no_grad():
#         for images, masks in tqdm(dataloader, desc="评估中"):
#             images, masks = images.to(device), masks.to(device)
#             outputs = model(images)
#             loss = criterion(outputs, masks)
#             total_loss += loss.item() * images.size(0)
#
#             # 计算准确率
#             _, predicted = torch.max(outputs.data, 1)# 第一个分数是最大值（忽略），取每个像素predicted的预测类别索引，在通道维度（dim=1，对应 n_classes）上取最大值。
#             total += masks.nelement()# 返回当前批次的总像素数。
#             correct += (predicted == masks).sum().item()# 累加正确预测的像素数，“.sum()”将布尔值转换为整数（True=1，False=0）并求和，得到当前批次正确预测的像素数。
#
#     avg_loss = total_loss / len(dataloader.dataset)
#     accuracy = correct / total
#     return avg_loss, accuracy

# ----------------------------
# 4. 主函数
# ----------------------------
def main():
    # 数据集路径（请根据实际情况修改）
    train_images_dir = "dataset1/training/images"
    train_masks_dir = "dataset1/training/1st_manual"
    train_disc_masks_dir = "dataset1/training/mask"
    test_images_dir = "dataset1/test/images"
    test_masks_dir = "dataset1/test/1st_manual"
    test_disc_masks_dir = "dataset1/test/mask"

    # 医学图像增强策略（针对小样本）,import albumentations as A
    #1.训练集：包含数据增强
    train_transform = A.Compose([#用Compose组合多个增强操作
        A.HorizontalFlip(p=0.5),  # 以 50% 的概率随机水平翻转
        A.VerticalFlip(p=0.3),    # 以 30% 的概率将图像上下翻转,垂直翻转对血管分割的增益低
        A.Rotate(limit=15, p=0.5),# 以 50% 的概率随机小角度旋转（避免血管变形）
        A.Normalize(mean=[0, 0, 0], std=[1, 1, 1]),  # 归一化到0-1（不使用ImageNet参数，专注于医学图像特有特征）
        ToTensorV2()  # （(H,W,C)的 numpy 数组，BGR 通道）转换为 PyTorch 张量（(C,H,W)的 float 张量，RGB 通道）
    ])
    #2.验证集：无增强
    val_transform = A.Compose([
        A.Normalize(mean=[0, 0, 0], std=[1, 1, 1]),#与训练集保持一致的归一化。
        ToTensorV2()
    ])
    #3.测试集:无增强
    test_transform = A.Compose([
        A.Normalize(mean=[0, 0, 0], std=[1, 1, 1]),#与训练集保持一致的归一化。
        ToTensorV2()
    ])
    # 创建数据集和数据加载器
    #1.完整训练集，用于划分训练集和验证集
    full_train_dataset = SegmentationDataset(train_images_dir, train_masks_dir, train_disc_masks_dir, train_transform)
    #2.独立测试集，仅用做最后评估
    test_dataset = SegmentationDataset(test_images_dir, test_masks_dir, test_disc_masks_dir, test_transform)
    #3.从训练集中划分验证集（75%训练，25%验证）
    train_indices, val_indices = train_test_split(
        range(len(full_train_dataset)),
        test_size=0.25,#此时 test_size 实际控制的是「验证集占比」
        random_state=42  # 固定随机种子，确保划分结果可复现
    )
    # 创建训练集和验证集子集
    train_dataset = Subset(full_train_dataset, train_indices)
    val_dataset = Subset(full_train_dataset, val_indices)#val_dataset继承了full_train_dataset的转换逻辑，导致验集也增强，因此必须手动覆盖
    # 为验证集重新设置转换（不增强）
    val_dataset.dataset.transform = val_transform #因为原始数据集（full_train_dataset）中保存的是未处理的原始图像路径，而不是增强后的图像。每次读取时都是 “从原始图像出发，应用当前的 transform”，避免使用训练集增强后的图像，所以需要手动覆盖。

# 创建数据加载器
    train_loader = DataLoader(train_dataset, batch_size=4, shuffle=True, num_workers=0)#数据加载在CPU上进行，num_workers并行读取数据,通常设为 CPU 核心数的 1-2 倍个子进程，但我们为了避免多进程错误，设为0。
    val_loader = DataLoader(val_dataset, batch_size=4, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=4, shuffle=False, num_workers=0)
    # 模型参数
    n_channels = 3  # RGB图像
    n_classes = 2  # 数据集有2个类别包括血管和背景
    model = UNet(n_channels, n_classes).to(device)

    # 优化：添加类别权重（DRIVE血管像素占比低，平衡损失）
    # 统计训练集掩码中血管像素占比（约5%），权重=1/占比
    class_weights = torch.tensor([1.0, 20.0], device=device)  # [1.0, 20.0] 表示：背景类（索引 0）的权重为 1.0，血管类（索引 1）的权重为 20.0。意味着模型更关注血管区域。
    criterion = nn.CrossEntropyLoss(weight=class_weights)#此处为定义阶段，计算阶段传入outputs和mask，如line206
    optimizer = optim.Adam(model.parameters(), lr=1e-4)
    # 优化：添加学习率调度器（自动调整学习率）
    # optimizer：需要调整学习率的优化器（与前面的 Adam 绑定）
    # mode='min'：我们希望指标min，当监控指标（如验证损失）减小时，认为模型在进步；若损失增大，则进入平台期
    # 当进入平台期时，学习率乘以 0.5（如从 1e-4 变为 5e-5）
    # 允许指标连续 3 个 epoch 不改善（或变差），超过后才调整学习率（避免频繁调整）
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(#Reduce LearnRate On Plateau 调度器自动调整学习率，适合小样本任务
        optimizer, mode='min', factor=0.5, patience=3)

    # 训练参数
    num_epochs = 30
    best_val_dice = -1.0  # 用Dice作为最佳模型指标（越大越好）

    # 开始训练
    for epoch in range(num_epochs):
        print(f"\nEpoch {epoch + 1}/{num_epochs}")
        train_loss = train_epoch(model, train_loader, criterion, optimizer)
        val_loss, val_dice = evaluate(model, val_loader, criterion)  # 评估Dice，内部会关闭梯度计算（torch.no_grad()），仅进行前向传播，不更新模型参数。

        print(f"训练损失: {train_loss:.4f}")
        print(f"验证损失: {val_loss:.4f} | 验证Dice系数: {val_dice:.4f}")  # 显示Dice，验证损失若先降后升，可能提示过拟合（需调整模型或增加正则化）

        # 打印当前学习率
        current_lr = optimizer.param_groups[0]['lr']
        print(f"当前学习率: {current_lr:.6f}")

        # 根据验证Dice保存最佳模型
        if val_dice > best_val_dice:
            best_val_dice = val_dice
            torch.save(model.state_dict(), "best_unet_model.pth")#只有当前epoch的验证Dice大于之前最佳模型的Dice，才更新保存当前模型参数，避免后期过拟合导致性能下降的模型被保存。
            print(f"保存最佳模型（Dice: {best_val_dice:.4f}）")

        scheduler.step(val_loss)# 学习率调度器更新，根据验证损失调整学习率

    # 加载最佳模型并在测试集上评估
    model.load_state_dict(torch.load("best_unet_model.pth"))#加载最佳模型参数
    test_dice = test(model, test_loader)
    print(f"\n测试集Dice系数: {test_dice:.4f}")
    # 提前设置字体,解决中文显示问题
    plt.rcParams["font.family"] = ["SimHei", "WenQuanYi Micro Hei", "Heiti TC"]
    plt.rcParams["axes.unicode_minus"] = False  # 解决负号显示问题
    model.eval()
    with torch.no_grad():
        # 取一个batch的验证集数据
        images, masks, disc_masks = next(iter(val_loader))#迭代器每次调用时才加载一个批次，这里从验证集加载器中获取一个批次的数据（包含图像和对应的真实掩码）.iter()函数返回一个迭代器，next()函数返回迭代器的下一个元素（第一个批次的 (images, masks)）。
        images = images.to(device)
        outputs = model(images)
        _, preds = torch.max(outputs, 1)#获取每个像素的预测类别索引，在通道维度（dim=1，对应 n_classes）上取最大值。

        # 绘制结果
        plt.figure(figsize=(16, 16))# 创建一个宽15英寸、高5英寸的画布
        for i in range(min(4, len(images))):  # 避免批次不足4张。
            # 输入图像
            plt.subplot(4, 4, i * 4 + 1)# 图为4行3列，i=0，为1，第1个子图；i=1，为4，第4个子图；i=2，为3，第7个子图。
            # 转换为CPU上的张量，并转换为numpy数组，再转为RGB图像。
            plt.imshow(images[i].cpu().permute(1, 2, 0).numpy())#permute将tensor的 (C, H, W) 转为 (H, W, C)，imshow函数要求图像是 “通道最后”（H, W, C）。
            plt.title("输入图像")
            plt.axis("off")#关闭坐标轴，让图像更清晰。
            # 视盘掩码
            plt.subplot(4, 4, i * 4 + 2)
            plt.imshow(disc_masks[i].cpu().numpy(), cmap="gray")
            plt.title("视盘掩码（黑色为视盘）")
            plt.axis("off")
            # 真实掩码
            plt.subplot(4, 4, i * 4 + 3)
            plt.imshow(masks[i].cpu().numpy(), cmap="gray")
            plt.title("真实掩码")
            plt.axis("off")
            # 预测掩码
            plt.subplot(4, 4, i * 4 + 4)
            plt.imshow(preds[i].cpu().numpy(), cmap="gray")
            plt.title("预测掩码")
            plt.axis("off")
        plt.tight_layout()# 自动调整子图间距，避免标题/边缘重叠
        plt.show()


if __name__ == "__main__":# 确保 main() 函数只在当前脚本被直接运行时执行，而在被其他脚本导入时不执行。
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"使用设备: {device}")  # 显示训练设备
    main()