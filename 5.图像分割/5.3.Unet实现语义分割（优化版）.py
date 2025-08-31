# ==============================================
# 1. 导入依赖库（按“系统库→第三方库→自定义逻辑”排序）
# ==============================================
import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
from sklearn.model_selection import train_test_split

# PyTorch及相关库
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, Subset

# 医学图像增强库
import albumentations as A
from albumentations.pytorch import ToTensorV2

# 🔧 调整说明：1. 库导入按“系统基础库→第三方通用库→PyTorch专用库→医学图像库”分类排序，避免杂乱；


# ==============================================
# 2. 全局配置与数据集说明（集中管理常量和说明，方便修改）
# ==============================================
# 数据集基础信息（DRIVE数据集：眼底血管分割，原始尺寸584×565，目标：排除视盘区域分割血管）
# - 1st_manual：常规评估真实标签；2nd_manual：标注者差异分析；mask：视盘掩码（用于过滤视盘区域）
# - 数据集下载：https://pan.baidu.com/s/1Tjkrx2B9FgoJk0KviA-rDw  密码：8no8
DATASET_CONFIG = {
    "image_size": (448, 448),  # 统一图像Resize尺寸
    "n_channels": 3,  # 输入图像通道数（RGB）
    "n_classes": 2,  # 分割类别（0=背景，1=血管）
    "class_weights": [1.0, 25.0],  # 类别权重（血管占比~5%，平衡损失）
    "batch_size": 4,  # 批量大小
    "num_epochs": 40,  # 训练轮次
    "lr": 8e-5,  # 初始学习率
    "random_state": 42  # 随机种子（确保结果可复现）
}

# 🔧 调整说明：1. 将数据集参数、训练超参集中到`DATASET_CONFIG`字典，后续修改无需遍历代码；2. 补充数据集关键说明，新人阅读时无需翻找注释


# ==============================================
# 3. 数据集类定义（负责数据读取、预处理、格式转换）
# ==============================================
class SegmentationDataset(Dataset):
    """
    眼底血管分割数据集类（适配DRIVE数据集）
    功能：1. 读取图像、血管掩码、视盘掩码；2. 同步预处理/增强；3. 验证文件完整性
    """

    def __init__(self, images_dir, masks_dir, disc_masks_dir=None, transform=None):
        # 初始化路径与参数
        self.images_dir = images_dir  # 图像目录
        self.masks_dir = masks_dir  # 血管掩码目录
        self.disc_masks_dir = disc_masks_dir  # 视盘掩码目录（可选）
        self.image_size = DATASET_CONFIG["image_size"]  # 从全局配置读取尺寸
        self.transform = transform  # 数据转换/增强逻辑

        # 获取图像文件名列表（过滤支持的格式）
        self.images = [#在images_dir筛选出来的图像文件名列表
            f for f in os.listdir(images_dir)
            if f.endswith(('png', 'jpg', 'jpeg', 'tif', 'tiff'))
        ]

        # 验证图像与掩码文件匹配性（避免运行时错误）
        self._check_files()

    def __len__(self):
        """返回数据集总样本数（Dataset类必须实现）"""
        return len(self.images)

    def __getitem__(self, idx):
        """
        按索引读取单个样本（Dataset类必须实现）
        返回：image(tensor)、mask(tensor)、disc_mask(tensor, 可选)
        """
        # 1. 读取图像与血管掩码
        img_name = self.images[idx]
        prefix = img_name.split("_")[0]  # 提取文件名前缀（如"01_training.tif"→"01"）

        # 构建文件路径
        img_path = os.path.join(self.images_dir, img_name)
        mask_name = f"{prefix}_manual1.gif"  # DRIVE血管掩码命名规则
        mask_path = os.path.join(self.masks_dir, mask_name)

        # 读取并预处理图像（BGR→RGB，Resize）
        image = cv2.imread(img_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)  # OpenCV默认BGR，转为RGB
        image = cv2.resize(image, self.image_size)

        # 读取并预处理血管掩码（灰度图→二值化，Resize）
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise ValueError(f"无法读取血管掩码文件：{mask_path}")#确定能正常读取
        # 掩码Resize用最近邻插值（避免非整数类别），二值化到0-1
        mask = cv2.resize(mask, self.image_size, interpolation=cv2.INTER_NEAREST)
        mask = (mask > 0).astype(np.uint8)  # 血管为白色255，背景为黑色0。布尔型非0像素设为1（血管），0为背景,Unsigned 8-bit Integer
        if mask.sum() == 0:# 验证是否有血管像素
            raise ValueError(
                f"致命错误：掩码 {mask_path} 中无血管像素！\n"
                f"原因可能：1. 掩码文件损坏 2. 路径错误 3. 二值化逻辑错误"
            )
        # 2. 读取并预处理视盘掩码（可选）
        disc_mask = None  # 初始化空值，避免变量未定义
        if self.disc_masks_dir is not None:
            # 视盘掩码命名规则（训练集/测试集区分）
            if 'training' in self.images_dir:
                disc_mask_name = f"{prefix}_training_mask.gif"
            else:
                disc_mask_name = f"{prefix}_test_mask.gif"

            disc_mask_path = os.path.join(self.disc_masks_dir, disc_mask_name)
            disc_mask = cv2.imread(disc_mask_path, cv2.IMREAD_GRAYSCALE)

            if disc_mask is not None:
                # 预处理：Resize→二值化（视盘区域=0，非视盘区域=1，用于后续过滤）
                disc_mask = cv2.resize(disc_mask, self.image_size, interpolation=cv2.INTER_NEAREST)
                disc_mask = (disc_mask > 0).astype(np.uint8)# 视盘区域（原白色 255）→1，非视盘（原黑色 0）→0,Unsigned 8-bit Integer


        # 3. 应用数据转换/增强（同步处理图像、掩码）
        if self.transform:
            augmented = self.transform(image=image, mask=mask)
            image = augmented['image']  # ToTensorV2已转为(C,H,W)格式tensor
            mask = augmented['mask'].long()  # 标签需为long型（适配交叉熵损失）

            # 视盘掩码同步转为tensor（保持类型一致）
            if disc_mask is not None:
                disc_mask = torch.from_numpy(disc_mask).long()

        # 4. 根据是否有视盘掩码返回不同结果
        if disc_mask is not None:
            return image, mask, disc_mask
        else:
            return image, mask

    def _check_files(self):#验证目录下是否有相应文件
        """私有方法：验证图像与掩码文件是否匹配（提前报错，避免训练中断）"""
        for img_name in self.images:
            prefix = img_name.split("_")[0]

            # 验证血管掩码
            mask_name = f"{prefix}_manual1.gif"
            mask_path = os.path.join(self.masks_dir, mask_name)
            if not os.path.exists(mask_path):
                raise FileNotFoundError(f"血管掩码文件不存在：{mask_path}")

            # 验证视盘掩码（若需要）
            if self.disc_masks_dir is not None:
                disc_mask_name = f"{prefix}_training_mask.gif" if 'training' in self.images_dir else f"{prefix}_test_mask.gif"
                disc_mask_path = os.path.join(self.disc_masks_dir, disc_mask_name)
                if not os.path.exists(disc_mask_path):
                    raise FileNotFoundError(f"视盘掩码文件不存在：{disc_mask_path}")


# 🔧 调整说明：1. 为数据集类添加类级文档字符串，说明核心功能；2. 将重复使用的`(448,448)`尺寸改为读取全局配置，避免硬编码；3. 拆分`__getitem__`为“读取图像→读取视盘掩码→应用转换→返回结果”4个逻辑块，每个块加注释；4. 简化`_check_files`中视盘掩码命名逻辑，减少重复代码


# ==============================================
# 4. U-Net模型定义（按“子模块→完整模型”拆分，逻辑清晰）
# ==============================================
class DoubleConv(nn.Module):# “自定义 nn.Module 子类”
    """双层卷积模块：(Conv2d → BatchNorm2d → ReLU) × 2"""

    def __init__(self, in_channels, out_channels):
        super().__init__()#Conv2d → BatchNorm2d → ReLU → Dropout
        self.double_conv = nn.Sequential(# “自定义 nn.Module 子类”,必须显示forward()方法
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),#默认步长=1
            nn.BatchNorm2d(out_channels),  # 批量归一化：加速收敛，缓解梯度消失
            nn.ReLU(inplace=True),  # 原地激活：节省内存
            nn.Dropout2d(p=0.2),  # Dropout：失活概率0.2（避免过多丢失特征）
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Dropout2d(p=0.2),  # Dropout：失活概率0.2（避免过多丢失特征）
        )

    def forward(self, x):
        return self.double_conv(x)


class Down(nn.Module):
    """下采样模块：MaxPool2d → DoubleConv（尺寸减半，通道数翻倍）"""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.maxpool_conv = nn.Sequential(
            nn.MaxPool2d(2),  # 第一步：尺寸减半（步长2）
            DoubleConv(in_channels, out_channels)  # 第二步：使用DoubleConv将通道数翻倍，提取深层特征
        )

    def forward(self, x):
        return self.maxpool_conv(x)


class Up(nn.Module):#此处转置卷积逻辑较为复杂，看forward部分三个步骤******
    """上采样模块：Upsample → 拼接 → DoubleConv（尺寸翻倍，通道数减半）"""

    def __init__(self, in_channels, out_channels, bilinear=True):
        super().__init__()
        # 上采样方式：双线性插值（无参数，速度快）或转置卷积（有参数，精度高）
        if bilinear:#当bilinear=True时，使用双线性插值，精度高但计算量低
            self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
            self.conv = DoubleConv(in_channels, out_channels)  # 拼接后通道数=in_channels，压缩到out_channels
        else:#当bilinear=False时，使用转置卷积，使用卷积核反向扫描小图片->大图片，精度更高但计算量大
            self.up = nn.ConvTranspose2d(in_channels, in_channels // 2, kernel_size=2, stride=2)
            self.conv = DoubleConv(in_channels, out_channels)

    def forward(self, x5, x4):#特意对照Unet的forward
        """
        x5: 解码器深层特征（需上采样）
        x4: 编码器对应层浅层特征（需拼接，补充细节）
        """
        # 1. 上采样x5到与x4同尺寸
        x5 = self.up(x5)#************************************第一步：转置卷积上采样x5（解码器深层特征）******瓶颈层时，x5的通道数=down4输出的通道数1024,经过up操作1024/2=512，即x5的通道数=512

        # 2. 计算尺寸差异，填充x1（避免拼接时尺寸不匹配）
        diffY = x4.size()[2] - x5.size()[2]  # 高度差异（PyTorch维度：[B,C,H,W]）
        diffX = x4.size()[3] - x5.size()[3]  # 宽度差异
        x5 = nn.functional.pad(
            x5, [diffX // 2, diffX - diffX // 2, diffY // 2, diffY - diffY // 2]  # 填充顺序：左→右→上→下
        )

        # 3. 按通道拼接x4（浅层）和x5（上采样后深层），再通过双层卷积融合
        x = torch.cat([x4, x5], dim=1)  # ********************第二步：通道维度拼接（dim=1）******x4的通道数=down3输出的通道数512，x5的通道数=512，经过cat后x的通道数=1024
        return self.conv(x)# *****************第三步：使用DoubleConv融合特征，将其压缩到out_channels******再将1024→512，即x的通道数=512


class OutConv(nn.Module):
    """输出卷积模块：1×1 Conv2d（将特征映射到类别数，无激活）"""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)  # 1×1卷积：不改变尺寸，仅调整通道数

    def forward(self, x):
        return self.conv(x)  # 输出logits（未经过softmax）


class UNet(nn.Module):
    """完整U-Net模型：编码器（下采样）→ 解码器（上采样+跳跃连接）→ 输出层"""

    def __init__(self, n_channels, n_classes, bilinear=True):#虽然这个地方的bilinear参数为True，但对model = UNet调用时，bilinear参数覆盖为False
        super().__init__()
        self.n_channels = n_channels  # 输入通道数（如RGB=3）
        self.n_classes = n_classes  # 输出类别数（如二分类=2）
        self.bilinear = bilinear  # 上采样方式

        # 编码器（下采样）
        self.inc = DoubleConv(n_channels, 64)
        self.down1 = Down(64, 128)
        self.down2 = Down(128, 256)
        self.down3 = Down(256, 512)
        factor = 2 if bilinear else 1  # 双线性插值时通道数减半（避免解码器通道过多）
        self.down4 = Down(512, 1024 // factor)

        # 解码器（上采样）
        self.up1 = Up(1024, 512 // factor, bilinear)#bilinear=True时，此处的1024是down4输出的通道数+skip连接的通道数即down3输出的通道数
        self.up2 = Up(512, 256 // factor, bilinear)
        self.up3 = Up(256, 128 // factor, bilinear)
        self.up4 = Up(128, 64, bilinear)

        # 输出层：64→2（二分类）
        self.outc = OutConv(64, n_classes)

    def forward(self, x):
        """前向传播：编码器→解码器→输出logits"""
        # 编码器：提取深层语义特征
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)

        # 解码器：上采样+跳跃连接（补充浅层细节）
        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)

        # 输出logits（每个像素的类别分数）
        logits = self.outc(x)#输出层：64→2（logits）
        return logits


# 🔧 调整说明：1. 为每个子模块（DoubleConv/Down/Up/OutConv）添加文档字符串，说明功能和输入输出逻辑；2. 在UNet的forward方法中拆分“编码器→解码器→输出层”，用注释区分；3. 补充PyTorch维度顺序（[B,C,H,W]）的说明，避免新人混淆；4. 简化`factor`变量的注释，明确其作用是“平衡双线性插值的通道数”


# ==============================================
# 5. 核心工具（Dice系数/损失计算：医学分割关键指标）
# ==============================================
def compute_dice(preds, masks, disc_masks=None, smooth=1e-5):#此处输入预测为preds，定义class DiceLoss时，输入为Logits
    """
    计算Dice相似系数（评估分割重叠度，范围0~1，值越大越好）
    参数：
        preds: 经过max处理的模型最终的预测掩码（tensor，shape=[B,H,W]，0=背景，1=血管）
        masks: 真实掩码（tensor，shape=[B,H,W]，0=背景，1=血管）
        disc_masks: 视盘掩码（tensor，shape=[B,H,W]，0=视盘，1=非视盘，用于排除视盘区域）
        smooth: 平滑项（避免分母为0）
    返回：
        dice: 批量平均Dice系数（tensor）
    """
    # 转为float类型，避免整数运算溢出
    preds = preds.float()
    masks = masks.float()

    # 应用视盘掩码：仅保留非视盘区域的计算（排除视盘干扰）
    if disc_masks is not None:
        preds = preds * disc_masks.float()  # 视盘区域设为0（不参与计算）
        masks = masks * disc_masks.float()

    # Dice公式：2*|A∩B| / (|A| + |B|)
    intersection = (preds * masks).sum()  # 预测与真实血管的交集（批量总和）
    union = preds.sum() + masks.sum()     # 预测或真实血管的并集（批量总和）
    dice = (2. * intersection + smooth) / (union + smooth)  # 批量平均Dice
    return dice

class DiceLoss(nn.Module):
    """
    logits的形状为[B, C, H, W]（C 为类别数），则 pred 形状也为 [B, C, H, W]
    """
    def __init__(self, smooth=1e-5, class_weights=None):
        super().__init__()
        self.smooth = smooth  # 避免分母为0
        self.class_weights = class_weights if class_weights is not None else torch.tensor(
            DATASET_CONFIG["class_weights"])

    def forward(self, logits, mask, disc_mask=None):#logits:模型输出，mask:真实标签，disc_mask:视盘掩码（可选）
        # 1. 转移权重到计算设备（与模型输出一致，如GPU）
        device = logits.device#将logits转移到计算设备，logits的形状为[B, C, H, W]
        self.class_weights = self.class_weights.to(device)#将类别权重转移到和logits相同的设备

        # 2. 计算所有类别的概率（softmax）
        pred = torch.softmax(logits, dim=1)  #将 logits 转换为每个类别的“概率分布”（沿类别维度dim=1计算），输出pred形状为[B, 2, H, W]（每个像素在 C 个类别上的概率和为 1）。
        mask = mask.float()#mask的形状为[B,H,W]，转为float类型，避免整数运算溢出

        # 3. 应用视盘掩码：（扩展维度匹配pred）
        if disc_mask is not None:#预测结果（pred）和真实标签（mask）区域对齐，仅保留非视盘区域的计算（排除视盘干扰）
            pred = pred * disc_mask.float().unsqueeze(1)  # disc_mask的形状为[B,H,W]→[B,1,H,W],在 C 维度上扩充一个维度，使得 pred 与 disc_mask 形状相同，便于计算
            mask = mask * disc_mask.float() #mask 与 disc_mask 形状相同，便于计算

        # 3. 计算Dice损失：对每个类别单独计算（1 - Dice系数，损失越小分割越好）,Dice公式：2*|A∩B| / (|A| + |B|)
        total_loss = 0.0
        for cls in range(DATASET_CONFIG["n_classes"]):#对背景、血管分别计算Dice损失（0,1）
            pred_cls = pred[:, cls, :, :]  #pred为[B, 2, H, W] ,将cls维度的概率分布图取出，pred_cls形状为[B,H,W]
            mask_cls = (mask == cls).float()  # 第cls类的真实掩码
            intersection = (pred_cls * mask_cls).sum()
            union = pred_cls.sum() + mask_cls.sum()
            dice_cls = (2 * intersection + self.smooth) / (union + self.smooth)
            # 按类别权重加权:权重 * (1 - Dice)（损失越小越好）
            total_loss += self.class_weights[cls] * (1 - dice_cls)
            #
        total_loss = total_loss / self.class_weights.sum()  # 消除类别权重综合对损失值绝对大小的影响，让损失范围更稳定（0~1）
        return total_loss

# ==============================================
# 6. 训练与评估函数（按“训练→评估→测试”拆分，职责单一）
# ==============================================
#指导参数优化
def train_epoch(model, dataloader, criterion, optimizer, device):#model初始化在main函数中
    """
    单轮训练函数：遍历训练集，更新模型参数
    返回：当前epoch的平均训练损失
    """
    model.train()  # 切换训练模式（启用Dropout/BatchNorm训练行为）
    total_loss = 0.0#局部变量的初始化

    # 遍历训练集（tqdm显示进度条）
    for images, masks, disc_masks in tqdm(dataloader, desc="📌 训练中"):

        # 数据转移到计算设备（CPU/GPU）
        images = images.to(device)
        masks = masks.to(device)
        disc_masks = disc_masks.to(device)

        # 1. 前向传播：模型预测
        outputs = model(images)  # outputs shape: [B, 2, H, W]（logits）

        # 2. 计算损失（Dice loss）
        loss = criterion(outputs, masks, disc_masks)#criterion = DiceLoss()隐式调用DiceLoss()函数，返回DiceLoss()的forward()函数值

        # 3. 反向传播与参数更新
        optimizer.zero_grad()  # 清零梯度（避免累积）
        loss.backward()  # 反向传播计算梯度
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)  # 梯度裁剪（防止梯度爆炸）Maximum Norm为1，当梯度超过1时，缩放到1
        optimizer.step()  # 优化器更新模型参数

        # 累加当前批次总损失（loss.item()：tensor→Python数值）
        total_loss += loss.item() * images.size(0)  # total_loss 需要累加整个数据集的总损失，因此需要用单批次平均损失乘以当前批次大小[B,C,H,W]，即平均损失*批次大小，然后累加

    # 计算当前epoch的平均每个样本的损失（总损失/训练集总样本数），便于监控训练过程
    avg_train_loss = total_loss / len(dataloader.dataset)
    return avg_train_loss

#监控过拟合 + 评估中间性能
def evaluate(model, dataloader, criterion, device):
    """
    单轮评估函数（用于验证集）：不更新参数，评估泛化能力
    返回：平均验证损失、平均验证Dice系数
    """
    model.eval()  # 切换评估模式（禁用Dropout，固定BatchNorm统计量）
    total_loss = 0.0
    total_dice = 0.0

    # 禁用梯度计算（节省内存，加速评估）
    with torch.no_grad():
        for images, masks, disc_masks in tqdm(dataloader, desc="📌 评估中"):
            # 数据转移到计算设备
            images = images.to(device)
            masks = masks.to(device)
            disc_masks = disc_masks.to(device)

            # 1. 前向传播
            outputs = model(images)

            # 2. 应用视盘掩码，计算损失
            loss = criterion(outputs, masks, disc_masks)
            total_loss += loss.item() * images.size(0)

            # 3. 计算Dice系数（取通道维度最大值作为预测类别）
            _, preds = torch.max(outputs, dim=1)  # preds shape: [B,H,W]
            batch_dice = compute_dice(preds, masks, disc_masks)
            total_dice += batch_dice * images.size(0)#批次大小

    # 计算平均指标
    avg_val_loss = total_loss / len(dataloader.dataset)
    avg_val_dice = total_dice / len(dataloader.dataset)
    return avg_val_loss, avg_val_dice

#输出最终效果
def test(model, dataloader, device):
    """
    最终测试函数（用于测试集）：仅评估Dice系数，不计算损失
    返回：平均测试Dice系数
    """
    model.eval()
    total_dice = 0.0

    with torch.no_grad():
        for images, masks, disc_masks in tqdm(dataloader, desc="📌 测试中"):
            # 数据转移与前向传播
            images = images.to(device)#主函数中设置device
            masks = masks.to(device)
            disc_masks = disc_masks.to(device)
            outputs = model(images)

            # 计算预测掩码与Dice系数
            _, preds = torch.max(outputs, dim=1)
            batch_dice = compute_dice(preds, masks, disc_masks)
            total_dice += batch_dice * images.size(0)

    # 平均测试Dice
    avg_test_dice = total_dice / len(dataloader.dataset)
    return avg_test_dice


# ==============================================
# 7. 数据转换逻辑（按“训练→验证→测试”拆分，避免混淆）
# ==============================================
def get_transforms():
    """
    获取数据转换逻辑：
    - 训练集：含随机增强（提升泛化）
    - 验证/测试集：仅归一化+转Tensor（保持数据真实性）
    """
    # 训练集增强：水平翻转+小角度旋转（避免血管变形）
    train_transform = A.Compose([
        A.HorizontalFlip(p=0.5),  # 50%概率水平翻转
        A.Rotate(limit=10, p=0.5),  # 50%概率±10°旋转（避免血管变形）
        A.ElasticTransform(alpha=100, sigma=10, p=0.2),  # 新增弹性形变（保留血管连续性）
        A.GaussianBlur(blur_limit=(3, 5), p=0.1),  # 降低模糊概率，减轻特征模糊
        A.Normalize(mean=[0.283, 0.283, 0.283], std=[0.162, 0.162, 0.162]),  # 让不同图像的像素值处于同一尺度，归一化到0-1，降低亮度对比度影响。感兴趣自己搜一下如何算出本数据集的mean和std
        ToTensorV2()  # numpy(H,W,C)→tensor(C,H,W)
    ])

    # 验证集：无增强，仅基础预处理
    val_transform = A.Compose([
        A.Normalize(mean=[0.283, 0.283, 0.283], std=[0.162, 0.162, 0.162]),
        ToTensorV2()
    ])

    # 测试集：与验证集一致（确保评估逻辑统一）
    test_transform = A.Compose([
        A.Normalize(mean=[0.283, 0.283, 0.283], std=[0.162, 0.162, 0.162]),
        ToTensorV2()
    ])

    return train_transform, val_transform, test_transform


# 🔧 调整说明：1. 将转换逻辑封装为`get_transforms`函数，避免主函数代码过长；2. 为每个转换添加注释，说明“为什么用该增强”（如旋转limit=15°是为了避免血管变形）；3. 明确“验证集与测试集转换一致”的原因（保证评估公平）


# ==============================================
# 8. 主函数（整合所有模块：数据加载→模型初始化→训练→测试→可视化）
# ==============================================
def main():
    # --------------------------
    # 8.1 初始化基础配置
    # --------------------------
    # 1. 设置计算设备（CPU/GPU）
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"✅ 使用计算设备：{device}")

    # 2. 数据集路径（请根据实际路径修改！）
    data_paths = {
        "train_images": "dataset1/training/images/",
        "train_masks": "dataset1/training/1st_manual/",
        "train_disc_masks": "dataset1/training/mask/",
        "test_images": "dataset1/test/images/",
        "test_masks": "dataset1/test/1st_manual/",
        "test_disc_masks": "dataset1/test/mask/"
    }

    # 3. 获取数据转换逻辑
    train_transform, val_transform, test_transform = get_transforms()

    # --------------------------
    # 8.2 加载数据集与数据加载器
    # --------------------------
    # 1. 完整训练集（用于划分训练/验证集）
    full_train_dataset = SegmentationDataset(
        images_dir=data_paths["train_images"],
        masks_dir=data_paths["train_masks"],
        disc_masks_dir=data_paths["train_disc_masks"],
        transform=train_transform
    )

    # 2. 独立测试集（仅用于最终评估，不参与训练）
    test_dataset = SegmentationDataset(
        images_dir=data_paths["test_images"],
        masks_dir=data_paths["test_masks"],
        disc_masks_dir=data_paths["test_disc_masks"],
        transform=test_transform
    )

    # 3. 划分训练集与验证集（75%训练，25%验证）
    train_indices, val_indices = train_test_split(
        range(len(full_train_dataset)),
        test_size=0.25,  # 验证集占比25%
        random_state=DATASET_CONFIG["random_state"]  # 固定种子，可复现
    )

    # 4. 创建训练/验证子集（基于索引拆分）
    train_dataset = Subset(full_train_dataset, train_indices)
    val_dataset = Subset(full_train_dataset, val_indices)

    # 5. 修正验证集转换逻辑（禁用增强，避免污染评估）
    # 原因：Subset依赖原始数据集的transform，需手动覆盖为val_transform
    val_dataset.dataset.transform = val_transform

    # 6. 创建数据加载器（批量加载+并行读取）
    train_loader = DataLoader(
        train_dataset,
        batch_size=DATASET_CONFIG["batch_size"],
        shuffle=True,  # 训练集打乱，提升泛化
        num_workers=0  # 禁用多进程（避免Windows系统报错，Linux可设为CPU核心数）
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=DATASET_CONFIG["batch_size"],
        shuffle=False,  # 验证集不打乱，便于定位问题
        num_workers=0
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=DATASET_CONFIG["batch_size"],
        shuffle=False,
        num_workers=0
    )

    print(
        f"✅ 数据集加载完成：训练集{len(train_dataset)}样本 | 验证集{len(val_dataset)}样本 | 测试集{len(test_dataset)}样本")

    # --------------------------
    # 8.3 初始化模型、损失函数、优化器
    # --------------------------
    # 1. 实例化U-Net模型
    model = UNet(
        n_channels=DATASET_CONFIG["n_channels"],
        n_classes=DATASET_CONFIG["n_classes"],
        bilinear=False  # 取消双线性插值（保持分辨率），当bilinear=True时，纯数学计算，没有可学习的权重参数，仅根据周围像素值计算放大后的像素值，无法学习到细微结构信息
    ).to(device)

    # 2. 损失函数：DiceLoss()（解决血管占比不均衡问题）
    criterion = DiceLoss(#类的实例化
        class_weights=torch.tensor(DATASET_CONFIG["class_weights"], dtype=torch.float32)
    )

    # 3. 优化器：Adam（常用且稳定）
    optimizer = optim.Adam(
        model.parameters(),
        lr=DATASET_CONFIG["lr"]
    )

    # 4. 学习率调度器：验证损失停滞时降低学习率（避免局部最优）
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode='min',  # 监控 validation loss达到最小值时，才认为模型优化效果提升
        factor=0.6,  # 学习率 *= 0.6
        patience=3,  # 3个epoch损失无改善则调整
        min_lr=5e-7  # 最小学习率（避免过低导致不收敛）
    )

    print("✅ 模型与优化器初始化完成")

    # --------------------------
    # 8.4 开始训练（多epoch循环）
    # --------------------------
    best_val_dice = -1.0  # 记录最佳验证Dice（初始值设为极小，在正常值[0-1]之外）
    num_epochs = DATASET_CONFIG["num_epochs"]

    print(f"\n🚀 开始训练（共{num_epochs}个epoch）")
    for epoch in range(num_epochs):
        epoch_num = epoch + 1  # epoch从1开始计数，更直观

        # 1. 单轮训练
        train_loss = train_epoch(model, train_loader, criterion, optimizer, device)

        # 2. 单轮验证
        val_loss, val_dice = evaluate(model, val_loader, criterion, device)

        # 3. 打印当前epoch结果
        print(f"\n📊 Epoch {epoch_num:02d}/{num_epochs:02d}")
        print(f"   训练损失：{train_loss:.4f}")
        print(f"   验证损失：{val_loss:.4f} | 验证Dice：{val_dice:.4f}")
        print(f"   当前学习率：{optimizer.param_groups[0]['lr']:.6f}")#获取第一个参数组的学习率lr

        # 4. 保存最佳模型（基于验证Dice，越大越好）
        if val_dice > best_val_dice:
            best_val_dice = val_dice
            torch.save(model.state_dict(), "best_unet_model.pth")
            print(f"   🎉 保存最佳模型（验证Dice：{best_val_dice:.4f}）")

        # 5. 调整学习率（基于验证损失）
        scheduler.step(val_loss)

    # --------------------------
    # 8.5 加载最佳模型，测试集评估
    # --------------------------
    print(f"\n📝 训练结束，加载最佳模型评估测试集")
    # 加载最佳模型参数
    model.load_state_dict(torch.load("best_unet_model.pth"))
    # 测试集评估
    test_dice = test(model, test_loader, device)
    print(f"✅ 测试集最终Dice系数：{test_dice:.4f}")

    # --------------------------
    # 8.6 可视化：展示部分验证集预测结果，“过程监控与细节分析”
    # --------------------------
    # 提前设置字体,解决中文显示问题
    plt.rcParams["font.family"] = ["SimHei", "sans-serif"]
    plt.rcParams["axes.unicode_minus"] = False  # 解决负号显示问题
    model.eval()
    with torch.no_grad():
        # 取验证集第一个批次的数据
        batch_data = next(iter(val_loader))
        images, masks, disc_masks = batch_data
        images = images.to(device)

        # 模型预测
        outputs = model(images)#Unet中定义的forward函数
        _, preds = torch.max(outputs, dim=1)

        # 创建可视化图（4行4列：输入图像→视盘掩码→真实掩码→预测掩码）
        plt.figure(figsize=(16, 16))
        num_samples = min(4, len(images))  # 最多展示4个样本

        for i in range(num_samples):
            # 1. 输入图像（tensor→numpy：C,H,W→H,W,C）
            ax1 = plt.subplot(4, 4, i * 4 + 1)# 4行4列，第i个子图的第1个子图
            img_np = images[i].cpu().permute(1, 2, 0).numpy()##permute将tensor的 (C, H, W) 转为 (H, W, C)，imshow函数要求图像是 “通道最后”（H, W, C）
            #反归一化（恢复到0-1范围，确保显示正常）
            mean = np.array([0.283, 0.283, 0.283])
            std = np.array([0.162, 0.162, 0.162])
            img_np = img_np * std + mean  # 反标准化
            img_np = np.clip(img_np, 0, 1)  # 裁剪到0-1（避免数值超出范围导致显示异常）

            ax1.imshow(img_np)
            ax1.set_title("输入图像")
            ax1.axis("off")

            # 2. 视盘掩码（黑色=视盘区域）
            ax2 = plt.subplot(4, 4, i * 4 + 2)
            disc_mask_np = disc_masks[i].cpu().numpy()
            ax2.imshow(disc_mask_np, cmap="gray")
            ax2.set_title("视盘掩码（黑=视盘）")
            ax2.axis("off")

            # 3. 真实掩码
            ax3 = plt.subplot(4, 4, i * 4 + 3)
            mask_np = masks[i].cpu().numpy()
            ax3.imshow(mask_np, cmap="gray")
            ax3.set_title("真实血管掩码")
            ax3.axis("off")

            # 4. 预测掩码
            ax4 = plt.subplot(4, 4, i * 4 + 4)
            pred_np = preds[i].cpu().numpy()
            ax4.imshow(pred_np, cmap="gray")
            ax4.set_title("预测血管掩码")
            ax4.axis("off")

        plt.tight_layout()  # 自动调整子图间距，避免重叠
        plt.show()

if __name__ == "__main__":
    # 解决PyTorch多线程冲突问题（Windows系统常见）
    os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
    # 启动主函数
    main()

# 🔧 调整说明：
# 1. 将主函数拆分为“初始化配置→加载数据→初始化模型→训练→测试→可视化”6个逻辑块，每个块用标题分隔；
# 2. 用`data_paths`字典管理所有路径；
# 3. 补充“样本数量打印”“学习率下限”等细节，提升调试便利性；
# 4. 可视化部分优化子图标题（如“真实血管掩码”比“真实掩码”更明确）；
# 5. 将`os.environ["KMP_DUPLICATE_LIB_OK"]`移到`if __name__ == "__main__"`内，避免导入时执行；