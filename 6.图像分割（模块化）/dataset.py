import os
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from config import CONFIG


class SegmentationDataset(Dataset):
    """眼底血管分割数据集（适配DRIVE数据集）"""

    def __init__(self, images_dir, masks_dir, disc_masks_dir=None, transform=None):
        self.images_dir = images_dir
        self.masks_dir = masks_dir
        self.disc_masks_dir = disc_masks_dir
        self.image_size = CONFIG["train"]["image_size"]
        self.transform = transform

        # 获取图像文件名列表
        self.images = [
            f for f in os.listdir(images_dir)
            if f.endswith(('png', 'jpg', 'jpeg', 'tif', 'tiff'))
        ]

        # 验证文件完整性
        self._check_files()

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        # 读取图像与血管掩码
        img_name = self.images[idx]
        prefix = img_name.split("_")[0]

        # 构建文件路径
        img_path = os.path.join(self.images_dir, img_name)
        mask_name = f"{prefix}_manual1.gif"
        mask_path = os.path.join(self.masks_dir, mask_name)

        # 预处理图像（BGR→RGB→Resize）
        image = cv2.imread(img_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = cv2.resize(image, self.image_size)

        # 预处理血管掩码（灰度→二值化→Resize）
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise ValueError(f"无法读取血管掩码：{mask_path}")
        mask = cv2.resize(mask, self.image_size, interpolation=cv2.INTER_NEAREST)
        mask = (mask > 0).astype(np.uint8)  # 二值化（0=背景，1=血管）,Unsigned 8-bit Integer

        # 验证掩码有效性
        if mask.sum() == 0:
            raise ValueError(f"掩码 {mask_path} 无血管像素！")

        # 读取视盘掩码（可选）
        disc_mask = None
        if self.disc_masks_dir is not None:
            disc_mask_name = f"{prefix}_training_mask.gif" if 'training' in self.images_dir else f"{prefix}_test_mask.gif"
            disc_mask_path = os.path.join(self.disc_masks_dir, disc_mask_name)
            disc_mask = cv2.imread(disc_mask_path, cv2.IMREAD_GRAYSCALE)

            if disc_mask is not None:
                disc_mask = cv2.resize(disc_mask, self.image_size, interpolation=cv2.INTER_NEAREST)
                disc_mask = (disc_mask > 0).astype(np.uint8)  # 1=视盘区域

        # 应用数据增强
        if self.transform:
            augmented = self.transform(image=image, mask=mask)
            image = augmented['image']
            mask = augmented['mask'].long()

            if disc_mask is not None:
                disc_mask = torch.from_numpy(disc_mask).long()

        return (image, mask, disc_mask) if disc_mask is not None else (image, mask)

    def _check_files(self):
        """验证图像与掩码文件是否匹配"""
        for img_name in self.images:
            prefix = img_name.split("_")[0]

            # 验证血管掩码
            mask_path = os.path.join(self.masks_dir, f"{prefix}_manual1.gif")
            if not os.path.exists(mask_path):
                raise FileNotFoundError(f"血管掩码不存在：{mask_path}")

            # 验证视盘掩码
            if self.disc_masks_dir is not None:
                disc_mask_name = f"{prefix}_training_mask.gif" if 'training' in self.images_dir else f"{prefix}_test_mask.gif"
                disc_mask_path = os.path.join(self.disc_masks_dir, disc_mask_name)
                if not os.path.exists(disc_mask_path):
                    raise FileNotFoundError(f"视盘掩码不存在：{disc_mask_path}")