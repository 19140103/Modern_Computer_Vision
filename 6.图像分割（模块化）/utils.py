import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader, Subset
from sklearn.model_selection import train_test_split
import torch
import albumentations as A
from albumentations.pytorch import ToTensorV2

from config import CONFIG
from dataset import SegmentationDataset


def get_transforms():
    """获取数据转换逻辑（训练集增强，验证/测试集仅预处理）"""
    # 训练集增强
    train_transform = A.Compose([
        A.HorizontalFlip(p=0.5),
        A.Rotate(limit=10, p=0.5),
        A.ElasticTransform(alpha=100, sigma=10, p=0.2),
        A.GaussianBlur(blur_limit=(3, 5), p=0.1),
        A.Normalize(mean=CONFIG["preprocess"]["mean"], std=CONFIG["preprocess"]["std"]),
        ToTensorV2()
    ])

    # 验证/测试集转换
    val_test_transform = A.Compose([
        A.Normalize(mean=CONFIG["preprocess"]["mean"], std=CONFIG["preprocess"]["std"]),
        ToTensorV2()
    ])

    return train_transform, val_test_transform, val_test_transform


def get_dataloaders(train_transform, val_transform, test_transform):
    """创建训练/验证/测试集数据加载器"""
    # 加载数据集
    full_train_dataset = SegmentationDataset(
        images_dir=CONFIG["paths"]["train_images"],
        masks_dir=CONFIG["paths"]["train_masks"],
        disc_masks_dir=CONFIG["paths"]["train_disc_masks"],
        transform=train_transform
    )

    test_dataset = SegmentationDataset(
        images_dir=CONFIG["paths"]["test_images"],
        masks_dir=CONFIG["paths"]["test_masks"],
        disc_masks_dir=CONFIG["paths"]["test_disc_masks"],
        transform=test_transform
    )

    # 划分训练/验证集
    train_indices, val_indices = train_test_split(
        range(len(full_train_dataset)),
        test_size=0.25,
        random_state=CONFIG["train"]["random_state"]
    )

    train_dataset = Subset(full_train_dataset, train_indices)
    val_dataset = Subset(full_train_dataset, val_indices)
    val_dataset.dataset.transform = val_transform  # 覆盖验证集转换

    # 创建DataLoader
    def _create_loader(dataset, shuffle):
        return DataLoader(
            dataset,
            batch_size=CONFIG["train"]["batch_size"],
            shuffle=shuffle,
            num_workers=0  # Windows系统设为0，Linux可设为CPU核心数
        )

    train_loader = _create_loader(train_dataset, shuffle=True)
    val_loader = _create_loader(val_dataset, shuffle=False)
    test_loader = _create_loader(test_dataset, shuffle=False)

    # 打印数据集信息
    print(
        f"✅ 数据集加载完成：\n"
        f"   训练集：{len(train_dataset)}样本 | 验证集：{len(val_dataset)}样本 | 测试集：{len(test_dataset)}样本"
    )

    return train_loader, val_loader, test_loader


def visualize_predictions(model, val_loader, device):
    """可视化验证集预测结果"""
    # 解决中文显示
    plt.rcParams["font.family"] = ["SimHei", "sans-serif"]
    plt.rcParams["axes.unicode_minus"] = False

    model.eval()
    with torch.no_grad():
        # 取第一个批次数据
        batch_data = next(iter(val_loader))
        images, masks, disc_masks = batch_data
        images = images.to(device)

        # 模型预测
        outputs = model(images)
        _, preds = torch.max(outputs, dim=1)

        # 可视化4个样本
        plt.figure(figsize=(16, 16))
        num_samples = min(4, len(images))

        for i in range(num_samples):
            # 输入图像（反归一化）
            ax1 = plt.subplot(4, 4, i*4 + 1)
            img_np = images[i].cpu().permute(1, 2, 0).numpy()
            img_np = img_np * np.array(CONFIG["preprocess"]["std"]) + np.array(CONFIG["preprocess"]["mean"])
            img_np = np.clip(img_np, 0, 1)
            ax1.imshow(img_np)
            ax1.set_title("输入图像")
            ax1.axis("off")

            # 视盘掩码
            ax2 = plt.subplot(4, 4, i*4 + 2)
            ax2.imshow(disc_masks[i].cpu().numpy(), cmap="gray")
            ax2.set_title("视盘掩码（黑=视盘）")
            ax2.axis("off")

            # 真实掩码
            ax3 = plt.subplot(4, 4, i*4 + 3)
            ax3.imshow(masks[i].cpu().numpy(), cmap="gray")
            ax3.set_title("真实血管掩码")
            ax3.axis("off")

            # 预测掩码
            ax4 = plt.subplot(4, 4, i*4 + 4)
            ax4.imshow(preds[i].cpu().numpy(), cmap="gray")
            ax4.set_title("预测血管掩码")
            ax4.axis("off")

        plt.tight_layout()
        plt.show()