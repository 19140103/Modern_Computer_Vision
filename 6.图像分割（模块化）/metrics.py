import torch
import torch.nn as nn

from config import CONFIG


def compute_dice(preds, masks, disc_masks=None, smooth=1e-5):
    """计算Dice相似系数（评估分割重叠度）"""
    preds = preds.float()
    masks = masks.float()

    # 应用视盘掩码（排除视盘区域）
    if disc_masks is not None:
        preds = preds * disc_masks.float()
        masks = masks * disc_masks.float()

    intersection = (preds * masks).sum()
    union = preds.sum() + masks.sum()
    return (2. * intersection + smooth) / (union + smooth)


class DiceLoss(nn.Module):
    """Dice损失（适配多类别，支持类别权重）"""
    def __init__(self, smooth=1e-5, class_weights=None):
        super().__init__()
        self.smooth = smooth
        self.class_weights = class_weights if class_weights is not None else torch.tensor(
            CONFIG["train"]["class_weights"]
        )

    def forward(self, logits, mask, disc_mask=None):
        # 转移权重到计算设备
        device = logits.device
        self.class_weights = self.class_weights.to(device)

        # 计算类别概率
        pred = torch.softmax(logits, dim=1)
        mask = mask.float()

        # 应用视盘掩码
        if disc_mask is not None:
            pred = pred * disc_mask.float().unsqueeze(1)
            mask = mask * disc_mask.float()

        # 按类别计算加权损失
        total_loss = 0.0
        for cls in range(CONFIG["model"]["n_classes"]):
            pred_cls = pred[:, cls, :, :]
            mask_cls = (mask == cls).float()
            intersection = (pred_cls * mask_cls).sum()
            union = pred_cls.sum() + mask_cls.sum()
            dice_cls = (2 * intersection + self.smooth) / (union + self.smooth)
            total_loss += self.class_weights[cls] * (1 - dice_cls)

        return total_loss / self.class_weights.sum()