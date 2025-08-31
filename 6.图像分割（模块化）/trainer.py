import torch
import torch.optim as optim
from tqdm import tqdm

from config import CONFIG
from metrics import compute_dice, DiceLoss


def train_epoch(model, dataloader, criterion, optimizer, device):
    """单轮训练：更新模型参数"""
    model.train()
    total_loss = 0.0

    for images, masks, disc_masks in tqdm(dataloader, desc="📌 训练中"):
        # 数据转移到设备
        images = images.to(device)
        masks = masks.to(device)
        disc_masks = disc_masks.to(device)

        # 前向传播
        outputs = model(images)
        loss = criterion(outputs, masks, disc_masks)

        # 反向传播
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)  # 梯度裁剪
        optimizer.step()

        total_loss += loss.item() * images.size(0)

    return total_loss / len(dataloader.dataset)


def evaluate(model, dataloader, criterion, device):
    """单轮评估：计算验证损失与Dice系数"""
    model.eval()
    total_loss = 0.0
    total_dice = 0.0

    with torch.no_grad():
        for images, masks, disc_masks in tqdm(dataloader, desc="📌 评估中"):
            images = images.to(device)
            masks = masks.to(device)
            disc_masks = disc_masks.to(device)

            outputs = model(images)
            loss = criterion(outputs, masks, disc_masks)
            total_loss += loss.item() * images.size(0)

            # 计算Dice系数
            _, preds = torch.max(outputs, dim=1)
            total_dice += compute_dice(preds, masks, disc_masks) * images.size(0)

    return (total_loss / len(dataloader.dataset),
            total_dice / len(dataloader.dataset))


def test(model, dataloader, device):
    """测试集评估：仅计算Dice系数"""
    model.eval()
    total_dice = 0.0

    with torch.no_grad():
        for images, masks, disc_masks in tqdm(dataloader, desc="📌 测试中"):
            images = images.to(device)
            masks = masks.to(device)
            disc_masks = disc_masks.to(device)

            outputs = model(images)
            _, preds = torch.max(outputs, dim=1)
            total_dice += compute_dice(preds, masks, disc_masks) * images.size(0)

    return total_dice / len(dataloader.dataset)


def run_training(model, train_loader, val_loader, device):
    """完整训练循环：多轮训练+模型保存+学习率调度"""
    criterion = DiceLoss()
    optimizer = optim.Adam(model.parameters(), lr=CONFIG["train"]["lr"])
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.6,
        patience=CONFIG["train"]["patience"],
        min_lr=CONFIG["train"]["min_lr"]
    )

    best_val_dice = -1.0
    num_epochs = CONFIG["train"]["num_epochs"]

    print(f"\n🚀 开始训练（共{num_epochs}个epoch）")
    for epoch in range(num_epochs):
        epoch_num = epoch + 1

        # 训练与评估
        train_loss = train_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_dice = evaluate(model, val_loader, criterion, device)

        # 打印结果
        print(f"\n📊 Epoch {epoch_num:02d}/{num_epochs:02d}")
        print(f"   训练损失：{train_loss:.4f}")
        print(f"   验证损失：{val_loss:.4f} | 验证Dice：{val_dice:.4f}")
        print(f"   当前学习率：{optimizer.param_groups[0]['lr']:.6f}")

        # 保存最佳模型
        if val_dice > best_val_dice:
            best_val_dice = val_dice
            torch.save(model.state_dict(), CONFIG["paths"]["save_model"])
            print(f"   🎉 保存最佳模型（验证Dice：{best_val_dice:.4f}）")

        # 调整学习率
        scheduler.step(val_loss)

    return best_val_dice