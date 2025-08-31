import os
import torch
from config import CONFIG
from model import create_unet_model
from utils import get_transforms, get_dataloaders, visualize_predictions
from trainer import run_training, test


def main():
    # 1. 初始化设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"✅ 使用计算设备：{device}")

    # 2. 获取数据转换
    train_transform, val_transform, test_transform = get_transforms()

    # 3. 创建数据加载器
    train_loader, val_loader, test_loader = get_dataloaders(
        train_transform, val_transform, test_transform
    )

    # 4. 初始化模型
    model = create_unet_model(device)
    print("✅ 模型初始化完成")

    # 5. 训练模型
    best_val_dice = run_training(model, train_loader, val_loader, device)

    # 6. 测试集评估
    print(f"\n📝 加载最佳模型（最佳验证Dice：{best_val_dice:.4f}）")
    model.load_state_dict(torch.load(CONFIG["paths"]["save_model"]))
    test_dice = test(model, test_loader, device)
    print(f"✅ 测试集最终Dice系数：{test_dice:.4f}")

    # 7. 可视化结果
    visualize_predictions(model, val_loader, device)


if __name__ == "__main__":
    # 解决Windows多线程冲突
    os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
    main()