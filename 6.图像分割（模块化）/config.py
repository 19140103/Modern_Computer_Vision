# 配置参数集中管理，修改仅需改此处
CONFIG = {
    # 模型参数
    "model": {
        "n_channels": 3,       # 输入通道数（RGB）
        "n_classes": 2,        # 分割类别（0=背景，1=血管）
        "bilinear": False      # 上采样方式（False=转置卷积）
    },
    # 训练超参数
    "train": {
        "image_size": (448, 448),  # 图像尺寸
        "class_weights": [1.0, 25.0],  # 类别权重
        "batch_size": 4,       # 批量大小
        "num_epochs": 40,      # 训练轮次
        "lr": 8e-5,            # 初始学习率
        "min_lr": 5e-7,        # 最小学习率
        "patience": 3,         # 学习率调整耐心值3轮
        "random_state": 42     # 随机种子
    },
    # 路径配置（请根据实际路径修改）
    "paths": {
        "train_images": "dataset1/training/images/",
        "train_masks": "dataset1/training/1st_manual/",
        "train_disc_masks": "dataset1/training/mask/",
        "test_images": "dataset1/test/images/",
        "test_masks": "dataset1/test/1st_manual/",
        "test_disc_masks": "dataset1/test/mask/",
        "save_model": "best_unet_model.pth"  # 模型保存路径
    },
    # 预处理参数
    "preprocess": {
        "mean": [0.283, 0.283, 0.283],  # 归一化均值
        "std": [0.162, 0.162, 0.162]    # 归一化标准差
    }
}