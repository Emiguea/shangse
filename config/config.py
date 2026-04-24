import os

import torch


class Config:
    # 项目根目录
    ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    # 数据目录
    DATA_DIR = os.path.join(ROOT_DIR, 'data')
    TRAIN_DIR = os.path.join(DATA_DIR, 'train')
    VAL_DIR = os.path.join(DATA_DIR, 'val')
    TEST_DIR = os.path.join(DATA_DIR, 'test')
    INPUT_DIR = os.path.join(DATA_DIR, 'input')
    OUTPUT_DIR = os.path.join(ROOT_DIR, 'outputs')

    # 模型检查点目录
    CHECKPOINT_DIR = os.path.join(ROOT_DIR, 'checkpoints')

    # 图像参数
    IMAGE_SIZE = 256
    BATCH_SIZE = 8
    NUM_WORKERS = 4

    # 训练参数
    NUM_EPOCHS = 100
    LEARNING_RATE = 2e-4
    BETA1 = 0.5
    BETA2 = 0.999

    # 损失函数权重
    LAMBDA_L1 = 100.0
    LAMBDA_PERCEPTUAL = 10.0
    LAMBDA_ADVERSARIAL = 1.0

    # 设备配置
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # 颜色空间参数
    # LAB颜色空间中，L通道范围[0, 100]，AB通道范围[-128, 127]
    L_MEAN = [50.0]
    L_STD = [50.0]
    AB_MEAN = [0.0, 0.0]
    AB_STD = [128.0, 128.0]

    # 数据增强参数
    HORIZONTAL_FLIP_PROB = 0.5
    ROTATION_DEGREES = 10

    # 模型保存频率
    SAVE_FREQ = 10
    VAL_FREQ = 5

    # 可视化参数
    VISUALIZATION_DIR = os.path.join(OUTPUT_DIR, 'visualizations')
    COLOR_DISTRIBUTION_DIR = os.path.join(OUTPUT_DIR, 'color_distributions')

    @classmethod
    def create_directories(cls):
        """创建必要的目录"""
        directories = [
            cls.DATA_DIR,
            cls.TRAIN_DIR,
            cls.VAL_DIR,
            cls.TEST_DIR,
            cls.INPUT_DIR,
            cls.OUTPUT_DIR,
            cls.CHECKPOINT_DIR,
            cls.VISUALIZATION_DIR,
            cls.COLOR_DISTRIBUTION_DIR
        ]
        for directory in directories:
            os.makedirs(directory, exist_ok=True)
