import os

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from config.config import Config
from utils.utils import preprocess_image
from utils.vintage_augmentation import VintageDegradationPipeline, create_default_vintage_pipeline


class ColorizationDataset(Dataset):
    """
    图像上色数据集类
    加载图像并转换为LAB颜色空间，分离L通道和AB通道
    
    支持老照片退化模拟训练：
    - 对彩色原图随机应用各种退化（高斯模糊、椒盐噪声、对比度衰减、棕褐色调、银盐颗粒等）
    - 然后转换为灰度作为模型输入
    - 原始彩色作为监督信号
    
    这种策略让模型学习从低质量输入恢复高质量输出，特别适合老照片上色任务。
    """
    
    def __init__(self, root_dir, image_size=Config.IMAGE_SIZE, transform=None, is_train=True,
                 use_vintage_degradation=False, vintage_strength='medium', vintage_pipeline=None):
        """
        初始化数据集
        :param root_dir: 数据集根目录
        :param image_size: 图像大小
        :param transform: 数据增强变换
        :param is_train: 是否为训练集（影响数据增强策略）
        :param use_vintage_degradation: 是否启用老照片退化模拟
        :param vintage_strength: 退化强度（'light', 'medium', 'strong'）
        :param vintage_pipeline: 可选的自定义 VintageDegradationPipeline 实例
        """
        self.root_dir = root_dir
        self.image_size = image_size
        self.transform = transform
        self.is_train = is_train
        
        # 老照片退化相关参数
        self.use_vintage_degradation = use_vintage_degradation
        self.vintage_pipeline = vintage_pipeline
        
        # 如果启用退化但没有提供管道，创建默认管道
        if use_vintage_degradation and self.vintage_pipeline is None:
            self.vintage_pipeline = create_default_vintage_pipeline(strength=vintage_strength)
            print(f'ColorizationDataset: Vintage degradation enabled (strength: {vintage_strength})')
        
        # 获取所有图像文件路径
        self.image_paths = []
        supported_extensions = ('.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff')
        
        if os.path.exists(root_dir):
            for filename in os.listdir(root_dir):
                if filename.lower().endswith(supported_extensions):
                    self.image_paths.append(os.path.join(root_dir, filename))
        
        # 定义基础变换
        self.basic_transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
        ])
        
        # 定义训练时的数据增强（不包含退化，退化单独处理）
        self.train_transform = transforms.Compose([
            transforms.RandomHorizontalFlip(p=Config.HORIZONTAL_FLIP_PROB),
            transforms.RandomRotation(degrees=Config.ROTATION_DEGREES),
        ])
    
    def __len__(self):
        """返回数据集大小"""
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        """
        获取数据集中的一个样本
        
        如果启用了老照片退化模拟：
        - 对彩色原图应用退化
        - 退化后的图像转换为灰度作为模型输入
        - 原始彩色作为监督信号
        
        :param idx: 样本索引
        :return: 包含L通道、AB通道和原始图像路径的字典
        """
        if torch.is_tensor(idx):
            idx = idx.tolist()
        
        # 读取图像
        img_path = self.image_paths[idx]
        image = Image.open(img_path).convert('RGB')
        
        # 应用基础变换
        image = self.basic_transform(image)
        
        # 训练时应用数据增强（不包含退化）
        if self.is_train and self.transform:
            image = self.train_transform(image)
        
        # 应用老照片退化模拟（如果启用）
        if self.use_vintage_degradation and self.vintage_pipeline is not None and self.is_train:
            # 处理样本：彩色原图 -> 随机退化 -> 灰度图
            processed = self.vintage_pipeline.process_train_sample(image)
            
            # 使用退化后的灰度图提取L通道（模型输入）
            # 使用原始彩色图提取AB通道（监督信号）
            l_tensor, _ = preprocess_image(processed['degraded_gray'], self.image_size)
            _, ab_tensor = preprocess_image(processed['original_color'], self.image_size)
        else:
            # 不应用退化，使用原始逻辑
            # 预处理图像：转换为LAB，分离L和AB通道，归一化
            l_tensor, ab_tensor = preprocess_image(image, self.image_size)
        
        sample = {
            'L': l_tensor,
            'AB': ab_tensor,
            'path': img_path
        }
        
        # 如果启用了退化，添加额外信息用于调试
        if self.use_vintage_degradation:
            sample['use_vintage'] = True
        
        return sample


class InferenceDataset(Dataset):
    """
    推理数据集类
    用于加载黑白图像进行上色推理
    """
    
    def __init__(self, root_dir, image_size=Config.IMAGE_SIZE):
        """
        初始化推理数据集
        :param root_dir: 输入图像目录
        :param image_size: 图像大小
        """
        self.root_dir = root_dir
        self.image_size = image_size
        
        # 获取所有图像文件路径
        self.image_paths = []
        supported_extensions = ('.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff')
        
        if os.path.exists(root_dir):
            for filename in os.listdir(root_dir):
                if filename.lower().endswith(supported_extensions):
                    self.image_paths.append(os.path.join(root_dir, filename))
        
        # 定义基础变换
        self.basic_transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
        ])
    
    def __len__(self):
        """返回数据集大小"""
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        """
        获取数据集中的一个样本
        :param idx: 样本索引
        :return: 包含L通道和原始图像路径的字典
        """
        if torch.is_tensor(idx):
            idx = idx.tolist()
        
        # 读取图像
        img_path = self.image_paths[idx]
        image = Image.open(img_path)
        
        # 转换为灰度图（如果是彩色图）
        if image.mode != 'L':
            image = image.convert('L')
            # 转换为RGB以便后续处理
            image = Image.merge('RGB', (image, image, image))
        
        # 应用基础变换
        image = self.basic_transform(image)
        
        # 预处理图像：转换为LAB，分离L和AB通道，归一化
        # 对于黑白图像，AB通道会是0，但我们只需要L通道
        l_tensor, _ = preprocess_image(image, self.image_size)
        
        sample = {
            'L': l_tensor,
            'path': img_path
        }
        
        return sample


def get_data_loader(root_dir, batch_size=Config.BATCH_SIZE, 
                    image_size=Config.IMAGE_SIZE, shuffle=True, 
                    num_workers=Config.NUM_WORKERS, is_train=True,
                    use_vintage_degradation=False, vintage_strength='medium'):
    """
    创建数据加载器
    :param root_dir: 数据集根目录
    :param batch_size: 批次大小
    :param image_size: 图像大小
    :param shuffle: 是否打乱数据
    :param num_workers: 工作进程数
    :param is_train: 是否为训练集
    :param use_vintage_degradation: 是否启用老照片退化模拟（仅训练集有效）
    :param vintage_strength: 退化强度（'light', 'medium', 'strong'）
    :return: DataLoader实例
    """
    dataset = ColorizationDataset(
        root_dir=root_dir,
        image_size=image_size,
        transform=is_train,
        is_train=is_train,
        use_vintage_degradation=use_vintage_degradation if is_train else False,
        vintage_strength=vintage_strength
    )
    
    data_loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available()
    )
    
    return data_loader


def get_inference_loader(root_dir, batch_size=Config.BATCH_SIZE, 
                         image_size=Config.IMAGE_SIZE, 
                         num_workers=Config.NUM_WORKERS):
    """
    创建推理数据加载器
    :param root_dir: 输入图像目录
    :param batch_size: 批次大小
    :param image_size: 图像大小
    :param num_workers: 工作进程数
    :return: DataLoader实例
    """
    dataset = InferenceDataset(
        root_dir=root_dir,
        image_size=image_size
    )
    
    data_loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available()
    )
    
    return data_loader
