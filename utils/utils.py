import numpy as np
import torch
from PIL import Image
from skimage.color import lab2rgb, rgb2lab

from config.config import Config


def rgb_to_lab(image):
    """
    将RGB图像转换为LAB颜色空间
    :param image: PIL Image或numpy数组，范围[0, 255]
    :return: LAB图像，L通道范围[0, 100]，AB通道范围[-128, 127]
    """
    if isinstance(image, Image.Image):
        image = np.array(image)
    
    # 确保图像是3通道
    if image.ndim == 2:
        image = np.stack([image, image, image], axis=2)
    
    # 转换为float32并归一化到[0, 1]
    image = image.astype(np.float32) / 255.0
    
    # 转换为LAB颜色空间
    lab = rgb2lab(image)
    
    return lab


def lab_to_rgb(lab):
    """
    将LAB图像转换为RGB颜色空间
    :param lab: LAB图像，L通道范围[0, 100]，AB通道范围[-128, 127]
    :return: RGB图像，范围[0, 255]
    """
    # 确保是numpy数组
    if isinstance(lab, torch.Tensor):
        lab = lab.cpu().numpy()
    
    # 转换为float64以避免精度问题
    lab = lab.astype(np.float64)
    
    # 转换为RGB
    rgb = lab2rgb(lab)
    
    # 转换为uint8
    rgb = (rgb * 255).astype(np.uint8)
    
    return rgb


def normalize_l(l_channel):
    """
    归一化L通道到[-1, 1]范围
    :param l_channel: L通道，范围[0, 100]
    :return: 归一化后的L通道，范围[-1, 1]
    """
    mean = Config.L_MEAN[0]
    std = Config.L_STD[0]
    return (l_channel - mean) / std


def normalize_ab(ab_channels):
    """
    归一化AB通道到[-1, 1]范围
    :param ab_channels: AB通道，范围[-128, 127]
    :return: 归一化后的AB通道，范围[-1, 1]
    """
    mean = np.array(Config.AB_MEAN)
    std = np.array(Config.AB_STD)
    return (ab_channels - mean) / std


def denormalize_l(l_channel):
    """
    反归一化L通道到原始范围[0, 100]
    :param l_channel: 归一化后的L通道，范围[-1, 1]
    :return: 原始范围的L通道，范围[0, 100]
    """
    mean = Config.L_MEAN[0]
    std = Config.L_STD[0]
    return l_channel * std + mean


def denormalize_ab(ab_channels):
    """
    反归一化AB通道到原始范围[-128, 127]
    :param ab_channels: 归一化后的AB通道，范围[-1, 1]
    :return: 原始范围的AB通道，范围[-128, 127]
    """
    mean = np.array(Config.AB_MEAN)
    std = np.array(Config.AB_STD)
    return ab_channels * std + mean


def combine_l_ab(l_channel, ab_channels):
    """
    组合L通道和AB通道为LAB图像
    :param l_channel: L通道
    :param ab_channels: AB通道
    :return: 组合后的LAB图像
    """
    # 确保维度匹配
    if l_channel.ndim == 2:
        l_channel = l_channel[:, :, np.newaxis]
    
    if ab_channels.ndim == 2:
        ab_channels = ab_channels[:, :, np.newaxis]
    
    # 组合
    lab = np.concatenate([l_channel, ab_channels], axis=2)
    
    return lab


def preprocess_image(image, image_size=Config.IMAGE_SIZE):
    """
    预处理图像：调整大小、转换为LAB、归一化
    :param image: PIL Image或numpy数组
    :param image_size: 目标图像大小
    :return: 预处理后的L通道和AB通道（torch.Tensor）
    """
    # 转换为PIL Image
    if isinstance(image, np.ndarray):
        image = Image.fromarray(image.astype(np.uint8))
    
    # 调整大小
    image = image.resize((image_size, image_size), Image.BILINEAR)
    
    # 转换为LAB
    lab = rgb_to_lab(image)
    
    # 分离L和AB通道
    l_channel = lab[:, :, 0:1]
    ab_channels = lab[:, :, 1:3]
    
    # 归一化
    l_normalized = normalize_l(l_channel)
    ab_normalized = normalize_ab(ab_channels)
    
    # 转换为torch.Tensor并调整维度顺序 (H, W, C) -> (C, H, W)
    l_tensor = torch.from_numpy(l_normalized.transpose(2, 0, 1)).float()
    ab_tensor = torch.from_numpy(ab_normalized.transpose(2, 0, 1)).float()
    
    return l_tensor, ab_tensor


def postprocess_output(l_tensor, ab_tensor):
    """
    后处理模型输出：反归一化、组合为LAB、转换为RGB
    :param l_tensor: L通道的torch.Tensor (C, H, W)
    :param ab_tensor: AB通道的torch.Tensor (C, H, W)
    :return: RGB图像（numpy数组）
    """
    # 转换为numpy并调整维度顺序 (C, H, W) -> (H, W, C)
    l_channel = l_tensor.cpu().numpy().transpose(1, 2, 0)
    ab_channels = ab_tensor.cpu().numpy().transpose(1, 2, 0)
    
    # 反归一化
    l_denormalized = denormalize_l(l_channel)
    ab_denormalized = denormalize_ab(ab_channels)
    
    # 组合为LAB
    lab = combine_l_ab(l_denormalized, ab_denormalized)
    
    # 转换为RGB
    rgb = lab_to_rgb(lab)
    
    return rgb
