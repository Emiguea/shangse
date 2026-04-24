import os

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

from config.config import Config
from utils.utils import (combine_l_ab, denormalize_ab, denormalize_l,
                          lab_to_rgb)


def visualize_colorization(original_image, colorized_image, save_path=None, 
                           title='Colorization Comparison'):
    """
    可视化上色结果对比
    显示原始灰度图和上色后的彩色图并排对比
    :param original_image: 原始图像（可以是PIL Image、numpy数组或路径）
    :param colorized_image: 上色后的图像（可以是PIL Image、numpy数组或路径）
    :param save_path: 保存路径，如果为None则显示图像
    :param title: 图表标题
    """
    # 加载原始图像
    if isinstance(original_image, str):
        original = Image.open(original_image)
    elif isinstance(original_image, np.ndarray):
        original = Image.fromarray(original_image.astype(np.uint8))
    else:
        original = original_image
    
    # 加载上色后的图像
    if isinstance(colorized_image, str):
        colorized = Image.open(colorized_image)
    elif isinstance(colorized_image, np.ndarray):
        colorized = Image.fromarray(colorized_image.astype(np.uint8))
    else:
        colorized = colorized_image
    
    # 转换为RGB模式
    if original.mode != 'RGB':
        original = original.convert('RGB')
    if colorized.mode != 'RGB':
        colorized = colorized.convert('RGB')
    
    # 创建图形
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    
    # 显示原始图像
    axes[0].imshow(original)
    axes[0].set_title('Original (Grayscale)')
    axes[0].axis('off')
    
    # 显示上色后的图像
    axes[1].imshow(colorized)
    axes[1].set_title('Colorized')
    axes[1].axis('off')
    
    # 设置整体标题
    plt.suptitle(title, fontsize=16)
    
    # 调整布局
    plt.tight_layout()
    
    # 保存或显示
    if save_path is not None:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f'Visualization saved to {save_path}')
        plt.close()
    else:
        plt.show()


def plot_color_distribution(real_ab, fake_ab=None, save_path=None, 
                            title='Color Distribution (AB Channels)'):
    """
    绘制AB通道的色彩分布
    :param real_ab: 真实的AB通道数据（numpy数组或torch.Tensor）
    :param fake_ab: 生成的AB通道数据（可选）
    :param save_path: 保存路径
    :param title: 图表标题
    """
    # 转换为numpy数组
    if isinstance(real_ab, torch.Tensor):
        real_ab = real_ab.cpu().numpy()
    if fake_ab is not None and isinstance(fake_ab, torch.Tensor):
        fake_ab = fake_ab.cpu().numpy()
    
    # 调整维度
    # 如果是4D张量 [B, C, H, W]，展平为 [B*H*W, C]
    if real_ab.ndim == 4:
        real_ab = real_ab.transpose(0, 2, 3, 1).reshape(-1, 2)
    if fake_ab is not None and fake_ab.ndim == 4:
        fake_ab = fake_ab.transpose(0, 2, 3, 1).reshape(-1, 2)
    
    # 随机采样以提高性能
    sample_size = 10000
    if len(real_ab) > sample_size:
        indices = np.random.choice(len(real_ab), sample_size, replace=False)
        real_ab_sample = real_ab[indices]
    else:
        real_ab_sample = real_ab
    
    if fake_ab is not None:
        if len(fake_ab) > sample_size:
            indices = np.random.choice(len(fake_ab), sample_size, replace=False)
            fake_ab_sample = fake_ab[indices]
        else:
            fake_ab_sample = fake_ab
    
    # 创建图形
    if fake_ab is not None:
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    else:
        fig, ax = plt.subplots(1, 1, figsize=(8, 6))
        axes = [ax]
    
    # 绘制真实色彩分布
    ax_real = axes[0]
    h_real = ax_real.hist2d(real_ab_sample[:, 0], real_ab_sample[:, 1], 
                             bins=50, cmap='viridis', range=[[-128, 127], [-128, 127]])
    ax_real.set_xlabel('A Channel (Green-Red)')
    ax_real.set_ylabel('B Channel (Blue-Yellow)')
    ax_real.set_title('Real Color Distribution')
    ax_real.set_xlim(-128, 127)
    ax_real.set_ylim(-128, 127)
    plt.colorbar(h_real[3], ax=ax_real)
    
    # 绘制生成色彩分布（如果提供）
    if fake_ab is not None:
        ax_fake = axes[1]
        h_fake = ax_fake.hist2d(fake_ab_sample[:, 0], fake_ab_sample[:, 1], 
                                 bins=50, cmap='viridis', range=[[-128, 127], [-128, 127]])
        ax_fake.set_xlabel('A Channel (Green-Red)')
        ax_fake.set_ylabel('B Channel (Blue-Yellow)')
        ax_fake.set_title('Generated Color Distribution')
        ax_fake.set_xlim(-128, 127)
        ax_fake.set_ylim(-128, 127)
        plt.colorbar(h_fake[3], ax=ax_fake)
    
    # 设置整体标题
    plt.suptitle(title, fontsize=16)
    
    # 调整布局
    plt.tight_layout()
    
    # 保存或显示
    if save_path is not None:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f'Color distribution plot saved to {save_path}')
        plt.close()
    else:
        plt.show()


def create_comparison_grid(images, titles=None, cols=3, save_path=None, 
                           title='Image Comparison Grid'):
    """
    创建图像对比网格
    :param images: 图像列表（PIL Image或numpy数组）
    :param titles: 每个图像的标题列表（可选）
    :param cols: 列数
    :param save_path: 保存路径
    :param title: 整体标题
    """
    n_images = len(images)
    rows = (n_images + cols - 1) // cols
    
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 4, rows * 4))
    if rows == 1:
        axes = axes.reshape(1, -1)
    if cols == 1:
        axes = axes.reshape(-1, 1)
    
    for i, ax in enumerate(axes.flat):
        if i < n_images:
            img = images[i]
            if isinstance(img, np.ndarray):
                img = Image.fromarray(img.astype(np.uint8))
            if img.mode != 'RGB':
                img = img.convert('RGB')
            
            ax.imshow(img)
            if titles is not None and i < len(titles):
                ax.set_title(titles[i], fontsize=10)
            ax.axis('off')
        else:
            ax.axis('off')
    
    plt.suptitle(title, fontsize=16)
    plt.tight_layout()
    
    if save_path is not None:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f'Comparison grid saved to {save_path}')
        plt.close()
    else:
        plt.show()


def visualize_training_progress(l_channel, real_ab, fake_ab, epoch, batch_idx, 
                                 save_dir, num_samples=3):
    """
    可视化训练过程中的进度
    保存原始灰度图、真实彩色图和生成彩色图的对比
    :param l_channel: L通道数据（torch.Tensor）
    :param real_ab: 真实AB通道数据（torch.Tensor）
    :param fake_ab: 生成AB通道数据（torch.Tensor）
    :param epoch: 当前epoch
    :param batch_idx: 当前batch索引
    :param save_dir: 保存目录
    :param num_samples: 要可视化的样本数量
    """
    os.makedirs(save_dir, exist_ok=True)
    
    # 转换为numpy并反归一化
    l_np = l_channel.cpu().numpy()
    real_ab_np = real_ab.cpu().numpy()
    fake_ab_np = fake_ab.cpu().numpy()
    
    l_denorm = denormalize_l(l_np)
    real_ab_denorm = denormalize_ab(real_ab_np)
    fake_ab_denorm = denormalize_ab(fake_ab_np)
    
    # 可视化前几个样本
    for i in range(min(num_samples, l_denorm.shape[0])):
        # 获取单个样本
        l_sample = l_denorm[i].transpose(1, 2, 0)
        real_ab_sample = real_ab_denorm[i].transpose(1, 2, 0)
        fake_ab_sample = fake_ab_denorm[i].transpose(1, 2, 0)
        
        # 组合为LAB并转换为RGB
        real_lab = combine_l_ab(l_sample, real_ab_sample)
        fake_lab = combine_l_ab(l_sample, fake_ab_sample)
        
        real_rgb = lab_to_rgb(real_lab)
        fake_rgb = lab_to_rgb(fake_lab)
        
        # 创建灰度图（仅L通道）
        gray_lab = combine_l_ab(l_sample, np.zeros_like(real_ab_sample))
        gray_rgb = lab_to_rgb(gray_lab)
        
        # 创建对比图
        images = [
            Image.fromarray(gray_rgb),
            Image.fromarray(real_rgb),
            Image.fromarray(fake_rgb)
        ]
        
        titles = [
            'Input (Grayscale)',
            'Ground Truth',
            'Generated'
        ]
        
        save_path = os.path.join(
            save_dir, 
            f'epoch_{epoch+1}_batch_{batch_idx}_sample_{i}.png'
        )
        
        create_comparison_grid(
            images=images,
            titles=titles,
            cols=3,
            save_path=save_path,
            title=f'Training Progress - Epoch {epoch+1}, Batch {batch_idx}, Sample {i}'
        )


def plot_loss_curves(losses_g, losses_d, val_losses_g=None, val_losses_d=None,
                     save_path=None, title='Training Loss Curves'):
    """
    绘制损失曲线
    :param losses_g: 生成器训练损失列表
    :param losses_d: 判别器训练损失列表
    :param val_losses_g: 生成器验证损失列表（可选）
    :param val_losses_d: 判别器验证损失列表（可选）
    :param save_path: 保存路径
    :param title: 图表标题
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # 绘制生成器损失
    ax_g = axes[0]
    epochs_g = range(1, len(losses_g) + 1)
    ax_g.plot(epochs_g, losses_g, 'b-', label='Train')
    if val_losses_g is not None and len(val_losses_g) > 0:
        epochs_val_g = range(1, len(val_losses_g) + 1)
        ax_g.plot(epochs_val_g, val_losses_g, 'r-', label='Validation')
    ax_g.set_xlabel('Epoch')
    ax_g.set_ylabel('Generator Loss')
    ax_g.set_title('Generator Loss')
    ax_g.legend()
    ax_g.grid(True, alpha=0.3)
    
    # 绘制判别器损失
    ax_d = axes[1]
    epochs_d = range(1, len(losses_d) + 1)
    ax_d.plot(epochs_d, losses_d, 'b-', label='Train')
    if val_losses_d is not None and len(val_losses_d) > 0:
        epochs_val_d = range(1, len(val_losses_d) + 1)
        ax_d.plot(epochs_val_d, val_losses_d, 'r-', label='Validation')
    ax_d.set_xlabel('Epoch')
    ax_d.set_ylabel('Discriminator Loss')
    ax_d.set_title('Discriminator Loss')
    ax_d.legend()
    ax_d.grid(True, alpha=0.3)
    
    plt.suptitle(title, fontsize=16)
    plt.tight_layout()
    
    if save_path is not None:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f'Loss curves saved to {save_path}')
        plt.close()
    else:
        plt.show()


def visualize_feature_maps(features, save_dir=None, num_features=8):
    """
    可视化特征图
    :param features: 特征字典，键为层名，值为特征张量
    :param save_dir: 保存目录
    :param num_features: 每层可视化的特征数量
    """
    for layer_name, feature in features.items():
        if isinstance(feature, torch.Tensor):
            feature = feature.cpu().numpy()
        
        # 调整维度
        if feature.ndim == 4:
            # [B, C, H, W] -> 取第一个样本
            feature = feature[0]  # [C, H, W]
        
        # 获取特征图数量
        n_features = min(num_features, feature.shape[0])
        
        # 创建图形
        fig, axes = plt.subplots(1, n_features, figsize=(n_features * 3, 3))
        if n_features == 1:
            axes = [axes]
        
        for i in range(n_features):
            ax = axes[i]
            # 可视化单个特征图
            feat_map = feature[i]
            # 归一化到[0, 1]以便显示
            feat_map_normalized = (feat_map - feat_map.min()) / (feat_map.max() - feat_map.min() + 1e-8)
            ax.imshow(feat_map_normalized, cmap='viridis')
            ax.set_title(f'Feature {i+1}')
            ax.axis('off')
        
        plt.suptitle(f'Feature Maps - {layer_name}', fontsize=14)
        plt.tight_layout()
        
        if save_dir is not None:
            os.makedirs(save_dir, exist_ok=True)
            save_path = os.path.join(save_dir, f'features_{layer_name}.png')
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f'Feature maps for {layer_name} saved to {save_path}')
            plt.close()
        else:
            plt.show()
