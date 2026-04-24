import argparse
import os

import numpy as np
import torch
from PIL import Image

from config.config import Config
from models.attention import decode_semantic_map
from models.attention_generator import AttentionUNetGenerator
from utils.utils import (combine_l_ab, denormalize_ab, denormalize_l,
                          lab_to_rgb, preprocess_image)


def parse_args():
    """
    解析命令行参数
    """
    parser = argparse.ArgumentParser(description='Colorize Black and White Images with Attention Model')
    
    # 输入输出参数
    parser.add_argument('--input', type=str, required=True,
                        help='Input image path or directory containing images')
    parser.add_argument('--output_dir', type=str, default=Config.OUTPUT_DIR,
                        help='Output directory for colorized images')
    
    # 模型参数
    parser.add_argument('--model_path', type=str, required=True,
                        help='Path to trained generator model checkpoint')
    parser.add_argument('--image_size', type=int, default=Config.IMAGE_SIZE,
                        help='Image size for processing')
    
    # bilinear 参数
    bilinear_group = parser.add_mutually_exclusive_group()
    bilinear_group.add_argument('--bilinear', action='store_true', dest='bilinear',
                                 help='Use bilinear upsampling (must match training)')
    bilinear_group.add_argument('--no-bilinear', action='store_false', dest='bilinear',
                                 help='Do NOT use bilinear upsampling (use transposed conv, must match training)')
    parser.set_defaults(bilinear=True)
    
    # use_attention 参数
    use_attention_group = parser.add_mutually_exclusive_group()
    use_attention_group.add_argument('--use_attention', action='store_true', dest='use_attention',
                                      help='Use CBAM attention modules')
    use_attention_group.add_argument('--no-use_attention', action='store_false', dest='use_attention',
                                      help='Do NOT use CBAM attention modules')
    parser.set_defaults(use_attention=True)
    
    # use_semantic_branch 参数
    use_semantic_branch_group = parser.add_mutually_exclusive_group()
    use_semantic_branch_group.add_argument('--use_semantic_branch', action='store_true', dest='use_semantic_branch',
                                            help='Use semantic segmentation auxiliary branch')
    use_semantic_branch_group.add_argument('--no-use_semantic_branch', action='store_false', dest='use_semantic_branch',
                                            help='Do NOT use semantic segmentation auxiliary branch')
    parser.set_defaults(use_semantic_branch=True)
    
    # 其他模型参数
    parser.add_argument('--num_semantic_classes', type=int, default=4,
                        help='Number of semantic classes')
    
    # use_semantic_attention 参数
    use_semantic_attention_group = parser.add_mutually_exclusive_group()
    use_semantic_attention_group.add_argument('--use_semantic_attention', action='store_true', dest='use_semantic_attention',
                                                help='Use semantic-aware attention in decoder')
    use_semantic_attention_group.add_argument('--no-use_semantic_attention', action='store_false', dest='use_semantic_attention',
                                                help='Do NOT use semantic-aware attention in decoder')
    parser.set_defaults(use_semantic_attention=True)
    
    # 可视化参数 - save_original
    save_original_group = parser.add_mutually_exclusive_group()
    save_original_group.add_argument('--save_original', action='store_true', dest='save_original',
                                      help='Save original grayscale image alongside colorized image')
    save_original_group.add_argument('--no-save_original', action='store_false', dest='save_original',
                                      help='Do NOT save original grayscale image')
    parser.set_defaults(save_original=True)
    
    # 可视化参数 - save_comparison
    save_comparison_group = parser.add_mutually_exclusive_group()
    save_comparison_group.add_argument('--save_comparison', action='store_true', dest='save_comparison',
                                        help='Save side-by-side comparison image')
    save_comparison_group.add_argument('--no-save_comparison', action='store_false', dest='save_comparison',
                                        help='Do NOT save side-by-side comparison image')
    parser.set_defaults(save_comparison=True)
    
    # 可视化参数 - save_semantic
    save_semantic_group = parser.add_mutually_exclusive_group()
    save_semantic_group.add_argument('--save_semantic', action='store_true', dest='save_semantic',
                                      help='Save semantic segmentation visualization')
    save_semantic_group.add_argument('--no-save_semantic', action='store_false', dest='save_semantic',
                                      help='Do NOT save semantic segmentation visualization')
    parser.set_defaults(save_semantic=True)
    
    # 可视化参数 - save_attention
    save_attention_group = parser.add_mutually_exclusive_group()
    save_attention_group.add_argument('--save_attention', action='store_true', dest='save_attention',
                                       help='Save attention map visualization')
    save_attention_group.add_argument('--no-save_attention', action='store_false', dest='save_attention',
                                       help='Do NOT save attention map visualization')
    parser.set_defaults(save_attention=True)
    
    # 批量处理参数
    parser.add_argument('--batch_size', type=int, default=1,
                        help='Batch size for inference (attention model uses batch_size=1 for simplicity)')
    
    return parser.parse_args()


def load_attention_generator(model_path, device, bilinear=True,
                              use_attention=True, use_semantic_branch=True,
                              num_semantic_classes=4, use_semantic_attention=True):
    """
    加载训练好的注意力引导生成器模型
    """
    # 创建模型
    generator = AttentionUNetGenerator(
        n_channels=1,
        n_classes=2,
        bilinear=bilinear,
        use_attention=use_attention,
        use_semantic_branch=use_semantic_branch,
        num_semantic_classes=num_semantic_classes,
        use_semantic_attention=use_semantic_attention
    ).to(device)
    
    # 加载检查点
    checkpoint = torch.load(model_path, map_location=device)
    
    # 加载模型权重
    if 'generator_state_dict' in checkpoint:
        generator.load_state_dict(checkpoint['generator_state_dict'])
    else:
        generator.load_state_dict(checkpoint)
    
    # 设置为评估模式
    generator.eval()
    
    print(f'Attention generator loaded from {model_path}')
    
    return generator


def visualize_attention_map(attention_map, output_path, title='Attention Map'):
    """
    可视化注意力图
    :param attention_map: 注意力图 [1, H, W] 或 [H, W]
    :param output_path: 输出路径
    :param title: 标题
    """
    import matplotlib.pyplot as plt
    
    # 转换为numpy
    if isinstance(attention_map, torch.Tensor):
        attention_map = attention_map.cpu().numpy()
    
    # 移除batch和channel维度
    if attention_map.ndim == 4:
        attention_map = attention_map[0, 0]  # 取第一个样本和第一个通道
    elif attention_map.ndim == 3:
        attention_map = attention_map[0]  # 取第一个样本
    
    # 创建图形
    fig, ax = plt.subplots(figsize=(8, 8))
    im = ax.imshow(attention_map, cmap='hot', vmin=0, vmax=1)
    ax.set_title(title, fontsize=14)
    ax.axis('off')
    
    # 添加颜色条
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    
    # 保存
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f'Attention map saved to {output_path}')


def create_comprehensive_visualization(original_gray, colorized, semantic_vis=None,
                                        attention_maps=None, output_path=None):
    """
    创建综合可视化图
    包含：原始灰度图、上色结果、语义分割、注意力图
    """
    import matplotlib.pyplot as plt
    
    # 确定子图数量
    n_cols = 2  # 原始 + 上色结果
    if semantic_vis is not None:
        n_cols += 1
    if attention_maps is not None and len(attention_maps) > 0:
        n_cols += 1  # 只显示最后一层的注意力图
    
    fig, axes = plt.subplots(1, n_cols, figsize=(5 * n_cols, 6))
    if n_cols == 1:
        axes = [axes]
    
    col_idx = 0
    
    # 原始灰度图
    axes[col_idx].imshow(original_gray, cmap='gray')
    axes[col_idx].set_title('Original (Grayscale)', fontsize=12)
    axes[col_idx].axis('off')
    col_idx += 1
    
    # 上色结果
    axes[col_idx].imshow(colorized)
    axes[col_idx].set_title('Colorized', fontsize=12)
    axes[col_idx].axis('off')
    col_idx += 1
    
    # 语义分割
    if semantic_vis is not None:
        axes[col_idx].imshow(semantic_vis)
        axes[col_idx].set_title('Semantic Segmentation', fontsize=12)
        axes[col_idx].axis('off')
        col_idx += 1
    
    # 注意力图（显示最后一层）
    if attention_maps is not None and len(attention_maps) > 0:
        # 获取最后一层的注意力图
        last_layer = sorted(attention_maps.keys())[-1]
        attn_map = attention_maps[last_layer]
        
        # 转换为numpy并调整维度
        if isinstance(attn_map, torch.Tensor):
            attn_map = attn_map.cpu().numpy()
        if attn_map.ndim == 4:
            attn_map = attn_map[0, 0]  # 取第一个样本和第一个通道
        
        im = axes[col_idx].imshow(attn_map, cmap='hot', vmin=0, vmax=1)
        axes[col_idx].set_title(f'Attention ({last_layer})', fontsize=12)
        axes[col_idx].axis('off')
        
        # 添加颜色条
        plt.colorbar(im, ax=axes[col_idx], fraction=0.046, pad=0.04)
        col_idx += 1
    
    plt.suptitle('Attention-Guided Colorization Results', fontsize=16, y=1.02)
    plt.tight_layout()
    
    if output_path is not None:
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f'Comprehensive visualization saved to {output_path}')
        plt.close()
    else:
        plt.show()


def colorize_single_image_attention(generator, image_path, output_dir, device,
                                     image_size=Config.IMAGE_SIZE,
                                     save_original=True, save_comparison=True,
                                     save_semantic=True, save_attention=True,
                                     use_semantic_branch=True, use_semantic_attention=True):
    """
    对单张图像进行上色（使用注意力模型）
    """
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    
    # 读取图像
    image = Image.open(image_path)
    filename = os.path.basename(image_path)
    name, ext = os.path.splitext(filename)
    
    # 保存原始灰度图
    original_gray_pil = None
    if save_original:
        if image.mode != 'L':
            original_gray_pil = image.convert('L')
        else:
            original_gray_pil = image
        
        original_output_path = os.path.join(output_dir, f'{name}_original.png')
        original_gray_pil.save(original_output_path)
        print(f'Original image saved to {original_output_path}')
    
    # 预处理图像
    # 转换为RGB（如果是灰度图）
    if image.mode != 'RGB':
        if image.mode == 'L':
            image = Image.merge('RGB', (image, image, image))
        else:
            image = image.convert('RGB')
    
    original_size = image.size
    image_resized = image.resize((image_size, image_size), Image.BILINEAR)
    
    # 预处理：转换为LAB，分离L通道
    l_tensor, _ = preprocess_image(image_resized, image_size)
    l_tensor = l_tensor.unsqueeze(0).to(device)  # 添加batch维度
    
    # 推理
    with torch.no_grad():
        results = generator(
            l_tensor,
            return_semantic=use_semantic_branch,
            return_attention=use_semantic_attention
        )
    
    fake_ab = results['output']
    semantic_probs = results.get('semantic_probs', None)
    attention_weights = results.get('attention_weights', None)
    
    # 后处理
    # 转换为numpy并反归一化
    l_channel = l_tensor.cpu().numpy().squeeze(0).transpose(1, 2, 0)
    ab_channels = fake_ab.cpu().numpy().squeeze(0).transpose(1, 2, 0)
    
    l_denorm = denormalize_l(l_channel)
    ab_denorm = denormalize_ab(ab_channels)
    
    # 组合为LAB并转换为RGB
    lab = combine_l_ab(l_denorm, ab_denorm)
    rgb = lab_to_rgb(lab)
    
    # 转换为PIL Image并调整回原始大小
    colorized_pil = Image.fromarray(rgb)
    colorized_pil = colorized_pil.resize(original_size, Image.BILINEAR)
    
    # 保存上色后的图像
    colorized_output_path = os.path.join(output_dir, f'{name}_colorized.png')
    colorized_pil.save(colorized_output_path)
    print(f'Colorized image saved to {colorized_output_path}')
    
    # 可视化语义分割结果
    semantic_vis = None
    if save_semantic and semantic_probs is not None:
        # 解码语义分割图
        semantic_vis_np = decode_semantic_map(semantic_probs)
        semantic_vis = Image.fromarray(semantic_vis_np[0])
        semantic_vis = semantic_vis.resize(original_size, Image.NEAREST)
        
        semantic_output_path = os.path.join(output_dir, f'{name}_semantic.png')
        semantic_vis.save(semantic_output_path)
        print(f'Semantic segmentation saved to {semantic_output_path}')
    
    # 可视化注意力图
    if save_attention and attention_weights is not None and len(attention_weights) > 0:
        for layer_name, attn_map in attention_weights.items():
            attention_output_path = os.path.join(output_dir, f'{name}_attention_{layer_name}.png')
            visualize_attention_map(
                attn_map,
                attention_output_path,
                title=f'Attention Map - {layer_name}'
            )
    
    # 保存对比图
    if save_comparison:
        # 准备原始灰度图的RGB版本
        if original_gray_pil is None:
            if image.mode != 'L':
                original_gray_pil = image.convert('L')
            else:
                original_gray_pil = image
        
        original_gray_rgb = original_gray_pil.convert('RGB')
        
        # 转换为numpy数组用于综合可视化
        original_gray_np = np.array(original_gray_rgb.resize((image_size, image_size), Image.BILINEAR))
        colorized_np = np.array(colorized_pil.resize((image_size, image_size), Image.BILINEAR))
        
        semantic_vis_np = None
        if semantic_vis is not None:
            semantic_vis_np = np.array(semantic_vis.resize((image_size, image_size), Image.NEAREST))
        
        # 创建综合可视化
        comparison_output_path = os.path.join(output_dir, f'{name}_comprehensive.png')
        create_comprehensive_visualization(
            original_gray_np,
            colorized_np,
            semantic_vis=semantic_vis_np,
            attention_maps=attention_weights,
            output_path=comparison_output_path
        )
    
    return {
        'colorized': colorized_pil,
        'semantic': semantic_vis,
        'attention': attention_weights
    }


def main(args):
    """
    主函数
    """
    # 设置设备
    device = Config.DEVICE
    print(f'Using device: {device}')
    
    # 加载模型
    print('Loading attention-guided colorization model...')
    generator = load_attention_generator(
        model_path=args.model_path,
        device=device,
        bilinear=args.bilinear,
        use_attention=args.use_attention,
        use_semantic_branch=args.use_semantic_branch,
        num_semantic_classes=args.num_semantic_classes,
        use_semantic_attention=args.use_semantic_attention
    )
    
    # 创建输出目录
    os.makedirs(args.output_dir, exist_ok=True)
    
    # 判断是单张图像还是目录
    if os.path.isfile(args.input):
        # 单张图像
        print(f'Processing single image: {args.input}')
        
        colorize_single_image_attention(
            generator=generator,
            image_path=args.input,
            output_dir=args.output_dir,
            device=device,
            image_size=args.image_size,
            save_original=args.save_original,
            save_comparison=args.save_comparison,
            save_semantic=args.save_semantic,
            save_attention=args.save_attention,
            use_semantic_branch=args.use_semantic_branch,
            use_semantic_attention=args.use_semantic_attention
        )
    
    elif os.path.isdir(args.input):
        # 目录（批量处理）
        print(f'Processing images in directory: {args.input}')
        
        # 获取所有图像文件
        supported_extensions = ('.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff')
        image_files = [f for f in os.listdir(args.input) 
                      if f.lower().endswith(supported_extensions)]
        
        print(f'Found {len(image_files)} images to process')
        
        for i, filename in enumerate(image_files):
            image_path = os.path.join(args.input, filename)
            print(f'[{i+1}/{len(image_files)}] Processing: {filename}')
            
            try:
                colorize_single_image_attention(
                    generator=generator,
                    image_path=image_path,
                    output_dir=args.output_dir,
                    device=device,
                    image_size=args.image_size,
                    save_original=args.save_original,
                    save_comparison=args.save_comparison,
                    save_semantic=args.save_semantic,
                    save_attention=args.save_attention,
                    use_semantic_branch=args.use_semantic_branch,
                    use_semantic_attention=args.use_semantic_attention
                )
            except Exception as e:
                print(f'Error processing {filename}: {e}')
                continue
        
        print(f'Batch processing completed. Results saved to {args.output_dir}')
    
    else:
        print(f'Error: Input path does not exist: {args.input}')
        return
    
    print('Attention-guided colorization inference completed!')


if __name__ == '__main__':
    args = parse_args()
    main(args)
