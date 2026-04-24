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


def validate_model_architecture(checkpoint_arch, provided_params, model_path):
    """
    校验模型架构参数是否匹配
    :param checkpoint_arch: 检查点中保存的架构参数
    :param provided_params: 用户提供的参数
    :param model_path: 模型路径（用于错误信息）
    :return: (是否匹配, 不匹配的参数列表)
    """
    mismatches = []
    
    # 检查 bilinear
    if 'bilinear' in checkpoint_arch and 'bilinear' in provided_params:
        if checkpoint_arch['bilinear'] != provided_params['bilinear']:
            mismatches.append({
                'param': 'bilinear',
                'checkpoint': checkpoint_arch['bilinear'],
                'provided': provided_params['bilinear']
            })
    
    # 检查 use_attention
    if 'use_attention' in checkpoint_arch and 'use_attention' in provided_params:
        if checkpoint_arch['use_attention'] != provided_params['use_attention']:
            mismatches.append({
                'param': 'use_attention',
                'checkpoint': checkpoint_arch['use_attention'],
                'provided': provided_params['use_attention']
            })
    
    # 检查 use_semantic_branch
    if 'use_semantic_branch' in checkpoint_arch and 'use_semantic_branch' in provided_params:
        if checkpoint_arch['use_semantic_branch'] != provided_params['use_semantic_branch']:
            mismatches.append({
                'param': 'use_semantic_branch',
                'checkpoint': checkpoint_arch['use_semantic_branch'],
                'provided': provided_params['use_semantic_branch']
            })
    
    # 检查 num_semantic_classes
    if 'num_semantic_classes' in checkpoint_arch and 'num_semantic_classes' in provided_params:
        if checkpoint_arch['num_semantic_classes'] != provided_params['num_semantic_classes']:
            mismatches.append({
                'param': 'num_semantic_classes',
                'checkpoint': checkpoint_arch['num_semantic_classes'],
                'provided': provided_params['num_semantic_classes']
            })
    
    # 检查 use_semantic_attention
    if 'use_semantic_attention' in checkpoint_arch and 'use_semantic_attention' in provided_params:
        if checkpoint_arch['use_semantic_attention'] != provided_params['use_semantic_attention']:
            mismatches.append({
                'param': 'use_semantic_attention',
                'checkpoint': checkpoint_arch['use_semantic_attention'],
                'provided': provided_params['use_semantic_attention']
            })
    
    return len(mismatches) == 0, mismatches


def load_attention_generator(model_path, device, bilinear=True,
                              use_attention=True, use_semantic_branch=True,
                              num_semantic_classes=4, use_semantic_attention=True,
                              strict_arch_check=True):
    """
    加载训练好的注意力引导生成器模型
    同时进行架构参数校验，确保模型架构匹配
    
    :param model_path: 模型检查点路径
    :param device: 计算设备
    :param bilinear: 是否使用双线性插值
    :param use_attention: 是否使用注意力模块
    :param use_semantic_branch: 是否使用语义分割辅助分支
    :param num_semantic_classes: 语义类别数量
    :param use_semantic_attention: 是否使用语义感知注意力
    :param strict_arch_check: 是否严格检查架构参数（如果不匹配则抛出异常）
    :return: 加载好的模型
    """
    # 首先加载检查点，读取架构参数
    checkpoint = torch.load(model_path, map_location=device)
    
    # 提取检查点中的架构参数（如果有）
    checkpoint_arch = None
    if 'model_arch_params' in checkpoint:
        checkpoint_arch = checkpoint['model_arch_params']
        print(f'Checkpoint model architecture: {checkpoint_arch}')
        
        # 检查模型类型
        if 'model_type' in checkpoint_arch:
            if checkpoint_arch['model_type'] != 'AttentionUNetGenerator':
                raise ValueError(
                    f"Model type mismatch! "
                    f"Checkpoint contains '{checkpoint_arch['model_type']}', "
                    f"but expected 'AttentionUNetGenerator'. "
                    f"Please use the correct inference script for this model type."
                )
    else:
        print(f'Warning: Checkpoint {model_path} does not contain architecture parameters.')
        print('This may be an older checkpoint. Architecture parameters cannot be verified.')
    
    # 收集用户提供的参数
    provided_params = {
        'bilinear': bilinear,
        'use_attention': use_attention,
        'use_semantic_branch': use_semantic_branch,
        'num_semantic_classes': num_semantic_classes,
        'use_semantic_attention': use_semantic_attention
    }
    
    print(f'Provided architecture parameters: {provided_params}')
    
    # 校验架构参数（如果检查点有架构参数）
    if checkpoint_arch is not None:
        is_match, mismatches = validate_model_architecture(
            checkpoint_arch, provided_params, model_path
        )
        
        if not is_match:
            error_msg = f"\n{'='*80}\n"
            error_msg += "ERROR: Architecture parameters mismatch between checkpoint and provided arguments!\n"
            error_msg += f"{'='*80}\n\n"
            error_msg += "Mismatched parameters:\n"
            
            for mismatch in mismatches:
                error_msg += f"  - {mismatch['param']}:\n"
                error_msg += f"      Checkpoint value: {mismatch['checkpoint']}\n"
                error_msg += f"      Provided value:   {mismatch['provided']}\n"
            
            error_msg += "\n"
            error_msg += "This will cause the model to load weights into the wrong architecture,\n"
            error_msg += "resulting in incorrect outputs or even crashes.\n\n"
            error_msg += "Solutions:\n"
            error_msg += "  1. Use the same architecture parameters as when training the model\n"
            error_msg += "  2. Or simply omit these arguments - they will be automatically\n"
            error_msg += "     read from the checkpoint (for checkpoints saved with arch params)\n"
            error_msg += f"\n{'='*80}\n"
            
            if strict_arch_check:
                raise ValueError(error_msg)
            else:
                print(f'Warning: {error_msg}')
                print('Proceeding with provided parameters (not recommended)...')
    
    # 如果检查点有架构参数，优先使用检查点中的参数（用户没有显式指定的话）
    # 这里我们假设用户如果显式指定了参数，就使用用户的参数
    # 但实际上更好的做法是：如果检查点有架构参数，直接使用检查点的参数
    # 这样用户就不需要手动指定这些参数了
    
    # 实际上，更好的做法是：如果检查点有架构参数，直接使用检查点的参数
    # 这样用户就不需要手动指定这些参数了
    if checkpoint_arch is not None:
        print('\nUsing architecture parameters from checkpoint:')
        print(f'  - bilinear: {checkpoint_arch["bilinear"]}')
        print(f'  - use_attention: {checkpoint_arch["use_attention"]}')
        print(f'  - use_semantic_branch: {checkpoint_arch["use_semantic_branch"]}')
        print(f'  - num_semantic_classes: {checkpoint_arch["num_semantic_classes"]}')
        print(f'  - use_semantic_attention: {checkpoint_arch["use_semantic_attention"]}')
        
        # 使用检查点中的参数
        bilinear = checkpoint_arch['bilinear']
        use_attention = checkpoint_arch['use_attention']
        use_semantic_branch = checkpoint_arch['use_semantic_branch']
        num_semantic_classes = checkpoint_arch['num_semantic_classes']
        use_semantic_attention = checkpoint_arch['use_semantic_attention']
    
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
    
    # 加载模型权重
    if 'generator_state_dict' in checkpoint:
        # 严格加载，确保权重参数匹配
        generator.load_state_dict(checkpoint['generator_state_dict'], strict=True)
    else:
        # 旧格式检查点，直接加载
        generator.load_state_dict(checkpoint, strict=True)
    
    # 设置为评估模式
    generator.eval()
    
    print(f'\nAttention generator successfully loaded from {model_path}')
    print(f'  - Model architecture parameters match: {checkpoint_arch is not None}')
    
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
