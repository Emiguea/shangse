import argparse
import os

import numpy as np
import torch
from PIL import Image

from config.config import Config
from models.generator import UNetGenerator
from utils.data_loader import get_inference_loader
from utils.utils import (combine_l_ab, denormalize_ab, denormalize_l,
                          lab_to_rgb, preprocess_image)


def parse_args():
    """
    解析命令行参数
    """
    parser = argparse.ArgumentParser(description='Colorize Black and White Images')
    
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
    
    # 批量处理参数
    parser.add_argument('--batch_size', type=int, default=Config.BATCH_SIZE,
                        help='Batch size for inference')
    parser.add_argument('--num_workers', type=int, default=0,  # 推理时通常使用0个worker
                        help='Number of workers for data loading')
    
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
    
    return parser.parse_args()


def validate_unet_architecture(checkpoint_arch, provided_params, model_path):
    """
    校验 UNetGenerator 模型架构参数是否匹配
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
    
    return len(mismatches) == 0, mismatches


def load_generator(model_path, device, bilinear=True, strict_arch_check=True):
    """
    加载训练好的生成器模型
    同时进行架构参数校验，确保模型架构匹配
    
    :param model_path: 模型检查点路径
    :param device: 计算设备
    :param bilinear: 是否使用双线性插值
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
            if checkpoint_arch['model_type'] not in ['UNetGenerator', 'AttentionUNetGenerator']:
                raise ValueError(
                    f"Model type mismatch! "
                    f"Checkpoint contains '{checkpoint_arch['model_type']}', "
                    f"but expected 'UNetGenerator'. "
                    f"Please use the correct inference script for this model type."
                )
            elif checkpoint_arch['model_type'] == 'AttentionUNetGenerator':
                print(f'\nWarning: This is an AttentionUNetGenerator checkpoint.')
                print(f'Consider using inference_attention.py for full functionality.')
    else:
        print(f'Warning: Checkpoint {model_path} does not contain architecture parameters.')
        print('This may be an older checkpoint. Architecture parameters cannot be verified.')
    
    # 收集用户提供的参数
    provided_params = {
        'bilinear': bilinear,
    }
    
    print(f'Provided architecture parameters: {provided_params}')
    
    # 校验架构参数（如果检查点有架构参数）
    if checkpoint_arch is not None:
        is_match, mismatches = validate_unet_architecture(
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
    
    # 如果检查点有架构参数，优先使用检查点中的参数
    if checkpoint_arch is not None:
        print('\nUsing architecture parameters from checkpoint:')
        print(f'  - bilinear: {checkpoint_arch["bilinear"]}')
        
        # 使用检查点中的参数
        bilinear = checkpoint_arch['bilinear']
    
    # 创建模型
    generator = UNetGenerator(
        n_channels=1,
        n_classes=2,
        bilinear=bilinear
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
    
    print(f'\nModel successfully loaded from {model_path}')
    print(f'  - Model architecture parameters match: {checkpoint_arch is not None}')
    
    return generator


def colorize_single_image(generator, image_path, output_path, device, 
                          image_size=Config.IMAGE_SIZE, save_original=True, 
                          save_comparison=True):
    """
    对单张图像进行上色
    """
    # 读取图像
    image = Image.open(image_path)
    
    # 保存原始图像（如果需要）
    if save_original:
        original_filename = os.path.splitext(os.path.basename(image_path))[0]
        original_output_path = os.path.join(
            os.path.dirname(output_path),
            f'{original_filename}_original.png'
        )
        # 如果是彩色图，转换为灰度图保存
        if image.mode != 'L':
            grayscale = image.convert('L')
            grayscale.save(original_output_path)
        else:
            image.save(original_output_path)
    
    # 预处理图像
    # 转换为灰度图（如果是彩色图）
    if image.mode != 'L':
        image = image.convert('L')
        image = Image.merge('RGB', (image, image, image))
    
    # 调整大小
    original_size = image.size
    image_resized = image.resize((image_size, image_size), Image.BILINEAR)
    
    # 预处理：转换为LAB，分离L通道
    l_tensor, _ = preprocess_image(image_resized, image_size)
    l_tensor = l_tensor.unsqueeze(0).to(device)  # 添加batch维度
    
    # 推理
    with torch.no_grad():
        fake_ab = generator(l_tensor)
    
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
    colorized_image = Image.fromarray(rgb)
    colorized_image = colorized_image.resize(original_size, Image.BILINEAR)
    
    # 保存上色后的图像
    colorized_image.save(output_path)
    print(f'Colorized image saved to {output_path}')
    
    # 保存对比图（如果需要）
    if save_comparison:
        # 创建对比图
        # 左侧是原始灰度图，右侧是上色后的图
        if image.mode == 'RGB':
            # 原始是彩色图，转换为灰度图
            original_gray = image.convert('L')
            original_gray = original_gray.convert('RGB')  # 转换为3通道以便拼接
        else:
            # 原始是灰度图
            original_gray = image.convert('RGB')
        
        # 调整大小以便拼接
        original_gray_resized = original_gray.resize((image_size, image_size), Image.BILINEAR)
        colorized_resized = colorized_image.resize((image_size, image_size), Image.BILINEAR)
        
        # 创建拼接图
        comparison_width = image_size * 2
        comparison_height = image_size
        comparison_image = Image.new('RGB', (comparison_width, comparison_height))
        
        comparison_image.paste(original_gray_resized, (0, 0))
        comparison_image.paste(colorized_resized, (image_size, 0))
        
        # 保存对比图
        comparison_filename = os.path.splitext(os.path.basename(output_path))[0]
        comparison_output_path = os.path.join(
            os.path.dirname(output_path),
            f'{comparison_filename}_comparison.png'
        )
        comparison_image.save(comparison_output_path)
        print(f'Comparison image saved to {comparison_output_path}')
    
    return colorized_image


def colorize_batch(generator, input_dir, output_dir, device, 
                   image_size=Config.IMAGE_SIZE, batch_size=Config.BATCH_SIZE,
                   num_workers=0, save_original=True, save_comparison=True):
    """
    批量对图像进行上色
    """
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    
    # 创建数据加载器
    data_loader = get_inference_loader(
        root_dir=input_dir,
        batch_size=batch_size,
        image_size=image_size,
        num_workers=num_workers
    )
    
    print(f'Processing {len(data_loader.dataset)} images...')
    
    # 处理每个批次
    for batch_idx, batch in enumerate(data_loader):
        l_tensors = batch['L'].to(device)
        image_paths = batch['path']
        
        # 推理
        with torch.no_grad():
            fake_abs = generator(l_tensors)
        
        # 处理每个图像
        for i in range(len(image_paths)):
            image_path = image_paths[i]
            l_tensor = l_tensors[i]
            fake_ab = fake_abs[i]
            
            # 获取输出路径
            filename = os.path.basename(image_path)
            name, ext = os.path.splitext(filename)
            output_filename = f'{name}_colorized.png'
            output_path = os.path.join(output_dir, output_filename)
            
            # 后处理
            l_channel = l_tensor.cpu().numpy().transpose(1, 2, 0)
            ab_channels = fake_ab.cpu().numpy().transpose(1, 2, 0)
            
            l_denorm = denormalize_l(l_channel)
            ab_denorm = denormalize_ab(ab_channels)
            
            lab = combine_l_ab(l_denorm, ab_denorm)
            rgb = lab_to_rgb(lab)
            
            # 保存图像
            colorized_image = Image.fromarray(rgb)
            
            # 保存原始大小的图像
            # 读取原始图像以获取大小
            original_image = Image.open(image_path)
            original_size = original_image.size
            colorized_image = colorized_image.resize(original_size, Image.BILINEAR)
            colorized_image.save(output_path)
            
            print(f'[{batch_idx * batch_size + i + 1}/{len(data_loader.dataset)}] '
                  f'Processed: {filename} -> {output_filename}')
            
            # 保存原始图像（如果需要）
            if save_original:
                original_output_path = os.path.join(output_dir, f'{name}_original.png')
                if original_image.mode != 'L':
                    grayscale = original_image.convert('L')
                    grayscale.save(original_output_path)
                else:
                    original_image.save(original_output_path)
            
            # 保存对比图（如果需要）
            if save_comparison:
                # 创建对比图
                if original_image.mode == 'RGB':
                    original_gray = original_image.convert('L').convert('RGB')
                else:
                    original_gray = original_image.convert('RGB')
                
                # 调整大小以便拼接
                display_size = (256, 256)
                original_gray_resized = original_gray.resize(display_size, Image.BILINEAR)
                colorized_resized = colorized_image.resize(display_size, Image.BILINEAR)
                
                # 创建拼接图
                comparison_width = display_size[0] * 2
                comparison_height = display_size[1]
                comparison_image = Image.new('RGB', (comparison_width, comparison_height))
                
                comparison_image.paste(original_gray_resized, (0, 0))
                comparison_image.paste(colorized_resized, (display_size[0], 0))
                
                # 保存对比图
                comparison_output_path = os.path.join(output_dir, f'{name}_comparison.png')
                comparison_image.save(comparison_output_path)
    
    print(f'Batch processing completed. Results saved to {output_dir}')


def main(args):
    """
    主函数
    """
    # 设置设备
    device = Config.DEVICE
    print(f'Using device: {device}')
    
    # 加载模型
    print('Loading model...')
    generator = load_generator(
        model_path=args.model_path,
        device=device,
        bilinear=args.bilinear
    )
    
    # 创建输出目录
    os.makedirs(args.output_dir, exist_ok=True)
    
    # 判断是单张图像还是目录
    if os.path.isfile(args.input):
        # 单张图像
        print(f'Processing single image: {args.input}')
        
        # 生成输出路径
        filename = os.path.basename(args.input)
        name, ext = os.path.splitext(filename)
        output_filename = f'{name}_colorized.png'
        output_path = os.path.join(args.output_dir, output_filename)
        
        # 上色
        colorize_single_image(
            generator=generator,
            image_path=args.input,
            output_path=output_path,
            device=device,
            image_size=args.image_size,
            save_original=args.save_original,
            save_comparison=args.save_comparison
        )
    
    elif os.path.isdir(args.input):
        # 目录（批量处理）
        print(f'Processing images in directory: {args.input}')
        
        colorize_batch(
            generator=generator,
            input_dir=args.input,
            output_dir=args.output_dir,
            device=device,
            image_size=args.image_size,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            save_original=args.save_original,
            save_comparison=args.save_comparison
        )
    
    else:
        print(f'Error: Input path does not exist: {args.input}')
        return
    
    print('Inference completed!')


if __name__ == '__main__':
    args = parse_args()
    main(args)
