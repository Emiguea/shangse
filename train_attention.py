import argparse
import os
import time

import torch
import torch.nn as nn
from torch.utils.tensorboard import SummaryWriter

from config.config import Config
from models.attention import decode_semantic_map
from models.attention_generator import AttentionUNetGenerator
from models.discriminator import PatchDiscriminator
from utils.data_loader import get_data_loader
from utils.losses import AttentionColorizationLoss
from utils.utils import combine_l_ab, denormalize_ab, denormalize_l, lab_to_rgb


def parse_args():
    """
    解析命令行参数
    """
    parser = argparse.ArgumentParser(description='Train Attention-Guided Colorization GAN')
    
    # 数据参数
    parser.add_argument('--train_dir', type=str, default=Config.TRAIN_DIR,
                        help='Training data directory')
    parser.add_argument('--val_dir', type=str, default=Config.VAL_DIR,
                        help='Validation data directory')
    parser.add_argument('--image_size', type=int, default=Config.IMAGE_SIZE,
                        help='Image size')
    parser.add_argument('--batch_size', type=int, default=Config.BATCH_SIZE,
                        help='Batch size')
    parser.add_argument('--num_workers', type=int, default=Config.NUM_WORKERS,
                        help='Number of workers for data loading')
    
    # 模型参数 - bilinear
    bilinear_group = parser.add_mutually_exclusive_group()
    bilinear_group.add_argument('--bilinear', action='store_true', dest='bilinear',
                                 help='Use bilinear upsampling in generator')
    bilinear_group.add_argument('--no-bilinear', action='store_false', dest='bilinear',
                                 help='Do NOT use bilinear upsampling (use transposed conv instead)')
    parser.set_defaults(bilinear=True)
    
    # 模型参数 - use_attention
    use_attention_group = parser.add_mutually_exclusive_group()
    use_attention_group.add_argument('--use_attention', action='store_true', dest='use_attention',
                                      help='Use CBAM attention modules')
    use_attention_group.add_argument('--no-use_attention', action='store_false', dest='use_attention',
                                      help='Do NOT use CBAM attention modules')
    parser.set_defaults(use_attention=True)
    
    # 模型参数 - use_semantic_branch
    use_semantic_branch_group = parser.add_mutually_exclusive_group()
    use_semantic_branch_group.add_argument('--use_semantic_branch', action='store_true', dest='use_semantic_branch',
                                            help='Use semantic segmentation auxiliary branch')
    use_semantic_branch_group.add_argument('--no-use_semantic_branch', action='store_false', dest='use_semantic_branch',
                                            help='Do NOT use semantic segmentation auxiliary branch')
    parser.set_defaults(use_semantic_branch=True)
    
    # 模型参数 - 其他
    parser.add_argument('--num_semantic_classes', type=int, default=4,
                        help='Number of semantic classes')
    
    # 模型参数 - use_semantic_attention
    use_semantic_attention_group = parser.add_mutually_exclusive_group()
    use_semantic_attention_group.add_argument('--use_semantic_attention', action='store_true', dest='use_semantic_attention',
                                                help='Use semantic-aware attention in decoder')
    use_semantic_attention_group.add_argument('--no-use_semantic_attention', action='store_false', dest='use_semantic_attention',
                                                help='Do NOT use semantic-aware attention in decoder')
    parser.set_defaults(use_semantic_attention=True)
    
    # 训练参数
    parser.add_argument('--num_epochs', type=int, default=Config.NUM_EPOCHS,
                        help='Number of training epochs')
    parser.add_argument('--lr', type=float, default=Config.LEARNING_RATE,
                        help='Learning rate')
    parser.add_argument('--beta1', type=float, default=Config.BETA1,
                        help='Beta1 for Adam optimizer')
    parser.add_argument('--beta2', type=float, default=Config.BETA2,
                        help='Beta2 for Adam optimizer')
    
    # 损失函数参数
    parser.add_argument('--lambda_l1', type=float, default=Config.LAMBDA_L1,
                        help='Weight for L1 loss / semantic color loss')
    parser.add_argument('--lambda_perceptual', type=float, default=Config.LAMBDA_PERCEPTUAL,
                        help='Weight for perceptual loss')
    parser.add_argument('--lambda_adversarial', type=float, default=Config.LAMBDA_ADVERSARIAL,
                        help='Weight for adversarial loss')
    parser.add_argument('--lambda_semantic', type=float, default=10.0,
                        help='Weight for semantic segmentation loss')
    parser.add_argument('--lambda_attention', type=float, default=1.0,
                        help='Weight for attention consistency loss')
    
    # 语义分割相关
    parser.add_argument('--use_semantic_labels', action='store_true', default=False,
                        help='Use external semantic labels for training')
    parser.add_argument('--semantic_label_dir', type=str, default=None,
                        help='Directory containing semantic label images')
    
    # use_attention_loss 参数
    use_attention_loss_group = parser.add_mutually_exclusive_group()
    use_attention_loss_group.add_argument('--use_attention_loss', action='store_true', dest='use_attention_loss',
                                           help='Use attention consistency loss')
    use_attention_loss_group.add_argument('--no-use_attention_loss', action='store_false', dest='use_attention_loss',
                                           help='Do NOT use attention consistency loss')
    parser.set_defaults(use_attention_loss=True)
    
    # 保存和验证参数
    parser.add_argument('--save_freq', type=int, default=Config.SAVE_FREQ,
                        help='Frequency of saving model checkpoints')
    parser.add_argument('--val_freq', type=int, default=Config.VAL_FREQ,
                        help='Frequency of validation')
    
    # 其他参数
    parser.add_argument('--resume', type=str, default=None,
                        help='Path to checkpoint to resume from')
    parser.add_argument('--experiment_name', type=str, default='attention_colorization',
                        help='Name of the experiment for logging')
    
    return parser.parse_args()


def train_epoch(generator, discriminator, criterion, optimizer_g, optimizer_d, 
                data_loader, device, epoch, writer=None, 
                use_semantic_labels=False, use_attention_loss=True):
    """
    训练一个epoch
    """
    generator.train()
    discriminator.train()
    
    epoch_loss_g = 0.0
    epoch_loss_d = 0.0
    num_batches = len(data_loader)
    
    start_time = time.time()
    
    for batch_idx, batch in enumerate(data_loader):
        # 获取数据
        l_channel = batch['L'].to(device)
        real_ab = batch['AB'].to(device)
        image_paths = batch['path']
        
        batch_size = l_channel.size(0)
        
        # 生成器前向传播
        results = generator(
            l_channel, 
            return_semantic=True, 
            return_attention=use_attention_loss
        )
        fake_ab = results['output']
        
        # 准备完整的图像用于感知损失
        # 首先反归一化
        l_denorm = denormalize_l(l_channel.cpu().numpy())
        real_ab_denorm = denormalize_ab(real_ab.cpu().numpy())
        fake_ab_denorm = denormalize_ab(fake_ab.detach().cpu().numpy())
        
        # 组合为LAB并转换为RGB
        real_rgb_list = []
        fake_rgb_list = []
        
        for i in range(batch_size):
            real_lab = combine_l_ab(l_denorm[i].transpose(1, 2, 0), 
                                    real_ab_denorm[i].transpose(1, 2, 0))
            fake_lab = combine_l_ab(l_denorm[i].transpose(1, 2, 0), 
                                    fake_ab_denorm[i].transpose(1, 2, 0))
            
            real_rgb = lab_to_rgb(real_lab)
            fake_rgb = lab_to_rgb(fake_lab)
            
            # 转换为tensor并归一化到[-1, 1]
            real_rgb_tensor = torch.from_numpy(real_rgb.transpose(2, 0, 1)).float().to(device) / 127.5 - 1.0
            fake_rgb_tensor = torch.from_numpy(fake_rgb.transpose(2, 0, 1)).float().to(device) / 127.5 - 1.0
            
            real_rgb_list.append(real_rgb_tensor.unsqueeze(0))
            fake_rgb_list.append(fake_rgb_tensor.unsqueeze(0))
        
        real_image = torch.cat(real_rgb_list, dim=0)
        fake_image = torch.cat(fake_rgb_list, dim=0)
        
        # ---------------------
        #  训练判别器
        # ---------------------
        optimizer_d.zero_grad()
        
        loss_d, loss_components_d = criterion.compute_discriminator_loss(
            fake_ab.detach(), real_ab, l_channel, discriminator
        )
        
        loss_d.backward()
        optimizer_d.step()
        
        # ---------------------
        #  训练生成器
        # ---------------------
        optimizer_g.zero_grad()
        
        # 语义目标（如果有外部标签则使用，否则为None）
        semantic_target = None
        
        loss_g, loss_components_g = criterion.compute_generator_loss(
            results, real_ab, l_channel, discriminator, 
            fake_image, real_image,
            semantic_target=semantic_target,
            use_attention_loss=use_attention_loss
        )
        
        loss_g.backward()
        optimizer_g.step()
        
        # 累积损失
        epoch_loss_g += loss_g.item()
        epoch_loss_d += loss_d.item()
        
        # 打印进度
        if (batch_idx + 1) % 10 == 0:
            elapsed = time.time() - start_time
            
            # 构建损失信息字符串
            loss_info = f'Loss G: {loss_g.item():.4f}, Loss D: {loss_d.item():.4f}'
            
            # 添加语义相关损失信息
            if 'semantic_color' in loss_components_g:
                sc_loss = loss_components_g['semantic_color']['total']
                loss_info += f', Semantic Color Loss: {sc_loss:.4f}'
            
            if 'semantic_segmentation' in loss_components_g:
                ss_loss = loss_components_g['semantic_segmentation']['total']
                loss_info += f', Semantic Seg Loss: {ss_loss:.4f}'
            
            print(f'Epoch [{epoch+1}/{args.num_epochs}], '
                  f'Step [{batch_idx+1}/{num_batches}], '
                  f'{loss_info}, '
                  f'Time: {elapsed:.2f}s')
            
            # 记录到TensorBoard
            if writer is not None:
                global_step = epoch * num_batches + batch_idx
                writer.add_scalar('Train/Loss_G', loss_g.item(), global_step)
                writer.add_scalar('Train/Loss_D', loss_d.item(), global_step)
                
                # 记录详细的损失组件
                if 'semantic_color' in loss_components_g:
                    writer.add_scalar('Train/Semantic_Color_Loss', 
                                      loss_components_g['semantic_color']['total'], global_step)
                
                if 'perceptual' in loss_components_g:
                    writer.add_scalar('Train/Perceptual_Loss', 
                                      loss_components_g['perceptual'], global_step)
                
                if 'adversarial' in loss_components_g:
                    writer.add_scalar('Train/Adversarial_Loss', 
                                      loss_components_g['adversarial'], global_step)
                
                # 可视化语义分割结果（如果有）
                if 'semantic_probs' in results and batch_idx % 50 == 0:
                    semantic_probs = results['semantic_probs']
                    # 取第一个样本可视化
                    semantic_vis = decode_semantic_map(semantic_probs[0:1])
                    # 转换为tensorboard可用的格式
                    semantic_vis = torch.from_numpy(semantic_vis[0]).permute(2, 0, 1).float() / 255.0
                    writer.add_image('Train/Semantic_Segmentation', semantic_vis, global_step)
    
    # 计算平均损失
    avg_loss_g = epoch_loss_g / num_batches
    avg_loss_d = epoch_loss_d / num_batches
    
    print(f'Epoch [{epoch+1}/{args.num_epochs}] completed. '
          f'Avg Loss G: {avg_loss_g:.4f}, '
          f'Avg Loss D: {avg_loss_d:.4f}')
    
    return avg_loss_g, avg_loss_d


def validate(generator, discriminator, criterion, data_loader, device, epoch, writer=None,
             use_semantic_labels=False, use_attention_loss=True):
    """
    验证模型
    """
    generator.eval()
    discriminator.eval()
    
    val_loss_g = 0.0
    val_loss_d = 0.0
    num_batches = len(data_loader)
    
    with torch.no_grad():
        for batch_idx, batch in enumerate(data_loader):
            # 获取数据
            l_channel = batch['L'].to(device)
            real_ab = batch['AB'].to(device)
            
            batch_size = l_channel.size(0)
            
            # 生成器前向传播
            results = generator(
                l_channel, 
                return_semantic=True, 
                return_attention=use_attention_loss
            )
            fake_ab = results['output']
            
            # 准备完整的图像用于感知损失
            l_denorm = denormalize_l(l_channel.cpu().numpy())
            real_ab_denorm = denormalize_ab(real_ab.cpu().numpy())
            fake_ab_denorm = denormalize_ab(fake_ab.cpu().numpy())
            
            real_rgb_list = []
            fake_rgb_list = []
            
            for i in range(batch_size):
                real_lab = combine_l_ab(l_denorm[i].transpose(1, 2, 0), 
                                        real_ab_denorm[i].transpose(1, 2, 0))
                fake_lab = combine_l_ab(l_denorm[i].transpose(1, 2, 0), 
                                        fake_ab_denorm[i].transpose(1, 2, 0))
                
                real_rgb = lab_to_rgb(real_lab)
                fake_rgb = lab_to_rgb(fake_lab)
                
                real_rgb_tensor = torch.from_numpy(real_rgb.transpose(2, 0, 1)).float().to(device) / 127.5 - 1.0
                fake_rgb_tensor = torch.from_numpy(fake_rgb.transpose(2, 0, 1)).float().to(device) / 127.5 - 1.0
                
                real_rgb_list.append(real_rgb_tensor.unsqueeze(0))
                fake_rgb_list.append(fake_rgb_tensor.unsqueeze(0))
            
            real_image = torch.cat(real_rgb_list, dim=0)
            fake_image = torch.cat(fake_rgb_list, dim=0)
            
            # 计算损失
            loss_d, _ = criterion.compute_discriminator_loss(
                fake_ab, real_ab, l_channel, discriminator
            )
            
            semantic_target = None
            loss_g, _ = criterion.compute_generator_loss(
                results, real_ab, l_channel, discriminator, 
                fake_image, real_image,
                semantic_target=semantic_target,
                use_attention_loss=use_attention_loss
            )
            
            val_loss_g += loss_g.item()
            val_loss_d += loss_d.item()
    
    # 计算平均损失
    avg_val_loss_g = val_loss_g / num_batches
    avg_val_loss_d = val_loss_d / num_batches
    
    print(f'Validation Epoch [{epoch+1}/{args.num_epochs}]. '
          f'Avg Val Loss G: {avg_val_loss_g:.4f}, '
          f'Avg Val Loss D: {avg_val_loss_d:.4f}')
    
    # 记录到TensorBoard
    if writer is not None:
        writer.add_scalar('Validation/Loss_G', avg_val_loss_g, epoch)
        writer.add_scalar('Validation/Loss_D', avg_val_loss_d, epoch)
    
    return avg_val_loss_g, avg_val_loss_d


def save_checkpoint(generator, discriminator, optimizer_g, optimizer_d, epoch, loss, filepath,
                    bilinear=True, use_attention=True, use_semantic_branch=True,
                    num_semantic_classes=4, use_semantic_attention=True):
    """
    保存模型检查点
    同时保存模型的架构参数，用于加载时的校验
    """
    # 收集模型架构参数
    model_arch_params = {
        'model_type': 'AttentionUNetGenerator',
        'n_channels': generator.n_channels,
        'n_classes': generator.n_classes,
        'bilinear': bilinear,
        'use_attention': use_attention,
        'use_semantic_branch': use_semantic_branch,
        'num_semantic_classes': num_semantic_classes,
        'use_semantic_attention': use_semantic_attention,
    }
    
    checkpoint = {
        'epoch': epoch,
        'generator_state_dict': generator.state_dict(),
        'discriminator_state_dict': discriminator.state_dict(),
        'optimizer_g_state_dict': optimizer_g.state_dict(),
        'optimizer_d_state_dict': optimizer_d.state_dict(),
        'loss': loss,
        'model_arch_params': model_arch_params,
        'timestamp': time.strftime('%Y-%m-%d %H:%M:%S')
    }
    
    torch.save(checkpoint, filepath)
    print(f'Checkpoint saved to {filepath}')
    print(f'  - Model architecture: {model_arch_params}')


def load_checkpoint(filepath, generator, discriminator, optimizer_g, optimizer_d, device):
    """
    加载模型检查点
    """
    checkpoint = torch.load(filepath, map_location=device)
    
    generator.load_state_dict(checkpoint['generator_state_dict'])
    discriminator.load_state_dict(checkpoint['discriminator_state_dict'])
    optimizer_g.load_state_dict(checkpoint['optimizer_g_state_dict'])
    optimizer_d.load_state_dict(checkpoint['optimizer_d_state_dict'])
    
    epoch = checkpoint['epoch']
    loss = checkpoint['loss']
    
    print(f'Checkpoint loaded from {filepath} (epoch {epoch+1})')
    
    return epoch, loss


def main(args):
    """
    主函数
    """
    # 创建必要的目录
    Config.create_directories()
    
    # 设置设备
    device = Config.DEVICE
    print(f'Using device: {device}')
    
    # 创建数据加载器
    print('Creating data loaders...')
    train_loader = get_data_loader(
        root_dir=args.train_dir,
        batch_size=args.batch_size,
        image_size=args.image_size,
        shuffle=True,
        num_workers=args.num_workers,
        is_train=True
    )
    
    val_loader = get_data_loader(
        root_dir=args.val_dir,
        batch_size=args.batch_size,
        image_size=args.image_size,
        shuffle=False,
        num_workers=args.num_workers,
        is_train=False
    )
    
    print(f'Training samples: {len(train_loader.dataset)}')
    print(f'Validation samples: {len(val_loader.dataset)}')
    
    # 创建模型
    print('Creating models...')
    generator = AttentionUNetGenerator(
        n_channels=1,
        n_classes=2,
        bilinear=args.bilinear,
        use_attention=args.use_attention,
        use_semantic_branch=args.use_semantic_branch,
        num_semantic_classes=args.num_semantic_classes,
        use_semantic_attention=args.use_semantic_attention
    ).to(device)
    
    discriminator = PatchDiscriminator(
        in_channels=3,
        ndf=64,
        n_layers=3
    ).to(device)
    
    # 打印模型信息
    print(f'Generator parameters: {sum(p.numel() for p in generator.parameters())}')
    print(f'Discriminator parameters: {sum(p.numel() for p in discriminator.parameters())}')
    
    # 创建损失函数
    print('Creating loss function...')
    criterion = AttentionColorizationLoss(
        lambda_l1=args.lambda_l1,
        lambda_perceptual=args.lambda_perceptual,
        lambda_adversarial=args.lambda_adversarial,
        lambda_semantic=args.lambda_semantic,
        lambda_attention=args.lambda_attention,
        num_semantic_classes=args.num_semantic_classes,
        device=device
    ).to(device)
    
    # 创建优化器
    optimizer_g = torch.optim.Adam(
        generator.parameters(),
        lr=args.lr,
        betas=(args.beta1, args.beta2)
    )
    
    optimizer_d = torch.optim.Adam(
        discriminator.parameters(),
        lr=args.lr,
        betas=(args.beta1, args.beta2)
    )
    
    # 学习率调度器
    scheduler_g = torch.optim.lr_scheduler.StepLR(optimizer_g, step_size=50, gamma=0.5)
    scheduler_d = torch.optim.lr_scheduler.StepLR(optimizer_d, step_size=50, gamma=0.5)
    
    # 创建TensorBoard写入器
    log_dir = os.path.join(Config.OUTPUT_DIR, 'logs', args.experiment_name)
    os.makedirs(log_dir, exist_ok=True)
    writer = SummaryWriter(log_dir=log_dir)
    
    # 加载检查点（如果指定）
    start_epoch = 0
    if args.resume is not None:
        if os.path.exists(args.resume):
            start_epoch, _ = load_checkpoint(
                args.resume, generator, discriminator, 
                optimizer_g, optimizer_d, device
            )
            start_epoch += 1
        else:
            print(f'Warning: Checkpoint file not found: {args.resume}')
    
    # 训练循环
    print('Starting training...')
    print(f'Use semantic branch: {args.use_semantic_branch}')
    print(f'Use semantic attention: {args.use_semantic_attention}')
    print(f'Use attention loss: {args.use_attention_loss}')
    
    best_val_loss = float('inf')
    
    for epoch in range(start_epoch, args.num_epochs):
        # 训练一个epoch
        train_loss_g, train_loss_d = train_epoch(
            generator, discriminator, criterion,
            optimizer_g, optimizer_d, train_loader,
            device, epoch, writer,
            use_semantic_labels=args.use_semantic_labels,
            use_attention_loss=args.use_attention_loss
        )
        
        # 更新学习率
        scheduler_g.step()
        scheduler_d.step()
        
        # 定期验证
        if (epoch + 1) % args.val_freq == 0:
            val_loss_g, val_loss_d = validate(
                generator, discriminator, criterion,
                val_loader, device, epoch, writer,
                use_semantic_labels=args.use_semantic_labels,
                use_attention_loss=args.use_attention_loss
            )
            
            # 保存最佳模型
            if val_loss_g < best_val_loss:
                best_val_loss = val_loss_g
                best_model_path = os.path.join(Config.CHECKPOINT_DIR, f'{args.experiment_name}_best.pth')
                save_checkpoint(
                    generator, discriminator, optimizer_g, optimizer_d,
                    epoch, val_loss_g, best_model_path,
                    bilinear=args.bilinear,
                    use_attention=args.use_attention,
                    use_semantic_branch=args.use_semantic_branch,
                    num_semantic_classes=args.num_semantic_classes,
                    use_semantic_attention=args.use_semantic_attention
                )
        
        # 定期保存检查点
        if (epoch + 1) % args.save_freq == 0:
            checkpoint_path = os.path.join(Config.CHECKPOINT_DIR, f'{args.experiment_name}_epoch_{epoch+1}.pth')
            save_checkpoint(
                generator, discriminator, optimizer_g, optimizer_d,
                epoch, train_loss_g, checkpoint_path,
                bilinear=args.bilinear,
                use_attention=args.use_attention,
                use_semantic_branch=args.use_semantic_branch,
                num_semantic_classes=args.num_semantic_classes,
                use_semantic_attention=args.use_semantic_attention
            )
    
    # 保存最终模型
    final_model_path = os.path.join(Config.CHECKPOINT_DIR, f'{args.experiment_name}_final.pth')
    save_checkpoint(
        generator, discriminator, optimizer_g, optimizer_d,
        args.num_epochs - 1, train_loss_g, final_model_path,
        bilinear=args.bilinear,
        use_attention=args.use_attention,
        use_semantic_branch=args.use_semantic_branch,
        num_semantic_classes=args.num_semantic_classes,
        use_semantic_attention=args.use_semantic_attention
    )
    
    # 关闭TensorBoard写入器
    writer.close()
    
    print('Training completed!')


if __name__ == '__main__':
    args = parse_args()
    main(args)
