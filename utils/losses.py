import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
from torchvision.models import VGG19_Weights

from config.config import Config


class GANLoss(nn.Module):
    """
    GAN损失函数
    支持两种GAN损失类型：
    1. vanilla GAN loss：使用sigmoid激活函数的二元交叉熵损失
    2. LSGAN loss：使用均方误差损失
    """
    
    def __init__(self, gan_mode='vanilla', target_real_label=1.0, target_fake_label=0.0):
        """
        初始化GAN损失函数
        :param gan_mode: GAN类型，'vanilla' 或 'lsgan'
        :param target_real_label: 真实样本的标签值
        :param target_fake_label: 生成样本的标签值
        """
        super(GANLoss, self).__init__()
        self.register_buffer('real_label', torch.tensor(target_real_label))
        self.register_buffer('fake_label', torch.tensor(target_fake_label))
        self.gan_mode = gan_mode
        
        if gan_mode == 'lsgan':
            self.loss = nn.MSELoss()
        elif gan_mode == 'vanilla':
            self.loss = nn.BCEWithLogitsLoss()
        else:
            raise NotImplementedError(f'GAN mode {gan_mode} is not implemented')
    
    def get_target_tensor(self, prediction, target_is_real):
        """
        创建目标张量
        :param prediction: 判别器的输出
        :param target_is_real: 目标是否为真实样本
        :return: 目标张量
        """
        if target_is_real:
            target_tensor = self.real_label
        else:
            target_tensor = self.fake_label
        return target_tensor.expand_as(prediction)
    
    def __call__(self, prediction, target_is_real):
        """
        计算损失
        :param prediction: 判别器的输出
        :param target_is_real: 目标是否为真实样本
        :return: 损失值
        """
        target_tensor = self.get_target_tensor(prediction, target_is_real)
        loss = self.loss(prediction, target_tensor)
        return loss


class PerceptualLoss(nn.Module):
    """
    感知损失函数
    使用预训练的VGG19网络提取特征，计算生成图像和真实图像在特征空间的差异
    这种损失能够捕获图像的语义和感知质量
    """
    
    def __init__(self, device=None):
        """
        初始化感知损失函数
        :param device: 计算设备（CPU或GPU）
        """
        super(PerceptualLoss, self).__init__()
        
        if device is None:
            device = Config.DEVICE
        self.device = device
        
        # 加载预训练的VGG19模型
        vgg = models.vgg19(weights=VGG19_Weights.IMAGENET1K_V1).features
        
        # 我们需要使用的层（通常使用relu1_1, relu2_1, relu3_1, relu4_1, relu5_1）
        # VGG19 features结构：
        # 0: Conv2d(3, 64)
        # 1: ReLU (relu1_1)
        # 2: Conv2d(64, 64)
        # 3: ReLU
        # 4: MaxPool2d
        # 5: Conv2d(64, 128)
        # 6: ReLU (relu2_1)
        # ...
        self.feature_layer_indices = {
            1: 'relu1_1',
            6: 'relu2_1',
            11: 'relu3_1',
            20: 'relu4_1',
            29: 'relu5_1'
        }
        
        # 保存VGG模型
        self.vgg = vgg
        
        # 冻结VGG模型的参数
        for param in self.vgg.parameters():
            param.requires_grad = False
        
        # 将模型设置为评估模式
        self.vgg.eval()
        
        # VGG的预处理参数
        self.register_buffer('mean', torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        
        # 各层的权重
        self.layer_weights = {
            'relu1_1': 1.0 / 32,
            'relu2_1': 1.0 / 16,
            'relu3_1': 1.0 / 8,
            'relu4_1': 1.0 / 4,
            'relu5_1': 1.0
        }
    
    def preprocess(self, x):
        """
        预处理图像，使其符合VGG的输入要求
        :param x: 输入图像，范围[-1, 1]，LAB颜色空间的RGB转换结果
        :return: 预处理后的图像
        """
        # 归一化到[0, 1]
        x = (x + 1.0) / 2.0
        
        # 标准化
        x = (x - self.mean) / self.std
        
        return x
    
    def extract_features(self, x):
        """
        逐层前向传播，在指定层提取特征
        :param x: 输入图像（已预处理）
        :return: 包含各层特征的字典
        """
        features = {}
        
        # 逐层前向传播
        for layer_idx, layer in enumerate(self.vgg):
            x = layer(x)
            
            # 检查是否是需要提取特征的层
            if layer_idx in self.feature_layer_indices:
                layer_name = self.feature_layer_indices[layer_idx]
                features[layer_name] = x
        
        return features
    
    def forward(self, fake_image, real_image):
        """
        计算感知损失
        :param fake_image: 生成的图像
        :param real_image: 真实的图像
        :return: 感知损失值
        """
        # 预处理图像
        fake_image = self.preprocess(fake_image)
        real_image = self.preprocess(real_image)
        
        # 提取各层特征
        fake_features = self.extract_features(fake_image)
        real_features = self.extract_features(real_image)
        
        # 计算各层的损失
        total_loss = 0.0
        
        for layer_name in self.layer_weights.keys():
            fake_feat = fake_features[layer_name]
            real_feat = real_features[layer_name]
            
            # 计算L1损失
            loss = F.l1_loss(fake_feat, real_feat)
            total_loss += loss * self.layer_weights[layer_name]
        
        return total_loss, fake_features, real_features


class L1Loss(nn.Module):
    """
    L1损失函数
    计算生成图像和真实图像之间的L1距离
    也称为平均绝对误差（MAE）
    """
    
    def __init__(self):
        """初始化L1损失函数"""
        super(L1Loss, self).__init__()
        self.loss = nn.L1Loss()
    
    def forward(self, fake_image, real_image):
        """
        计算L1损失
        :param fake_image: 生成的图像
        :param real_image: 真实的图像
        :return: L1损失值
        """
        return self.loss(fake_image, real_image)


class ColorizationLoss(nn.Module):
    """
    图像上色的综合损失函数
    组合了L1损失、感知损失和对抗损失
    """
    
    def __init__(self, lambda_l1=Config.LAMBDA_L1, 
                 lambda_perceptual=Config.LAMBDA_PERCEPTUAL,
                 lambda_adversarial=Config.LAMBDA_ADVERSARIAL,
                 device=None):
        """
        初始化综合损失函数
        :param lambda_l1: L1损失的权重
        :param lambda_perceptual: 感知损失的权重
        :param lambda_adversarial: 对抗损失的权重
        :param device: 计算设备
        """
        super(ColorizationLoss, self).__init__()
        
        self.lambda_l1 = lambda_l1
        self.lambda_perceptual = lambda_perceptual
        self.lambda_adversarial = lambda_adversarial
        
        # 初始化各损失函数
        self.l1_loss = L1Loss()
        self.perceptual_loss = PerceptualLoss(device=device)
        self.gan_loss = GANLoss(gan_mode='lsgan')
    
    def compute_generator_loss(self, fake_ab, real_ab, l_channel, 
                                discriminator, fake_image, real_image):
        """
        计算生成器的总损失
        :param fake_ab: 生成的AB通道
        :param real_ab: 真实的AB通道
        :param l_channel: L通道
        :param discriminator: 判别器模型
        :param fake_image: 生成的完整图像（L + AB）
        :param real_image: 真实的完整图像（L + AB）
        :return: 总损失值和各损失组件的字典
        """
        # 计算L1损失
        loss_l1 = self.l1_loss(fake_ab, real_ab)
        
        # 计算感知损失
        loss_perceptual, _, _ = self.perceptual_loss(fake_image, real_image)
        
        # 计算对抗损失
        # 拼接L通道和生成的AB通道作为判别器输入
        fake_AB = torch.cat([l_channel, fake_ab], dim=1)
        pred_fake = discriminator(fake_AB)
        loss_gan = self.gan_loss(pred_fake, target_is_real=True)
        
        # 计算总损失
        total_loss = (
            self.lambda_l1 * loss_l1 +
            self.lambda_perceptual * loss_perceptual +
            self.lambda_adversarial * loss_gan
        )
        
        # 整理各损失组件
        loss_components = {
            'total': total_loss.item(),
            'l1': loss_l1.item(),
            'perceptual': loss_perceptual.item(),
            'adversarial': loss_gan.item()
        }
        
        return total_loss, loss_components
    
    def compute_discriminator_loss(self, fake_ab, real_ab, l_channel, discriminator):
        """
        计算判别器的总损失
        :param fake_ab: 生成的AB通道
        :param real_ab: 真实的AB通道
        :param l_channel: L通道
        :param discriminator: 判别器模型
        :return: 总损失值和各损失组件的字典
        """
        # 拼接L通道和真实的AB通道
        real_AB = torch.cat([l_channel, real_ab], dim=1)
        pred_real = discriminator(real_AB)
        loss_real = self.gan_loss(pred_real, target_is_real=True)
        
        # 拼接L通道和生成的AB通道
        fake_AB = torch.cat([l_channel, fake_ab], dim=1)
        pred_fake = discriminator(fake_AB.detach())  # 不更新生成器的梯度
        loss_fake = self.gan_loss(pred_fake, target_is_real=False)
        
        # 总损失
        total_loss = (loss_real + loss_fake) * 0.5
        
        # 整理各损失组件
        loss_components = {
            'total': total_loss.item(),
            'real': loss_real.item(),
            'fake': loss_fake.item()
        }
        
        return total_loss, loss_components
