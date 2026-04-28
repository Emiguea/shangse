import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
from torchvision.models import VGG19_Weights

from config.config import Config
from models.attention import SEMANTIC_CLASSES


class VGGFeatureExtractor(nn.Module):
    """
    共享的VGG特征提取器
    用于避免PerceptualLoss和StyleLoss各自独立加载VGG模型，节省内存
    提供统一的特征提取接口，支持一次性提取所有需要的层的特征
    
    优势：
    1. 内存节省：只加载一份VGG模型，而不是两份
    2. 计算高效：特征只提取一次，感知损失和风格损失共享
    3. 配置统一：层索引、预处理参数集中管理
    """
    
    # VGG19 features层索引（统一配置）
    # relu1_1在层索引1（Conv2d在索引0，ReLU在索引1）
    FEATURE_LAYER_INDICES = {
        1: 'relu1_1',
        6: 'relu2_1',
        11: 'relu3_1',
        20: 'relu4_1',
        29: 'relu5_1'
    }
    
    # 层名称到索引的反向映射
    LAYER_NAME_TO_IDX = {v: k for k, v in FEATURE_LAYER_INDICES.items()}
    
    def __init__(self, device=None):
        """
        初始化共享VGG特征提取器
        :param device: 计算设备
        """
        super(VGGFeatureExtractor, self).__init__()
        
        if device is None:
            device = Config.DEVICE
        self.device = device
        
        # 只加载一次预训练的VGG19模型
        print('Loading shared VGG19 model (for feature extraction)...')
        vgg = models.vgg19(weights=VGG19_Weights.IMAGENET1K_V1).features
        
        # 保存VGG模型
        self.vgg = vgg
        
        # 冻结VGG模型的参数
        for param in self.vgg.parameters():
            param.requires_grad = False
        
        # 将模型设置为评估模式
        self.vgg.eval()
        
        # VGG的预处理参数（统一管理）
        self.register_buffer('mean', torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        
        # 缓存已提取的特征（可选，用于避免重复计算）
        self._feature_cache = {}
        
    def preprocess(self, x):
        """
        预处理图像，使其符合VGG的输入要求
        :param x: 输入图像，范围[-1, 1]
        :return: 预处理后的图像
        """
        # 归一化到[0, 1]
        x = (x + 1.0) / 2.0
        
        # 标准化
        x = (x - self.mean) / self.std
        
        return x
    
    def extract_features(self, x, layer_names=None, clear_cache=True):
        """
        逐层前向传播，提取指定层的特征
        :param x: 输入图像（已预处理或未预处理，如果是[-1,1]范围会自动预处理）
        :param layer_names: 要提取的层名称列表，如果为None则提取所有层
        :param clear_cache: 是否清除缓存
        :return: 包含各层特征的字典
        """
        # 检查是否需要预处理（如果x在[-1, 1]范围）
        if x.min() < -0.5 or x.max() > 1.5:
            x = self.preprocess(x)
        
        # 确定需要提取的层索引
        if layer_names is None:
            # 提取所有层
            target_indices = set(self.FEATURE_LAYER_INDICES.keys())
        else:
            # 提取指定层
            target_indices = set()
            for name in layer_names:
                if name in self.LAYER_NAME_TO_IDX:
                    target_indices.add(self.LAYER_NAME_TO_IDX[name])
        
        features = {}
        
        # 逐层前向传播
        for layer_idx, layer in enumerate(self.vgg):
            x = layer(x)
            
            # 检查是否是需要提取特征的层
            if layer_idx in target_indices:
                layer_name = self.FEATURE_LAYER_INDICES[layer_idx]
                features[layer_name] = x
                
                # 如果已经提取了所有需要的层，可以提前退出吗？
                # 不行，因为VGG是顺序的，必须逐层传递
        
        return features
    
    def gram_matrix(self, x):
        """
        计算Gram矩阵（统一提供，用于风格损失）
        :param x: 特征图 [B, C, H, W]
        :return: Gram矩阵 [B, C, C]
        """
        batch_size, channels, height, width = x.size()
        
        # 将特征图展平为 [B, C, H*W]
        features = x.view(batch_size, channels, height * width)
        
        # 计算Gram矩阵 G = F * F^T
        gram = torch.bmm(features, features.transpose(1, 2))
        
        # 归一化（除以元素数量）
        gram = gram / (channels * height * width)
        
        return gram
    
    def to(self, device):
        """
        移动到指定设备
        """
        super(VGGFeatureExtractor, self).to(device)
        self.device = device
        return self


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
    
    优化版本：支持使用共享的VGGFeatureExtractor，避免重复加载VGG模型
    """
    
    # 各层的权重（感知损失通常对深层特征更敏感）
    DEFAULT_LAYER_WEIGHTS = {
        'relu1_1': 1.0 / 32,
        'relu2_1': 1.0 / 16,
        'relu3_1': 1.0 / 8,
        'relu4_1': 1.0 / 4,
        'relu5_1': 1.0
    }
    
    def __init__(self, feature_extractor=None, device=None):
        """
        初始化感知损失函数
        :param feature_extractor: 可选的共享VGG特征提取器。如果为None，则创建新的（保持向后兼容）
        :param device: 计算设备（CPU或GPU）
        """
        super(PerceptualLoss, self).__init__()
        
        if device is None:
            device = Config.DEVICE
        self.device = device
        
        # 各层的权重
        self.layer_weights = self.DEFAULT_LAYER_WEIGHTS.copy()
        
        # 使用共享的特征提取器，或创建新的
        if feature_extractor is not None:
            # 使用共享的特征提取器
            self.feature_extractor = feature_extractor
            self._owns_extractor = False
            print('PerceptualLoss: Using shared VGGFeatureExtractor')
        else:
            # 创建独立的特征提取器（保持向后兼容）
            print('PerceptualLoss: Creating standalone VGGFeatureExtractor (for backward compatibility)')
            self.feature_extractor = VGGFeatureExtractor(device=device)
            self._owns_extractor = True
        
        # 层索引配置（从共享提取器获取，确保一致）
        self.feature_layer_indices = self.feature_extractor.FEATURE_LAYER_INDICES.copy()
    
    def forward(self, fake_image, real_image, fake_features=None, real_features=None):
        """
        计算感知损失
        :param fake_image: 生成的图像（如果已提供特征则可选）
        :param real_image: 真实的图像（如果已提供特征则可选）
        :param fake_features: 可选的已提取的生成图像特征（用于避免重复计算）
        :param real_features: 可选的已提取的真实图像特征（用于避免重复计算）
        :return: 感知损失值，生成图像特征，真实图像特征
        """
        # 如果没有提供特征，则提取特征
        if fake_features is None:
            fake_features = self.feature_extractor.extract_features(fake_image)
        if real_features is None:
            real_features = self.feature_extractor.extract_features(real_image)
        
        # 计算各层的损失
        total_loss = 0.0
        
        for layer_name in self.layer_weights.keys():
            fake_feat = fake_features[layer_name]
            real_feat = real_features[layer_name]
            
            # 计算L1损失
            loss = F.l1_loss(fake_feat, real_feat)
            total_loss += loss * self.layer_weights[layer_name]
        
        return total_loss, fake_features, real_features
    
    def to(self, device):
        """
        移动到指定设备
        """
        super(PerceptualLoss, self).to(device)
        self.device = device
        # 如果拥有特征提取器，移动它
        if self._owns_extractor:
            self.feature_extractor = self.feature_extractor.to(device)
        return self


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
    
    优化版本：支持使用共享的VGGFeatureExtractor
    """
    
    def __init__(self, lambda_l1=Config.LAMBDA_L1, 
                 lambda_perceptual=Config.LAMBDA_PERCEPTUAL,
                 lambda_adversarial=Config.LAMBDA_ADVERSARIAL,
                 feature_extractor=None,
                 device=None):
        """
        初始化综合损失函数
        :param lambda_l1: L1损失的权重
        :param lambda_perceptual: 感知损失的权重
        :param lambda_adversarial: 对抗损失的权重
        :param feature_extractor: 可选的共享VGG特征提取器
        :param device: 计算设备
        """
        super(ColorizationLoss, self).__init__()
        
        self.lambda_l1 = lambda_l1
        self.lambda_perceptual = lambda_perceptual
        self.lambda_adversarial = lambda_adversarial
        
        # 初始化各损失函数
        self.l1_loss = L1Loss()
        # 支持使用共享特征提取器（如果提供）
        self.perceptual_loss = PerceptualLoss(feature_extractor=feature_extractor, device=device)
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


class SemanticSegmentationLoss(nn.Module):
    """
    语义分割损失函数
    用于训练语义分割辅助分支
    支持交叉熵损失和Dice损失
    """
    
    def __init__(self, num_classes=4, class_weights=None, use_dice=False):
        """
        初始化语义分割损失函数
        :param num_classes: 语义类别数量
        :param class_weights: 各类别的权重（可选）
        :param use_dice: 是否使用Dice损失
        """
        super(SemanticSegmentationLoss, self).__init__()
        
        self.num_classes = num_classes
        self.use_dice = use_dice
        
        # 类别权重
        if class_weights is not None:
            self.class_weights = torch.tensor(class_weights, dtype=torch.float)
        else:
            # 默认权重：其他区域权重较低，重要区域权重较高
            # 0: other, 1: sky, 2: grass, 3: face
            self.class_weights = torch.tensor([1.0, 1.0, 1.0, 2.0], dtype=torch.float)
        
        # 交叉熵损失
        self.ce_loss = nn.CrossEntropyLoss(weight=self.class_weights)
    
    def dice_loss(self, pred, target, smooth=1.0):
        """
        计算Dice损失
        :param pred: 预测概率图 [B, C, H, W]
        :param target: 目标one-hot编码 [B, C, H, W]
        :param smooth: 平滑项
        :return: Dice损失
        """
        pred = F.softmax(pred, dim=1)
        
        # 计算交集和并集
        intersection = torch.sum(pred * target, dim=(2, 3))
        union = torch.sum(pred, dim=(2, 3)) + torch.sum(target, dim=(2, 3))
        
        # 计算Dice系数
        dice = (2.0 * intersection + smooth) / (union + smooth)
        
        # 平均各类别
        dice = torch.mean(dice, dim=1)
        
        # Dice损失 = 1 - Dice系数
        return 1.0 - torch.mean(dice)
    
    def forward(self, pred_logits, target):
        """
        计算语义分割损失
        :param pred_logits: 预测logits [B, C, H, W]
        :param target: 目标标签 [B, H, W] 或 one-hot [B, C, H, W]
        :return: 总损失和各损失组件
        """
        # 如果目标是one-hot编码，转换为类别索引
        if target.ndim == 4:
            target = torch.argmax(target, dim=1)
        
        # 计算交叉熵损失
        loss_ce = self.ce_loss(pred_logits, target)
        
        # 计算Dice损失（如果启用）
        loss_dice = torch.tensor(0.0, device=pred_logits.device)
        if self.use_dice:
            # 将目标转换为one-hot编码
            target_one_hot = F.one_hot(target, num_classes=self.num_classes)
            target_one_hot = target_one_hot.permute(0, 3, 1, 2).float()
            loss_dice = self.dice_loss(pred_logits, target_one_hot)
        
        # 总损失
        total_loss = loss_ce + loss_dice
        
        # 损失组件
        loss_components = {
            'total': total_loss.item(),
            'cross_entropy': loss_ce.item(),
        }
        if self.use_dice:
            loss_components['dice'] = loss_dice.item()
        
        return total_loss, loss_components


class SemanticAwareColorLoss(nn.Module):
    """
    语义感知的颜色损失函数
    对不同的语义区域使用不同的损失权重
    例如：人脸区域的颜色准确性更重要，给予更高的权重
    """
    
    def __init__(self, num_classes=4, region_weights=None):
        """
        初始化语义感知颜色损失函数
        :param num_classes: 语义类别数量
        :param region_weights: 各区域的权重字典
        """
        super(SemanticAwareColorLoss, self).__init__()
        
        self.num_classes = num_classes
        
        # 默认区域权重
        if region_weights is None:
            self.region_weights = {
                'other': 1.0,      # 其他区域
                'sky': 1.5,        # 天空区域
                'grass': 1.5,      # 草地/植被区域
                'face': 3.0        # 人脸区域（最重要）
            }
        else:
            self.region_weights = region_weights
        
        # 创建权重张量（用于快速访问）
        # 假设类别顺序：0: other, 1: sky, 2: grass, 3: face
        self.weight_tensor = torch.tensor([
            self.region_weights.get('other', 1.0),
            self.region_weights.get('sky', 1.0),
            self.region_weights.get('grass', 1.0),
            self.region_weights.get('face', 1.0)
        ], dtype=torch.float)
        
        # L1损失
        self.l1_loss = nn.L1Loss(reduction='none')
    
    def to(self, device):
        """
        移动到指定设备
        """
        super(SemanticAwareColorLoss, self).to(device)
        self.weight_tensor = self.weight_tensor.to(device)
        return self
    
    def forward(self, fake_ab, real_ab, semantic_probs):
        """
        计算语义感知的颜色损失
        :param fake_ab: 生成的AB通道 [B, 2, H, W]
        :param real_ab: 真实的AB通道 [B, 2, H, W]
        :param semantic_probs: 语义概率图 [B, C, H, W]
        :return: 总损失和各区域的损失
        """
        batch_size, _, H, W = fake_ab.size()
        
        # 计算逐像素的L1损失
        pixel_loss = self.l1_loss(fake_ab, real_ab)  # [B, 2, H, W]
        
        # 在通道维度取平均
        pixel_loss = torch.mean(pixel_loss, dim=1, keepdim=True)  # [B, 1, H, W]
        
        # 确保权重张量在正确的设备上
        if self.weight_tensor.device != semantic_probs.device:
            self.weight_tensor = self.weight_tensor.to(semantic_probs.device)
        
        # 计算语义感知权重
        # semantic_probs: [B, C, H, W]
        # weight_tensor: [C]
        weighted_probs = semantic_probs * self.weight_tensor.view(1, -1, 1, 1)  # [B, C, H, W]
        
        # 对类别维度求和，得到每个像素的权重
        pixel_weights = torch.sum(weighted_probs, dim=1, keepdim=True)  # [B, 1, H, W]
        
        # 应用权重
        weighted_loss = pixel_loss * pixel_weights  # [B, 1, H, W]
        
        # 平均损失
        total_loss = torch.mean(weighted_loss)
        
        # 计算各区域的损失（用于调试和分析）
        region_losses = {}
        for class_idx in range(self.num_classes):
            # 获取该类别的概率
            class_prob = semantic_probs[:, class_idx:class_idx+1, :, :]  # [B, 1, H, W]
            
            # 计算该区域的加权损失
            class_weighted_loss = pixel_loss * class_prob * self.weight_tensor[class_idx]
            class_loss = torch.sum(class_weighted_loss) / (torch.sum(class_prob) + 1e-8)
            
            # 类别名称
            class_name = SEMANTIC_CLASSES.get(class_idx, f'class_{class_idx}')
            region_losses[class_name] = class_loss.item()
        
        # 损失组件
        loss_components = {
            'total': total_loss.item(),
            'regions': region_losses
        }
        
        return total_loss, loss_components


class AttentionConsistencyLoss(nn.Module):
    """
    注意力一致性损失函数
    用于正则化注意力权重，确保相似的区域有相似的注意力
    也可以用于鼓励注意力关注语义重要的区域
    """
    
    def __init__(self, lambda_smooth=0.1, lambda_semantic=0.5):
        """
        初始化注意力一致性损失函数
        :param lambda_smooth: 平滑正则化权重
        :param lambda_semantic: 语义感知权重
        """
        super(AttentionConsistencyLoss, self).__init__()
        
        self.lambda_smooth = lambda_smooth
        self.lambda_semantic = lambda_semantic
    
    def total_variation_loss(self, attention_map):
        """
        计算总变差损失（用于平滑注意力图）
        :param attention_map: 注意力图 [B, 1, H, W]
        :return: 总变差损失
        """
        # 计算水平方向的差异
        diff_h = attention_map[:, :, :, 1:] - attention_map[:, :, :, :-1]
        # 计算垂直方向的差异
        diff_v = attention_map[:, :, 1:, :] - attention_map[:, :, :-1, :]
        
        # 计算L1范数
        tv_loss = torch.mean(torch.abs(diff_h)) + torch.mean(torch.abs(diff_v))
        
        return tv_loss
    
    def semantic_attention_alignment_loss(self, attention_map, semantic_probs):
        """
        计算语义-注意力对齐损失
        鼓励注意力关注语义重要的区域
        :param attention_map: 注意力图 [B, 1, H, W]
        :param semantic_probs: 语义概率图 [B, C, H, W]
        :return: 对齐损失
        """
        # 假设类别3是人脸（最重要），类别1是天空，类别2是草地
        # 我们希望这些区域有较高的注意力
        
        # 创建重要性权重（人脸 > 天空/草地 > 其他）
        importance_weights = torch.tensor([0.5, 1.0, 1.0, 2.0], 
                                           dtype=torch.float, 
                                           device=semantic_probs.device)
        
        # 计算语义重要性图
        semantic_importance = torch.sum(
            semantic_probs * importance_weights.view(1, -1, 1, 1),
            dim=1, keepdim=True
        )  # [B, 1, H, W]
        
        # 归一化语义重要性图
        semantic_importance = semantic_importance / (torch.max(semantic_importance) + 1e-8)
        
        # 计算注意力与语义重要性的差异
        # 我们希望注意力图与语义重要性图正相关
        alignment_loss = F.l1_loss(attention_map, semantic_importance)
        
        return alignment_loss
    
    def forward(self, attention_weights, semantic_probs=None):
        """
        计算注意力一致性损失
        :param attention_weights: 注意力权重字典（各层的注意力图）
        :param semantic_probs: 语义概率图（可选）
        :return: 总损失和各损失组件
        """
        total_loss = 0.0
        loss_components = {}
        
        tv_loss_sum = 0.0
        alignment_loss_sum = 0.0
        count = 0
        
        for layer_name, attn_map in attention_weights.items():
            # 总变差损失（平滑）
            tv_loss = self.total_variation_loss(attn_map)
            tv_loss_sum += tv_loss.item()
            total_loss += self.lambda_smooth * tv_loss
            
            # 语义-注意力对齐损失（如果提供了语义图）
            if semantic_probs is not None:
                alignment_loss = self.semantic_attention_alignment_loss(attn_map, semantic_probs)
                alignment_loss_sum += alignment_loss.item()
                total_loss += self.lambda_semantic * alignment_loss
            
            count += 1
        
        # 平均损失
        if count > 0:
            tv_loss_avg = tv_loss_sum / count
            loss_components['total_variation'] = tv_loss_avg
            
            if semantic_probs is not None:
                alignment_loss_avg = alignment_loss_sum / count
                loss_components['semantic_alignment'] = alignment_loss_avg
        
        loss_components['total'] = total_loss.item() if isinstance(total_loss, torch.Tensor) else total_loss
        
        return total_loss, loss_components


class AttentionColorizationLoss(nn.Module):
    """
    注意力引导的图像上色综合损失函数
    组合了：
    - 语义感知颜色损失
    - 感知损失
    - 对抗损失
    - 语义分割损失
    - 注意力一致性损失（可选）
    """
    
    def __init__(self, lambda_l1=Config.LAMBDA_L1, 
                 lambda_perceptual=Config.LAMBDA_PERCEPTUAL,
                 lambda_adversarial=Config.LAMBDA_ADVERSARIAL,
                 lambda_semantic=10.0,
                 lambda_attention=1.0,
                 num_semantic_classes=4,
                 device=None):
        """
        初始化综合损失函数
        :param lambda_l1: L1损失权重
        :param lambda_perceptual: 感知损失权重
        :param lambda_adversarial: 对抗损失权重
        :param lambda_semantic: 语义分割损失权重
        :param lambda_attention: 注意力一致性损失权重
        :param num_semantic_classes: 语义类别数量
        :param device: 计算设备
        """
        super(AttentionColorizationLoss, self).__init__()
        
        self.lambda_l1 = lambda_l1
        self.lambda_perceptual = lambda_perceptual
        self.lambda_adversarial = lambda_adversarial
        self.lambda_semantic = lambda_semantic
        self.lambda_attention = lambda_attention
        
        # 初始化各损失函数
        self.semantic_color_loss = SemanticAwareColorLoss(num_classes=num_semantic_classes)
        self.perceptual_loss = PerceptualLoss(device=device)
        self.gan_loss = GANLoss(gan_mode='lsgan')
        self.semantic_seg_loss = SemanticSegmentationLoss(num_classes=num_semantic_classes, use_dice=True)
        self.attention_loss = AttentionConsistencyLoss()
        
        # 标准L1损失（用于比较）
        self.l1_loss = L1Loss()
    
    def to(self, device):
        """
        移动到指定设备
        """
        super(AttentionColorizationLoss, self).to(device)
        self.semantic_color_loss = self.semantic_color_loss.to(device)
        return self
    
    def compute_generator_loss(self, results, real_ab, l_channel, 
                                discriminator, fake_image, real_image,
                                semantic_target=None, use_attention_loss=True):
        """
        计算生成器的总损失
        :param results: 模型前向传播结果字典，包含：
            - output: AB通道输出
            - semantic_logits: 语义分割logits（可选）
            - semantic_probs: 语义概率图（可选）
            - attention_weights: 注意力权重（可选）
        :param real_ab: 真实的AB通道
        :param l_channel: L通道
        :param discriminator: 判别器模型
        :param fake_image: 生成的完整图像（L + AB）
        :param real_image: 真实的完整图像（L + AB）
        :param semantic_target: 语义分割目标（可选）
        :param use_attention_loss: 是否使用注意力一致性损失
        :return: 总损失值和各损失组件的字典
        """
        fake_ab = results['output']
        semantic_probs = results.get('semantic_probs', None)
        semantic_logits = results.get('semantic_logits', None)
        attention_weights = results.get('attention_weights', None)
        
        loss_components = {}
        
        # 1. 语义感知颜色损失
        if semantic_probs is not None:
            loss_color, color_loss_components = self.semantic_color_loss(
                fake_ab, real_ab, semantic_probs
            )
            loss_components['semantic_color'] = color_loss_components
        else:
            # 退化为标准L1损失
            loss_color = self.l1_loss(fake_ab, real_ab)
            loss_components['color'] = loss_color.item()
        
        # 2. 感知损失
        loss_perceptual, _, _ = self.perceptual_loss(fake_image, real_image)
        loss_components['perceptual'] = loss_perceptual.item()
        
        # 3. 对抗损失
        fake_AB = torch.cat([l_channel, fake_ab], dim=1)
        pred_fake = discriminator(fake_AB)
        loss_gan = self.gan_loss(pred_fake, target_is_real=True)
        loss_components['adversarial'] = loss_gan.item()
        
        # 4. 语义分割损失（如果提供了目标）
        loss_semantic = torch.tensor(0.0, device=fake_ab.device)
        if semantic_logits is not None and semantic_target is not None:
            loss_semantic, semantic_loss_components = self.semantic_seg_loss(
                semantic_logits, semantic_target
            )
            loss_components['semantic_segmentation'] = semantic_loss_components
        
        # 5. 注意力一致性损失（可选）
        loss_attention = torch.tensor(0.0, device=fake_ab.device)
        if use_attention_loss and attention_weights is not None and len(attention_weights) > 0:
            loss_attention, attention_loss_components = self.attention_loss(
                attention_weights, semantic_probs
            )
            loss_components['attention_consistency'] = attention_loss_components
        
        # 计算总损失
        total_loss = (
            self.lambda_l1 * loss_color +
            self.lambda_perceptual * loss_perceptual +
            self.lambda_adversarial * loss_gan +
            self.lambda_semantic * loss_semantic +
            self.lambda_attention * loss_attention
        )
        
        loss_components['total'] = total_loss.item()
        
        return total_loss, loss_components
    
    def compute_discriminator_loss(self, fake_ab, real_ab, l_channel, discriminator):
        """
        计算判别器的总损失
        与ColorizationLoss相同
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


class StyleLoss(nn.Module):
    """
    风格损失函数
    使用Gram矩阵计算风格损失，用于保持老照片年代质感，防止过度饱和
    
    风格损失通过计算特征图的Gram矩阵来捕获图像的风格信息：
    - Gram矩阵的元素表示特征图之间的相关性
    - 较小的风格损失表示生成图像与真实图像风格相似
    
    优化版本：支持使用共享的VGGFeatureExtractor，避免重复加载VGG模型
    """
    
    # 各层的权重（风格损失通常对浅层特征更敏感，因为浅层包含更多纹理和风格信息）
    DEFAULT_LAYER_WEIGHTS = {
        'relu1_1': 1.0 / 4,
        'relu2_1': 1.0 / 4,
        'relu3_1': 1.0 / 4,
        'relu4_1': 1.0 / 4,
        'relu5_1': 1.0 / 8
    }
    
    def __init__(self, feature_extractor=None, device=None):
        """
        初始化风格损失函数
        :param feature_extractor: 可选的共享VGG特征提取器。如果为None，则创建新的（保持向后兼容）
        :param device: 计算设备
        """
        super(StyleLoss, self).__init__()
        
        if device is None:
            device = Config.DEVICE
        self.device = device
        
        # 各层的权重
        self.layer_weights = self.DEFAULT_LAYER_WEIGHTS.copy()
        
        # 使用共享的特征提取器，或创建新的
        if feature_extractor is not None:
            # 使用共享的特征提取器
            self.feature_extractor = feature_extractor
            self._owns_extractor = False
            print('StyleLoss: Using shared VGGFeatureExtractor')
        else:
            # 创建独立的特征提取器（保持向后兼容）
            print('StyleLoss: Creating standalone VGGFeatureExtractor (for backward compatibility)')
            self.feature_extractor = VGGFeatureExtractor(device=device)
            self._owns_extractor = True
        
        # 层索引配置（从共享提取器获取，确保一致）
        self.feature_layer_indices = self.feature_extractor.FEATURE_LAYER_INDICES.copy()
    
    def gram_matrix(self, x):
        """
        计算Gram矩阵
        :param x: 特征图 [B, C, H, W]
        :return: Gram矩阵 [B, C, C]
        """
        return self.feature_extractor.gram_matrix(x)
    
    def forward(self, fake_image, real_image, fake_features=None, real_features=None):
        """
        计算风格损失
        :param fake_image: 生成的图像（如果已提供特征则可选）
        :param real_image: 真实的图像（如果已提供特征则可选）
        :param fake_features: 可选的已提取的生成图像特征（用于避免重复计算）
        :param real_features: 可选的已提取的真实图像特征（用于避免重复计算）
        :return: 风格损失值和各层损失组件
        """
        # 如果没有提供特征，则提取特征
        if fake_features is None:
            fake_features = self.feature_extractor.extract_features(fake_image)
        if real_features is None:
            real_features = self.feature_extractor.extract_features(real_image)
        
        # 计算各层的风格损失
        total_loss = 0.0
        loss_components = {}
        
        for layer_name, weight in self.layer_weights.items():
            # 获取特征
            fake_feat = fake_features[layer_name]
            real_feat = real_features[layer_name]
            
            # 计算Gram矩阵
            fake_gram = self.gram_matrix(fake_feat)
            real_gram = self.gram_matrix(real_feat)
            
            # 计算MSE损失
            loss = F.mse_loss(fake_gram, real_gram)
            
            # 应用权重
            weighted_loss = loss * weight
            total_loss += weighted_loss
            
            # 记录损失
            loss_components[layer_name] = {
                'loss': loss.item(),
                'weighted_loss': weighted_loss.item()
            }
        
        loss_components['total'] = total_loss.item()
        
        return total_loss, loss_components
    
    def to(self, device):
        """
        移动到指定设备
        """
        super(StyleLoss, self).to(device)
        self.device = device
        # 如果拥有特征提取器，移动它
        if self._owns_extractor:
            self.feature_extractor = self.feature_extractor.to(device)
        return self


class SkinColorConsistencyLoss(nn.Module):
    """
    肤色一致性损失函数
    专门针对肤色区域计算损失，防止人脸出现青紫偏色
    
    原理：
    1. 基于LAB颜色空间，人脸肤色有特定的AB值范围
    2. 对肤色区域，惩罚偏离合理肤色范围的颜色
    3. 使用语义分割或颜色阈值检测肤色区域
    
    典型人脸肤色范围（LAB颜色空间）：
    - L通道：通常在40-80之间
    - A通道（红-绿轴）：通常在10-40之间（偏红）
    - B通道（黄-蓝轴）：通常在5-25之间（偏黄）
    """
    
    def __init__(self, device=None, use_semantic_mask=True):
        """
        初始化肤色一致性损失函数
        :param device: 计算设备
        :param use_semantic_mask: 是否使用语义分割掩码（如果为False，使用颜色阈值）
        """
        super(SkinColorConsistencyLoss, self).__init__()
        
        if device is None:
            device = Config.DEVICE
        self.device = device
        
        self.use_semantic_mask = use_semantic_mask
        
        # LAB颜色空间中的肤色范围（基于统计）
        # 这些值是从大量人脸图像中统计得到的
        self.register_buffer('skin_a_mean', torch.tensor(18.0))  # A通道均值
        self.register_buffer('skin_a_std', torch.tensor(8.0))   # A通道标准差
        self.register_buffer('skin_b_mean', torch.tensor(12.0))  # B通道均值
        self.register_buffer('skin_b_std', torch.tensor(6.0))   # B通道标准差
        
        # 合理肤色的AB值范围
        # A通道：通常在 5-30 之间（偏红）
        # B通道：通常在 0-20 之间（偏黄）
        # 注意：这里的AB值是指原始LAB空间的值（不是归一化后的）
        # 原始LAB范围：A: [-128, 127], B: [-128, 127]
        
        # 原始LAB空间中的肤色合理范围
        self.register_buffer('a_min', torch.tensor(5.0))
        self.register_buffer('a_max', torch.tensor(30.0))
        self.register_buffer('b_min', torch.tensor(0.0))
        self.register_buffer('b_max', torch.tensor(20.0))
        
        # L1损失
        self.l1_loss = nn.L1Loss(reduction='none')
    
    def detect_skin_by_color(self, ab_channels, l_channel=None):
        """
        基于颜色阈值检测肤色区域
        :param ab_channels: AB通道 [B, 2, H, W]，范围[-1, 1]（归一化后）
        :param l_channel: L通道 [B, 1, H, W]，范围[-1, 1]（归一化后）
        :return: 肤色掩码 [B, 1, H, W]，值为0-1
        """
        batch_size, _, H, W = ab_channels.size()
        
        # 将归一化的AB通道转换为原始LAB空间
        # 原始LAB范围：A: [-128, 127], B: [-128, 127]
        # 归一化到[-1, 1]，所以需要转换
        a_orig = ab_channels[:, 0:1, :, :] * 127.5  # [-127.5, 127.5]
        b_orig = ab_channels[:, 1:2, :, :] * 127.5
        
        # 基于AB值的肤色检测
        # 人脸通常：A > 10（偏红），B > 0（偏黄）
        # 且 A 和 B 都在合理范围内
        
        # 创建掩码
        # A通道条件：5 < A < 30
        a_mask = (a_orig > self.a_min) & (a_orig < self.a_max)
        
        # B通道条件：0 < B < 20
        b_mask = (b_orig > self.b_min) & (b_orig < self.b_max)
        
        # 组合条件
        skin_mask = a_mask & b_mask
        
        # 如果有L通道，使用L通道过滤
        if l_channel is not None:
            # L通道归一化后是[-1, 1]，原始L范围是[0, 100]
            l_orig = (l_channel + 1.0) / 2.0 * 100.0  # [0, 100]
            
            # 人脸L通道通常在 40-80 之间
            l_mask = (l_orig > 40.0) & (l_orig < 80.0)
            skin_mask = skin_mask & l_mask
        
        # 转换为float类型
        skin_mask = skin_mask.float()
        
        return skin_mask
    
    def get_skin_mask(self, ab_channels, l_channel=None, semantic_probs=None):
        """
        获取肤色区域掩码
        :param ab_channels: AB通道
        :param l_channel: L通道（可选）
        :param semantic_probs: 语义概率图（可选）
        :return: 肤色掩码
        """
        if self.use_semantic_mask and semantic_probs is not None:
            # 使用语义分割的人脸区域（类别索引3）
            skin_mask = semantic_probs[:, 3:4, :, :]  # [B, 1, H, W]
        else:
            # 使用颜色阈值检测
            skin_mask = self.detect_skin_by_color(ab_channels, l_channel)
        
        return skin_mask
    
    def forward(self, fake_ab, real_ab=None, l_channel=None, semantic_probs=None):
        """
        计算肤色一致性损失
        :param fake_ab: 生成的AB通道 [B, 2, H, W]，范围[-1, 1]
        :param real_ab: 真实的AB通道 [B, 2, H, W]，范围[-1, 1]（可选）
        :param l_channel: L通道 [B, 1, H, W]，范围[-1, 1]（可选）
        :param semantic_probs: 语义概率图 [B, C, H, W]（可选）
        :return: 肤色一致性损失值和损失组件
        """
        batch_size, _, H, W = fake_ab.size()
        
        # 获取肤色掩码
        skin_mask = self.get_skin_mask(fake_ab, l_channel, semantic_probs)
        
        # 计算肤色区域的比例
        skin_area = torch.sum(skin_mask, dim=(1, 2, 3)) / (H * W)  # [B]
        has_skin = skin_area > 0.01  # 是否有足够的肤色区域
        
        # 损失组件
        loss_components = {
            'skin_area_ratio': skin_area.mean().item(),
            'has_skin': has_skin.float().mean().item()
        }
        
        # 如果没有足够的肤色区域，返回0损失
        if not torch.any(has_skin):
            zero_loss = torch.tensor(0.0, device=fake_ab.device)
            loss_components['total'] = 0.0
            return zero_loss, loss_components
        
        # ========== 损失1：与真实肤色的L1损失（如果有真实值） ==========
        loss_l1_skin = torch.tensor(0.0, device=fake_ab.device)
        if real_ab is not None:
            # 计算L1损失
            pixel_loss = self.l1_loss(fake_ab, real_ab)  # [B, 2, H, W]
            pixel_loss = torch.mean(pixel_loss, dim=1, keepdim=True)  # [B, 1, H, W]
            
            # 应用肤色掩码
            masked_loss = pixel_loss * skin_mask
            
            # 计算平均损失（只在肤色区域）
            skin_pixels = torch.sum(skin_mask, dim=(1, 2, 3))  # [B]
            valid_mask = skin_pixels > 0
            
            if torch.any(valid_mask):
                loss_l1_skin = torch.sum(masked_loss, dim=(1, 2, 3))[valid_mask] / skin_pixels[valid_mask]
                loss_l1_skin = torch.mean(loss_l1_skin)
            else:
                loss_l1_skin = torch.tensor(0.0, device=fake_ab.device)
        
        # ========== 损失2：偏离合理肤色范围的惩罚 ==========
        # 将归一化的AB通道转换为原始LAB空间
        a_orig = fake_ab[:, 0:1, :, :] * 127.5  # [-127.5, 127.5]
        b_orig = fake_ab[:, 1:2, :, :] * 127.5
        
        # 计算超出合理范围的惩罚
        # A通道惩罚：低于5或高于30
        a_penalty_low = F.relu(self.a_min - a_orig)  # A < 5时的惩罚
        a_penalty_high = F.relu(a_orig - self.a_max)  # A > 30时的惩罚
        a_penalty = a_penalty_low + a_penalty_high
        
        # B通道惩罚：低于0或高于20
        b_penalty_low = F.relu(self.b_min - b_orig)  # B < 0时的惩罚
        b_penalty_high = F.relu(b_orig - self.b_max)  # B > 20时的惩罚
        b_penalty = b_penalty_low + b_penalty_high
        
        # 总范围惩罚
        range_penalty = (a_penalty + b_penalty) / 2.0  # 平均
        
        # 应用肤色掩码
        masked_range_penalty = range_penalty * skin_mask
        
        # 计算平均惩罚
        skin_pixels = torch.sum(skin_mask, dim=(1, 2, 3))
        valid_mask = skin_pixels > 0
        
        if torch.any(valid_mask):
            loss_range = torch.sum(masked_range_penalty, dim=(1, 2, 3))[valid_mask] / skin_pixels[valid_mask]
            loss_range = torch.mean(loss_range)
        else:
            loss_range = torch.tensor(0.0, device=fake_ab.device)
        
        # 归一化范围损失（除以128，使其与L1损失在相似的数量级）
        loss_range = loss_range / 128.0
        
        # ========== 总损失 ==========
        # 如果有真实值，使用L1损失 + 范围惩罚
        # 如果没有真实值，只使用范围惩罚
        if real_ab is not None:
            total_loss = loss_l1_skin + 0.5 * loss_range
        else:
            total_loss = loss_range
        
        # 记录损失组件
        loss_components['l1_skin'] = loss_l1_skin.item() if isinstance(loss_l1_skin, torch.Tensor) else loss_l1_skin
        loss_components['range_penalty'] = loss_range.item() if isinstance(loss_range, torch.Tensor) else loss_range
        loss_components['total'] = total_loss.item() if isinstance(total_loss, torch.Tensor) else total_loss
        
        return total_loss, loss_components


class EnhancedColorizationLoss(nn.Module):
    """
    增强型图像上色综合损失函数
    组合了：
    - Lab空间L1损失（约束色彩数值精确性）
    - 感知损失
    - 风格损失（Gram矩阵，保持老照片年代质感）
    - 肤色一致性损失（防止人脸青紫偏色）
    - 对抗损失
    
    优化版本：
    1. 使用共享的VGGFeatureExtractor，只加载一份VGG模型
    2. 特征只提取一次，感知损失和风格损失共享，避免重复计算
    """
    
    def __init__(self, lambda_l1=Config.LAMBDA_L1, 
                 lambda_perceptual=Config.LAMBDA_PERCEPTUAL,
                 lambda_style=10.0,
                 lambda_skin=5.0,
                 lambda_adversarial=Config.LAMBDA_ADVERSARIAL,
                 feature_extractor=None,
                 device=None):
        """
        初始化增强型综合损失函数
        :param lambda_l1: L1损失权重
        :param lambda_perceptual: 感知损失权重
        :param lambda_style: 风格损失权重
        :param lambda_skin: 肤色一致性损失权重
        :param lambda_adversarial: 对抗损失权重
        :param feature_extractor: 可选的共享VGG特征提取器。如果为None，则创建新的
        :param device: 计算设备
        """
        super(EnhancedColorizationLoss, self).__init__()
        
        if device is None:
            device = Config.DEVICE
        self.device = device
        
        self.lambda_l1 = lambda_l1
        self.lambda_perceptual = lambda_perceptual
        self.lambda_style = lambda_style
        self.lambda_skin = lambda_skin
        self.lambda_adversarial = lambda_adversarial
        
        # 创建或使用共享的VGG特征提取器
        if feature_extractor is not None:
            # 使用传入的共享特征提取器
            self.feature_extractor = feature_extractor
            self._owns_extractor = False
            print('EnhancedColorizationLoss: Using provided shared VGGFeatureExtractor')
        else:
            # 创建新的共享特征提取器（只加载一份VGG模型）
            print('EnhancedColorizationLoss: Creating shared VGGFeatureExtractor (memory-optimized)')
            self.feature_extractor = VGGFeatureExtractor(device=device)
            self._owns_extractor = True
        
        # 初始化各损失函数，传入共享的特征提取器
        # 这样 PerceptualLoss 和 StyleLoss 就不会各自独立加载VGG模型了
        self.l1_loss = L1Loss()
        self.perceptual_loss = PerceptualLoss(feature_extractor=self.feature_extractor, device=device)
        self.style_loss = StyleLoss(feature_extractor=self.feature_extractor, device=device)
        self.skin_loss = SkinColorConsistencyLoss(device=device)
        self.gan_loss = GANLoss(gan_mode='lsgan')
    
    def to(self, device):
        """
        移动到指定设备
        """
        super(EnhancedColorizationLoss, self).to(device)
        self.device = device
        # 如果拥有特征提取器，移动它
        if self._owns_extractor:
            self.feature_extractor = self.feature_extractor.to(device)
        self.skin_loss = self.skin_loss.to(device)
        return self
    
    def compute_generator_loss(self, fake_ab, real_ab, l_channel, 
                                discriminator, fake_image, real_image,
                                semantic_probs=None):
        """
        计算生成器的总损失
        
        优化：特征只提取一次，感知损失和风格损失共享
        :param fake_ab: 生成的AB通道
        :param real_ab: 真实的AB通道
        :param l_channel: L通道
        :param discriminator: 判别器模型
        :param fake_image: 生成的完整RGB图像
        :param real_image: 真实的完整RGB图像
        :param semantic_probs: 语义概率图（可选，用于肤色检测）
        :return: 总损失值和各损失组件的字典
        """
        loss_components = {}
        
        # 1. Lab空间L1损失（约束色彩数值精确性）
        loss_l1 = self.l1_loss(fake_ab, real_ab)
        loss_components['l1'] = loss_l1.item()
        
        # ========== 优化：特征只提取一次 ==========
        # 2. 提取VGG特征（只提取一次，共享给感知损失和风格损失）
        # 这样就避免了两次VGG前向传播
        fake_features = self.feature_extractor.extract_features(fake_image)
        real_features = self.feature_extractor.extract_features(real_image)
        
        # 3. 感知损失（使用已提取的特征，不再重复提取）
        loss_perceptual, _, _ = self.perceptual_loss(
            fake_image, real_image, 
            fake_features=fake_features, 
            real_features=real_features
        )
        loss_components['perceptual'] = loss_perceptual.item()
        
        # 4. 风格损失（Gram矩阵，保持老照片年代质感）
        # 使用已提取的特征，不再重复提取
        loss_style, style_loss_details = self.style_loss(
            fake_image, real_image,
            fake_features=fake_features,
            real_features=real_features
        )
        loss_components['style'] = loss_style.item()
        loss_components['style_details'] = style_loss_details
        
        # 5. 肤色一致性损失（防止人脸青紫偏色）
        loss_skin, skin_loss_details = self.skin_loss(
            fake_ab, real_ab, l_channel, semantic_probs
        )
        loss_components['skin'] = loss_skin.item()
        loss_components['skin_details'] = skin_loss_details
        
        # 6. 对抗损失
        fake_AB = torch.cat([l_channel, fake_ab], dim=1)
        pred_fake = discriminator(fake_AB)
        loss_gan = self.gan_loss(pred_fake, target_is_real=True)
        loss_components['adversarial'] = loss_gan.item()
        
        # 计算总损失
        total_loss = (
            self.lambda_l1 * loss_l1 +
            self.lambda_perceptual * loss_perceptual +
            self.lambda_style * loss_style +
            self.lambda_skin * loss_skin +
            self.lambda_adversarial * loss_gan
        )
        
        loss_components['total'] = total_loss.item()
        
        return total_loss, loss_components
    
    def compute_discriminator_loss(self, fake_ab, real_ab, l_channel, discriminator):
        """
        计算判别器的总损失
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
