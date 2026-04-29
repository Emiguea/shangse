"""
高级生成器架构
集成 ConvNeXt/Swin Transformer 编码器和空间注意力门控

包含：
1. ConvNeXtUNet - 使用 ConvNeXt 编码器的 U-Net
2. SwinUNet - 使用 Swin Transformer 编码器的 U-Net
3. GatedAttentionUp - 带空间注意力门控的上采样块
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.advanced_encoders import (ConvNeXtEncoder, SpatialAttentionGating,
                                        SwinTransformerEncoder)
from models.attention import SemanticSegmentationHead
from models.generator import DoubleConv, OutConv


class GatedAttentionUp(nn.Module):
    """
    带空间注意力门控的上采样块（重构版）
    用于解码器跳跃连接处，抑制退化区域干扰
    
    改进设计：
    1. 支持独立配置：有效区域注意力、退化检测、自适应控制
    2. 阈值保护：防止错误抑制正常区域
    3. 动态调整：根据图像特征自适应
    
    工作原理：
    - 有效区域注意力：学习关注语义相关区域
    - 退化区域检测：识别划痕、霉斑等
    - 自适应控制：根据图像特征动态调整门控策略
    
    解决的问题：
    - 划痕、霉斑影响上色结果
    - 跨域污染（天空误上草地绿）
    - 正常纹理被错误抑制
    """
    
    def __init__(self, in_channels, out_channels, bilinear=True, 
                 use_gating=True, 
                 use_attention_gating=True,
                 use_degradation_detection=True,
                 use_adaptive_control=True,
                 reduction_ratio=8,
                 fixed_alpha=0.5,
                 degradation_threshold=0.3,
                 max_alpha=0.8):
        """
        初始化带空间注意力门控的上采样块（重构版）
        
        :param in_channels: 输入通道数
        :param out_channels: 输出通道数
        :param bilinear: 是否使用双线性插值
        :param use_gating: 是否使用门控（总开关）
        :param use_attention_gating: 是否使用有效区域注意力
        :param use_degradation_detection: 是否使用退化检测
        :param use_adaptive_control: 是否使用自适应控制
        :param reduction_ratio: 门控压缩比例
        :param fixed_alpha: 固定的退化抑制强度（自适应关闭时使用）
        :param degradation_threshold: 退化区域最小概率阈值
        :param max_alpha: 最大退化抑制强度
        """
        super().__init__()
        
        self.use_gating = use_gating
        self.use_attention_gating = use_attention_gating
        self.use_degradation_detection = use_degradation_detection
        self.use_adaptive_control = use_adaptive_control
        
        # 上采样方式
        if bilinear:
            self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
            self.conv = DoubleConv(in_channels, out_channels, in_channels // 2)
        else:
            self.up = nn.ConvTranspose2d(in_channels, in_channels // 2, kernel_size=2, stride=2)
            self.conv = DoubleConv(in_channels, out_channels)
        
        # 空间注意力门控
        if use_gating:
            # 门控通道数：in_channels//2 是上采样后的通道数
            # out_channels 是编码器特征的通道数（在 U-Net 中通常相等）
            self.gating = SpatialAttentionGating(
                in_channels=out_channels,           # 编码器特征通道数
                gating_channels=in_channels // 2,   # 解码器特征通道数
                reduction_ratio=reduction_ratio,
                use_attention_gating=use_attention_gating,
                use_degradation_detection=use_degradation_detection,
                use_adaptive_control=use_adaptive_control,
                fixed_alpha=fixed_alpha,
                degradation_threshold=degradation_threshold,
                max_alpha=max_alpha
            )
    
    def forward(self, x1, x2, return_gating_info=False):
        """
        前向传播
        
        :param x1: 解码器特征（来自上一层）
        :param x2: 编码器特征（跳跃连接）
        :param return_gating_info: 是否返回门控信息
        :return: 输出特征 + 门控信息（可选）
        """
        # 上采样 x1
        x1 = self.up(x1)
        
        # 调整 x1 的大小以匹配 x2
        diffY = x2.size()[2] - x1.size()[2]
        diffX = x2.size()[3] - x1.size()[3]
        
        x1 = F.pad(x1, [diffX // 2, diffX - diffX // 2,
                        diffY // 2, diffY - diffY // 2])
        
        # 应用空间注意力门控
        gating_info = None
        if self.use_gating:
            x2, gating_info = self.gating(x2, x1, return_detail=return_gating_info)
        
        # 拼接特征
        x = torch.cat([x2, x1], dim=1)
        
        # 双卷积
        x = self.conv(x)
        
        if return_gating_info:
            return x, gating_info
        return x


class ConvNeXtUNet(nn.Module):
    """
    ConvNeXt U-Net 生成器
    使用 ConvNeXt 作为编码器，增强全局上下文理解
    
    架构特点：
    1. ConvNeXt 编码器：类似 Transformer 的全局上下文理解
    2. 空间注意力门控：抑制退化区域干扰
    3. 语义分割辅助分支：识别关键语义区域
    
    解决的问题：
    - 天空误上草地绿（全局上下文增强）
    - 人脸染衣物色（全局上下文增强）
    - 划痕、霉斑影响（注意力门控）
    """
    
    def __init__(self, n_channels=1, n_classes=2, bilinear=True,
                 encoder_depths=[2, 2, 6, 2],
                 encoder_dims=[64, 128, 256, 512],
                 use_gating=True,
                 use_semantic_branch=True,
                 num_semantic_classes=4):
        """
        初始化 ConvNeXt U-Net
        
        :param n_channels: 输入通道数（默认 1，L 通道）
        :param n_classes: 输出通道数（默认 2，AB 通道）
        :param bilinear: 是否使用双线性插值
        :param encoder_depths: ConvNeXt 每个 stage 的 block 数量
        :param encoder_dims: ConvNeXt 每个 stage 的特征维度
        :param use_gating: 是否使用空间注意力门控
        :param use_semantic_branch: 是否使用语义分割辅助分支
        :param num_semantic_classes: 语义类别数量
        """
        super().__init__()
        
        self.n_channels = n_channels
        self.n_classes = n_classes
        self.bilinear = bilinear
        self.use_gating = use_gating
        self.use_semantic_branch = use_semantic_branch
        self.num_semantic_classes = num_semantic_classes
        
        # ConvNeXt 编码器
        self.encoder = ConvNeXtEncoder(
            in_channels=n_channels,
            depths=encoder_depths,
            dims=encoder_dims
        )
        
        # 语义分割辅助分支（从瓶颈层）
        if use_semantic_branch:
            # ConvNeXt 的瓶颈特征是 encoder_dims[-1]
            self.semantic_head = SemanticSegmentationHead(
                in_channels=encoder_dims[-1],
                num_classes=num_semantic_classes,
                upscale_factor=32  # 从 1/32 上采样到原始大小
            )
        
        # 解码器（带空间注意力门控）
        factor = 2 if bilinear else 1
        
        # 上采样块
        # ConvNeXt 的特征维度：
        # encoder_features[0]: 64, [1]: 128, [2]: 256, [3]: 512
        
        # 从瓶颈层（512）上采样
        self.up1 = GatedAttentionUp(
            encoder_dims[3], encoder_dims[2] // factor, bilinear, use_gating
        )
        
        self.up2 = GatedAttentionUp(
            encoder_dims[2], encoder_dims[1] // factor, bilinear, use_gating
        )
        
        self.up3 = GatedAttentionUp(
            encoder_dims[1], encoder_dims[0] // factor, bilinear, use_gating
        )
        
        # 最后一个上采样块：需要处理 ConvNeXt stem 层的 4x 下采样
        # 因此需要额外的上采样来恢复到原始大小
        self.up4 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True) if bilinear
            else nn.ConvTranspose2d(encoder_dims[0] // factor, encoder_dims[0] // factor, kernel_size=2, stride=2),
            DoubleConv(encoder_dims[0] // factor, encoder_dims[0] // 2)
        )
        
        # 输出层
        self.outc = OutConv(encoder_dims[0] // 2, n_classes)
        
        # 初始化权重
        self._initialize_weights()
    
    def _initialize_weights(self):
        """
        初始化模型权重
        """
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.LayerNorm):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, x, return_semantic=True, return_gating=False):
        """
        前向传播
        
        :param x: 输入图像 [B, 1, H, W]（L 通道）
        :param return_semantic: 是否返回语义分割结果
        :param return_gating: 是否返回门控信息
        :return: 输出字典
        """
        input_size = x.size()[2:]  # (H, W)
        
        # ConvNeXt 编码器
        # features[0]: [B, 64, H/4, W/4]
        # features[1]: [B, 128, H/8, W/8]
        # features[2]: [B, 256, H/16, W/16]
        # features[3]: [B, 512, H/32, W/32]
        features = self.encoder(x)
        
        # 语义分割分支
        semantic_logits = None
        semantic_probs = None
        if self.use_semantic_branch:
            semantic_logits = self.semantic_head(features[3], output_size=input_size)
            semantic_probs = F.softmax(semantic_logits, dim=1)
        
        # 解码器
        gating_infos = {}
        
        # 上采样 1: 从 1/32 到 1/16
        x, gate_info1 = self.up1(features[3], features[2], return_gating_info=True)
        if return_gating and gate_info1 is not None:
            gating_infos['up1'] = gate_info1
        
        # 上采样 2: 从 1/16 到 1/8
        x, gate_info2 = self.up2(x, features[1], return_gating_info=True)
        if return_gating and gate_info2 is not None:
            gating_infos['up2'] = gate_info2
        
        # 上采样 3: 从 1/8 到 1/4
        x, gate_info3 = self.up3(x, features[0], return_gating_info=True)
        if return_gating and gate_info3 is not None:
            gating_infos['up3'] = gate_info3
        
        # 上采样 4: 从 1/4 到原始大小
        x = self.up4(x)
        
        # 输出层
        logits = self.outc(x)
        output = torch.tanh(logits)
        
        # 构建返回值
        results = {'output': output}
        
        if return_semantic and semantic_logits is not None:
            results['semantic_logits'] = semantic_logits
            results['semantic_probs'] = semantic_probs
        
        if return_gating and len(gating_infos) > 0:
            results['gating_infos'] = gating_infos
        
        return results


class SwinUNet(nn.Module):
    """
    Swin Transformer U-Net 生成器
    使用 Swin Transformer 作为编码器，增强全局上下文理解
    
    架构特点：
    1. Swin Transformer 编码器：层次化、窗口注意力
    2. 空间注意力门控：抑制退化区域干扰
    3. 语义分割辅助分支：识别关键语义区域
    
    优势：
    - 更强的全局上下文理解
    - 层次化特征提取（类似 U-Net）
    - 高效的窗口注意力
    """
    
    def __init__(self, n_channels=1, n_classes=2, bilinear=True,
                 img_size=256, patch_size=4,
                 embed_dim=96, depths=[2, 2, 6, 2],
                 num_heads=[3, 6, 12, 24], window_size=7,
                 use_gating=True,
                 use_semantic_branch=True,
                 num_semantic_classes=4):
        """
        初始化 Swin U-Net
        
        :param n_channels: 输入通道数
        :param n_classes: 输出通道数
        :param bilinear: 是否使用双线性插值
        :param img_size: 输入图像大小
        :param patch_size: Patch 大小
        :param embed_dim: 嵌入维度
        :param depths: 每个 stage 的 block 数量
        :param num_heads: 每个 stage 的注意力头数量
        :param window_size: 窗口大小
        :param use_gating: 是否使用空间注意力门控
        :param use_semantic_branch: 是否使用语义分割辅助分支
        :param num_semantic_classes: 语义类别数量
        """
        super().__init__()
        
        self.n_channels = n_channels
        self.n_classes = n_classes
        self.bilinear = bilinear
        self.use_gating = use_gating
        self.use_semantic_branch = use_semantic_branch
        self.num_semantic_classes = num_semantic_classes
        
        # Swin Transformer 编码器
        self.encoder = SwinTransformerEncoder(
            in_channels=n_channels,
            img_size=img_size,
            patch_size=patch_size,
            embed_dim=embed_dim,
            depths=depths,
            num_heads=num_heads,
            window_size=window_size
        )
        
        # Swin Transformer 的特征维度
        # features[0]: 96, [1]: 192, [2]: 384, [3]: 768
        swin_dims = [embed_dim * (2 ** i) for i in range(4)]
        
        # 语义分割辅助分支
        if use_semantic_branch:
            self.semantic_head = SemanticSegmentationHead(
                in_channels=swin_dims[-1],
                num_classes=num_semantic_classes,
                upscale_factor=32
            )
        
        # 解码器（带空间注意力门控）
        factor = 2 if bilinear else 1
        
        self.up1 = GatedAttentionUp(
            swin_dims[3], swin_dims[2] // factor, bilinear, use_gating
        )
        
        self.up2 = GatedAttentionUp(
            swin_dims[2], swin_dims[1] // factor, bilinear, use_gating
        )
        
        self.up3 = GatedAttentionUp(
            swin_dims[1], swin_dims[0] // factor, bilinear, use_gating
        )
        
        # 最后一个上采样块（Swin 也是 4x stem 下采样）
        self.up4 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True) if bilinear
            else nn.ConvTranspose2d(swin_dims[0] // factor, swin_dims[0] // factor, kernel_size=2, stride=2),
            DoubleConv(swin_dims[0] // factor, swin_dims[0] // 2)
        )
        
        # 输出层
        self.outc = OutConv(swin_dims[0] // 2, n_classes)
        
        # 初始化权重
        self._initialize_weights()
    
    def _initialize_weights(self):
        """
        初始化模型权重
        """
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.LayerNorm):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, x, return_semantic=True, return_gating=False):
        """
        前向传播
        
        :param x: 输入图像 [B, 1, H, W]
        :param return_semantic: 是否返回语义分割
        :param return_gating: 是否返回门控信息
        :return: 输出字典
        """
        input_size = x.size()[2:]
        
        # Swin Transformer 编码器
        # features[0]: [B, 96, H/4, W/4]
        # features[1]: [B, 192, H/8, W/8]
        # features[2]: [B, 384, H/16, W/16]
        # features[3]: [B, 768, H/32, W/32]
        features = self.encoder(x)
        
        # 语义分割分支
        semantic_logits = None
        semantic_probs = None
        if self.use_semantic_branch:
            semantic_logits = self.semantic_head(features[3], output_size=input_size)
            semantic_probs = F.softmax(semantic_logits, dim=1)
        
        # 解码器
        gating_infos = {}
        
        x, gate_info1 = self.up1(features[3], features[2], return_gating_info=True)
        if return_gating and gate_info1 is not None:
            gating_infos['up1'] = gate_info1
        
        x, gate_info2 = self.up2(x, features[1], return_gating_info=True)
        if return_gating and gate_info2 is not None:
            gating_infos['up2'] = gate_info2
        
        x, gate_info3 = self.up3(x, features[0], return_gating_info=True)
        if return_gating and gate_info3 is not None:
            gating_infos['up3'] = gate_info3
        
        x = self.up4(x)
        
        # 输出层
        logits = self.outc(x)
        output = torch.tanh(logits)
        
        # 构建返回值
        results = {'output': output}
        
        if return_semantic and semantic_logits is not None:
            results['semantic_logits'] = semantic_logits
            results['semantic_probs'] = semantic_probs
        
        if return_gating and len(gating_infos) > 0:
            results['gating_infos'] = gating_infos
        
        return results


def get_encoder_config(encoder_type, model_size='base'):
    """
    获取预设的编码器配置
    
    :param encoder_type: 编码器类型 ('convnext' 或 'swin')
    :param model_size: 模型大小 ('tiny', 'small', 'base', 'large')
    :return: 配置字典
    """
    if encoder_type == 'convnext':
        configs = {
            'tiny': {'depths': [3, 3, 9, 3], 'dims': [96, 192, 384, 768]},
            'small': {'depths': [3, 3, 27, 3], 'dims': [96, 192, 384, 768]},
            'base': {'depths': [3, 3, 27, 3], 'dims': [128, 256, 512, 1024]},
            'large': {'depths': [3, 3, 27, 3], 'dims': [192, 384, 768, 1536]},
        }
    elif encoder_type == 'swin':
        configs = {
            'tiny': {'embed_dim': 96, 'depths': [2, 2, 6, 2], 'num_heads': [3, 6, 12, 24]},
            'small': {'embed_dim': 96, 'depths': [2, 2, 18, 2], 'num_heads': [3, 6, 12, 24]},
            'base': {'embed_dim': 128, 'depths': [2, 2, 18, 2], 'num_heads': [4, 8, 16, 32]},
            'large': {'embed_dim': 192, 'depths': [2, 2, 18, 2], 'num_heads': [6, 12, 24, 48]},
        }
    else:
        raise ValueError(f"Unknown encoder type: {encoder_type}")
    
    return configs.get(model_size, configs['base'])
