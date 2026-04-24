import torch
import torch.nn as nn
import torch.nn.functional as F

from models.attention import (CBAM, SemanticAwareAttention,
                               SemanticSegmentationHead)
from models.generator import DoubleConv, Down, OutConv, Up


class AttentionDoubleConv(nn.Module):
    """
    带注意力的双卷积块
    在双卷积后添加CBAM注意力模块
    """
    
    def __init__(self, in_channels, out_channels, mid_channels=None, use_attention=True):
        """
        初始化带注意力的双卷积块
        :param in_channels: 输入通道数
        :param out_channels: 输出通道数
        :param mid_channels: 中间通道数
        :param use_attention: 是否使用注意力
        """
        super().__init__()
        
        self.use_attention = use_attention
        
        # 双卷积
        self.double_conv = DoubleConv(in_channels, out_channels, mid_channels)
        
        # 注意力模块
        if use_attention:
            self.attention = CBAM(out_channels)
    
    def forward(self, x):
        """前向传播"""
        x = self.double_conv(x)
        if self.use_attention:
            x = self.attention(x)
        return x


class AttentionDown(nn.Module):
    """
    带注意力的下采样块
    """
    
    def __init__(self, in_channels, out_channels, use_attention=True):
        """
        初始化带注意力的下采样块
        :param in_channels: 输入通道数
        :param out_channels: 输出通道数
        :param use_attention: 是否使用注意力
        """
        super().__init__()
        
        self.maxpool_conv = nn.Sequential(
            nn.MaxPool2d(2),
            AttentionDoubleConv(in_channels, out_channels, use_attention=use_attention)
        )
    
    def forward(self, x):
        """前向传播"""
        return self.maxpool_conv(x)


class AttentionUp(nn.Module):
    """
    带注意力的上采样块
    支持语义感知注意力
    """
    
    def __init__(self, in_channels, out_channels, bilinear=True, 
                 use_attention=True, use_semantic_attention=False,
                 num_semantic_classes=4):
        """
        初始化带注意力的上采样块
        :param in_channels: 输入通道数
        :param out_channels: 输出通道数
        :param bilinear: 是否使用双线性插值
        :param use_attention: 是否使用CBAM注意力
        :param use_semantic_attention: 是否使用语义感知注意力
        :param num_semantic_classes: 语义类别数量
        """
        super().__init__()
        
        self.use_attention = use_attention
        self.use_semantic_attention = use_semantic_attention
        
        # 上采样方式
        if bilinear:
            self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
            self.conv = AttentionDoubleConv(in_channels, out_channels, in_channels // 2, 
                                             use_attention=use_attention)
        else:
            self.up = nn.ConvTranspose2d(in_channels, in_channels // 2, kernel_size=2, stride=2)
            self.conv = AttentionDoubleConv(in_channels, out_channels, use_attention=use_attention)
        
        # 语义感知注意力
        if use_semantic_attention:
            self.semantic_attention = SemanticAwareAttention(out_channels, num_semantic_classes)
    
    def forward(self, x1, x2, semantic_map=None):
        """
        前向传播
        :param x1: 解码器的特征（来自上一层）
        :param x2: 编码器的特征（跳跃连接）
        :param semantic_map: 语义分割图（可选，用于语义感知注意力）
        """
        # 上采样x1
        x1 = self.up(x1)
        
        # 调整x1的大小以匹配x2
        diffY = x2.size()[2] - x1.size()[2]
        diffX = x2.size()[3] - x1.size()[3]
        
        x1 = F.pad(x1, [diffX // 2, diffX - diffX // 2,
                        diffY // 2, diffY - diffY // 2])
        
        # 拼接特征
        x = torch.cat([x2, x1], dim=1)
        
        # 应用双卷积和注意力
        x = self.conv(x)
        
        # 应用语义感知注意力（如果提供了语义图）
        attention_weights = None
        if self.use_semantic_attention and semantic_map is not None:
            x, attention_weights = self.semantic_attention(x, semantic_map)
        
        return x, attention_weights


class AttentionUNetGenerator(nn.Module):
    """
    带注意力的U-Net生成器模型
    支持空间注意力和语义分割辅助分支
    """
    
    def __init__(self, n_channels=1, n_classes=2, bilinear=True,
                 use_attention=True, use_semantic_branch=True,
                 num_semantic_classes=4, use_semantic_attention=True):
        """
        初始化带注意力的U-Net生成器
        :param n_channels: 输入通道数，默认为1（L通道）
        :param n_classes: 输出通道数，默认为2（AB通道）
        :param bilinear: 是否使用双线性插值上采样
        :param use_attention: 是否使用CBAM注意力
        :param use_semantic_branch: 是否使用语义分割辅助分支
        :param num_semantic_classes: 语义类别数量
        :param use_semantic_attention: 在上采样阶段是否使用语义感知注意力
        """
        super(AttentionUNetGenerator, self).__init__()
        
        self.n_channels = n_channels
        self.n_classes = n_classes
        self.bilinear = bilinear
        self.use_attention = use_attention
        self.use_semantic_branch = use_semantic_branch
        self.num_semantic_classes = num_semantic_classes
        self.use_semantic_attention = use_semantic_attention
        
        # 编码器（下采样路径）
        self.inc = AttentionDoubleConv(n_channels, 64, use_attention=use_attention)
        self.down1 = AttentionDown(64, 128, use_attention=use_attention)
        self.down2 = AttentionDown(128, 256, use_attention=use_attention)
        self.down3 = AttentionDown(256, 512, use_attention=use_attention)
        
        # 瓶颈层
        factor = 2 if bilinear else 1
        self.down4 = AttentionDown(512, 1024 // factor, use_attention=use_attention)
        
        # 语义分割辅助分支
        if use_semantic_branch:
            self.semantic_head = SemanticSegmentationHead(
                in_channels=1024 // factor,
                num_classes=num_semantic_classes,
                upscale_factor=16  # 从1/16上采样到原始大小
            )
        
        # 解码器（上采样路径）
        # 只有最后几层使用语义感知注意力，因为需要语义图的分辨率匹配
        self.up1 = AttentionUp(1024, 512 // factor, bilinear, use_attention,
                                use_semantic_attention=False)
        self.up2 = AttentionUp(512, 256 // factor, bilinear, use_attention,
                                use_semantic_attention=False)
        self.up3 = AttentionUp(256, 128 // factor, bilinear, use_attention,
                                use_semantic_attention=use_semantic_attention,
                                num_semantic_classes=num_semantic_classes)
        self.up4 = AttentionUp(128, 64, bilinear, use_attention,
                                use_semantic_attention=use_semantic_attention,
                                num_semantic_classes=num_semantic_classes)
        
        # 输出层
        self.outc = OutConv(64, n_classes)
        
        # 初始化权重
        self._initialize_weights()
    
    def _initialize_weights(self):
        """
        初始化模型权重
        使用He初始化方法，适合ReLU激活函数
        """
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, x, return_semantic=True, return_attention=False):
        """
        前向传播
        :param x: 输入张量，形状为[batch_size, 1, height, width]，对应L通道
        :param return_semantic: 是否返回语义分割结果
        :param return_attention: 是否返回注意力权重
        :return: 
            - output: AB通道输出
            - semantic_logits: 语义分割logits（可选）
            - attention_weights: 注意力权重字典（可选）
        """
        input_size = x.size()[2:]  # (H, W)
        
        # 编码器路径
        x1 = self.inc(x)      # [B, 64, H, W]
        x2 = self.down1(x1)   # [B, 128, H/2, W/2]
        x3 = self.down2(x2)   # [B, 256, H/4, W/4]
        x4 = self.down3(x3)   # [B, 512, H/8, W/8]
        x5 = self.down4(x4)   # [B, 1024//factor, H/16, W/16]
        
        # 语义分割分支
        semantic_logits = None
        semantic_probs = None
        if self.use_semantic_branch:
            semantic_logits = self.semantic_head(x5, output_size=input_size)
            semantic_probs = F.softmax(semantic_logits, dim=1)
        
        # 解码器路径
        attention_weights = {}
        
        x, attn1 = self.up1(x5, x4, semantic_map=semantic_probs)
        if return_attention and attn1 is not None:
            attention_weights['up1'] = attn1
        
        x, attn2 = self.up2(x, x3, semantic_map=semantic_probs)
        if return_attention and attn2 is not None:
            attention_weights['up2'] = attn2
        
        x, attn3 = self.up3(x, x2, semantic_map=semantic_probs)
        if return_attention and attn3 is not None:
            attention_weights['up3'] = attn3
        
        x, attn4 = self.up4(x, x1, semantic_map=semantic_probs)
        if return_attention and attn4 is not None:
            attention_weights['up4'] = attn4
        
        # 输出层
        logits = self.outc(x)
        output = torch.tanh(logits)
        
        # 构建返回值
        results = {'output': output}
        
        if return_semantic and semantic_logits is not None:
            results['semantic_logits'] = semantic_logits
            results['semantic_probs'] = semantic_probs
        
        if return_attention and len(attention_weights) > 0:
            results['attention_weights'] = attention_weights
        
        return results
    
    def predict_color(self, x):
        """
        仅预测颜色（用于推理）
        :param x: 输入L通道
        :return: AB通道输出
        """
        results = self.forward(x, return_semantic=False, return_attention=False)
        return results['output']
    
    def get_features(self, x):
        """
        获取中间特征图，用于可视化或特征分析
        :param x: 输入张量
        :return: 包含各层特征的字典
        """
        features = {}
        
        # 编码器路径
        x1 = self.inc(x)
        features['inc'] = x1
        
        x2 = self.down1(x1)
        features['down1'] = x2
        
        x3 = self.down2(x2)
        features['down2'] = x3
        
        x4 = self.down3(x3)
        features['down3'] = x4
        
        x5 = self.down4(x4)
        features['down4'] = x5
        
        # 语义分割分支
        if self.use_semantic_branch:
            input_size = x.size()[2:]
            semantic_logits = self.semantic_head(x5, output_size=input_size)
            semantic_probs = F.softmax(semantic_logits, dim=1)
            features['semantic_logits'] = semantic_logits
            features['semantic_probs'] = semantic_probs
        else:
            semantic_probs = None
        
        # 解码器路径
        x, _ = self.up1(x5, x4, semantic_map=semantic_probs)
        features['up1'] = x
        
        x, _ = self.up2(x, x3, semantic_map=semantic_probs)
        features['up2'] = x
        
        x, _ = self.up3(x, x2, semantic_map=semantic_probs)
        features['up3'] = x
        
        x, _ = self.up4(x, x1, semantic_map=semantic_probs)
        features['up4'] = x
        
        # 输出
        logits = self.outc(x)
        output = torch.tanh(logits)
        features['output'] = output
        
        return features
