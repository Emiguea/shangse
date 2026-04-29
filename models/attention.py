import torch
import torch.nn as nn
import torch.nn.functional as F


class ChannelAttention(nn.Module):
    """
    通道注意力模块
    学习每个通道的重要性权重
    """
    
    def __init__(self, in_channels, reduction=16):
        """
        初始化通道注意力模块
        :param in_channels: 输入通道数
        :param reduction: 压缩比例，用于减少参数量
        """
        super(ChannelAttention, self).__init__()
        
        # 全局平均池化和全局最大池化
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        
        # 共享的MLP层
        self.mlp = nn.Sequential(
            nn.Conv2d(in_channels, in_channels // reduction, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels // reduction, in_channels, kernel_size=1, bias=False)
        )
        
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x):
        """
        前向传播
        :param x: 输入特征图 [B, C, H, W]
        :return: 注意力加权后的特征图 [B, C, H, W]
        """
        # 计算平均池化和最大池化的注意力
        avg_out = self.mlp(self.avg_pool(x))
        max_out = self.mlp(self.max_pool(x))
        
        # 融合两种注意力
        attention = self.sigmoid(avg_out + max_out)
        
        # 应用注意力
        return x * attention


class SpatialAttention(nn.Module):
    """
    空间注意力模块
    学习每个空间位置的重要性权重
    """
    
    def __init__(self, kernel_size=7):
        """
        初始化空间注意力模块
        :param kernel_size: 卷积核大小
        """
        super(SpatialAttention, self).__init__()
        
        assert kernel_size in (3, 7), 'kernel size must be 3 or 7'
        padding = 3 if kernel_size == 7 else 1
        
        # 沿着通道维度进行平均池化和最大池化
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x):
        """
        前向传播
        :param x: 输入特征图 [B, C, H, W]
        :return: 注意力加权后的特征图 [B, C, H, W]
        """
        # 沿着通道维度计算平均池化和最大池化
        avg_out = torch.mean(x, dim=1, keepdim=True)  # [B, 1, H, W]
        max_out, _ = torch.max(x, dim=1, keepdim=True)  # [B, 1, H, W]
        
        # 拼接
        concat = torch.cat([avg_out, max_out], dim=1)  # [B, 2, H, W]
        
        # 计算空间注意力
        attention = self.sigmoid(self.conv(concat))  # [B, 1, H, W]
        
        # 应用注意力
        return x * attention


class CBAM(nn.Module):
    """
    CBAM (Convolutional Block Attention Module)
    结合通道注意力和空间注意力的注意力模块
    """
    
    def __init__(self, in_channels, reduction=16, kernel_size=7):
        """
        初始化CBAM模块
        :param in_channels: 输入通道数
        :param reduction: 通道注意力的压缩比例
        :param kernel_size: 空间注意力的卷积核大小
        """
        super(CBAM, self).__init__()
        
        self.channel_attention = ChannelAttention(in_channels, reduction)
        self.spatial_attention = SpatialAttention(kernel_size)
    
    def forward(self, x):
        """
        前向传播
        :param x: 输入特征图 [B, C, H, W]
        :return: 注意力加权后的特征图 [B, C, H, W]
        """
        # 先应用通道注意力，再应用空间注意力
        x = self.channel_attention(x)
        x = self.spatial_attention(x)
        return x


class SelfAttention(nn.Module):
    """
    自注意力模块（Non-Local）
    用于捕获长距离依赖关系
    """
    
    def __init__(self, in_channels, reduction=8):
        """
        初始化自注意力模块
        :param in_channels: 输入通道数
        :param reduction: 压缩比例
        """
        super(SelfAttention, self).__init__()
        
        self.in_channels = in_channels
        self.inter_channels = in_channels // reduction
        
        # Query, Key, Value 投影
        self.query = nn.Conv2d(in_channels, self.inter_channels, kernel_size=1)
        self.key = nn.Conv2d(in_channels, self.inter_channels, kernel_size=1)
        self.value = nn.Conv2d(in_channels, self.inter_channels, kernel_size=1)
        
        # 输出投影
        self.out = nn.Conv2d(self.inter_channels, in_channels, kernel_size=1)
        
        # 可学习的缩放参数
        self.gamma = nn.Parameter(torch.zeros(1))
        
        # softmax
        self.softmax = nn.Softmax(dim=-1)
    
    def forward(self, x):
        """
        前向传播
        :param x: 输入特征图 [B, C, H, W]
        :return: 自注意力加权后的特征图 [B, C, H, W]
        """
        batch_size, C, H, W = x.size()
        
        # 计算Query, Key, Value
        query = self.query(x).view(batch_size, self.inter_channels, -1)  # [B, C', H*W]
        query = query.permute(0, 2, 1)  # [B, H*W, C']
        
        key = self.key(x).view(batch_size, self.inter_channels, -1)  # [B, C', H*W]
        
        value = self.value(x).view(batch_size, self.inter_channels, -1)  # [B, C', H*W]
        value = value.permute(0, 2, 1)  # [B, H*W, C']
        
        # 计算注意力权重
        attention = torch.bmm(query, key)  # [B, H*W, H*W]
        attention = self.softmax(attention)
        
        # 应用注意力
        out = torch.bmm(attention, value)  # [B, H*W, C']
        out = out.permute(0, 2, 1).contiguous()  # [B, C', H*W]
        out = out.view(batch_size, self.inter_channels, H, W)  # [B, C', H, W]
        
        # 输出投影
        out = self.out(out)
        
        # 残差连接
        out = self.gamma * out + x
        
        return out


class SemanticAwareAttention(nn.Module):
    """
    语义感知注意力模块
    结合语义分割信息和空间注意力，让模型关注特定的语义区域
    """
    
    def __init__(self, in_channels, num_semantic_classes=4):
        """
        初始化语义感知注意力模块
        :param in_channels: 输入特征图通道数
        :param num_semantic_classes: 语义类别数量（如：天空、草地、人脸、其他）
        """
        super(SemanticAwareAttention, self).__init__()
        
        self.in_channels = in_channels
        self.num_semantic_classes = num_semantic_classes
        
        # 语义特征投影：将语义分割图投影到特征空间
        self.semantic_proj = nn.Sequential(
            nn.Conv2d(num_semantic_classes, in_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True)
        )
        
        # 注意力门控：结合原始特征和语义特征
        self.attention_gate = nn.Sequential(
            nn.Conv2d(in_channels * 2, in_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels, 1, kernel_size=1),
            nn.Sigmoid()
        )
        
        # 类别特定的自适应权重
        self.class_weights = nn.Parameter(torch.ones(num_semantic_classes))
    
    def forward(self, x, semantic_map):
        """
        前向传播
        :param x: 输入特征图 [B, C, H, W]
        :param semantic_map: 语义分割图 [B, num_classes, H', W'] 或 one-hot 编码
        :return: 语义感知注意力加权后的特征图 [B, C, H, W]
        """
        batch_size, C, H, W = x.size()
        
        # 调整语义图的大小以匹配特征图
        if semantic_map.size()[2:] != (H, W):
            semantic_map = F.interpolate(
                semantic_map, 
                size=(H, W), 
                mode='bilinear', 
                align_corners=False
            )
        
        # 应用类别权重
        weighted_semantic = semantic_map * self.class_weights.view(1, -1, 1, 1)
        
        # 投影语义特征
        semantic_feat = self.semantic_proj(weighted_semantic)
        
        # 拼接原始特征和语义特征
        concat = torch.cat([x, semantic_feat], dim=1)
        
        # 计算注意力权重
        attention = self.attention_gate(concat)
        
        # 应用注意力
        out = x * attention
        
        return out, attention


class SemanticSegmentationHead(nn.Module):
    """
    语义分割头
    从U-Net的特征中预测语义分割图
    用于识别天空、草地、人脸等语义区域
    """
    
    def __init__(self, in_channels, num_classes=4, upscale_factor=16):
        """
        初始化语义分割头
        :param in_channels: 输入特征通道数（通常是瓶颈层的通道数）
        :param num_classes: 语义类别数量
        :param upscale_factor: 上采样因子，用于恢复到原始图像大小
        """
        super(SemanticSegmentationHead, self).__init__()
        
        self.num_classes = num_classes
        
        # 分割头
        self.conv1 = nn.Conv2d(in_channels, 256, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(256)
        self.relu = nn.ReLU(inplace=True)
        
        self.conv2 = nn.Conv2d(256, 128, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(128)
        
        # 输出层
        self.out_conv = nn.Conv2d(128, num_classes, kernel_size=1)
        
        # 上采样
        self.upscale_factor = upscale_factor
        if upscale_factor > 1:
            self.upsample = nn.Upsample(
                scale_factor=upscale_factor, 
                mode='bilinear', 
                align_corners=False
            )
        else:
            self.upsample = None
    
    def forward(self, x, output_size=None):
        """
        前向传播
        :param x: 输入特征图 [B, C, H, W]
        :param output_size: 输出大小（可选）
        :return: 语义分割图 [B, num_classes, H', W']
        """
        # 特征提取
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.relu(self.bn2(self.conv2(x)))
        
        # 输出logits
        logits = self.out_conv(x)
        
        # 上采样
        if self.upsample is not None:
            logits = self.upsample(logits)
        
        # 如果指定了输出大小，进一步调整
        if output_size is not None and logits.size()[2:] != output_size:
            logits = F.interpolate(
                logits, 
                size=output_size, 
                mode='bilinear', 
                align_corners=False
            )
        
        return logits
    
    def predict(self, x, output_size=None):
        """
        预测语义分割（带softmax）
        :param x: 输入特征图
        :param output_size: 输出大小
        :return: 概率图 [B, num_classes, H, W]
        """
        logits = self.forward(x, output_size)
        probs = F.softmax(logits, dim=1)
        return probs


# 语义类别定义
SEMANTIC_CLASSES = {
    0: 'other',      # 其他区域
    1: 'sky',        # 天空
    2: 'grass',      # 草地/植被
    3: 'face'        # 人脸
}

# 各类别的推荐颜色（用于可视化）
SEMANTIC_COLORS = {
    0: [128, 128, 128],   # 灰色 - 其他
    1: [135, 206, 235],   # 天蓝色 - 天空
    2: [34, 139, 34],     # 绿色 - 草地
    3: [255, 192, 203]    # 粉色 - 人脸
}


def decode_semantic_map(semantic_map, colors=None):
    """
    将语义分割图解码为彩色可视化图像
    :param semantic_map: 语义分割图 [B, num_classes, H, W] 或 [B, H, W]
    :param colors: 各类别的颜色
    :return: 彩色可视化图像 [B, 3, H, W]
    """
    if colors is None:
        colors = SEMANTIC_COLORS
    
    # 转换为numpy
    if isinstance(semantic_map, torch.Tensor):
        semantic_map = semantic_map.cpu().numpy()
    
    batch_size = semantic_map.shape[0]
    
    # 如果是one-hot编码，转换为类别索引
    if semantic_map.ndim == 4:
        semantic_map = np.argmax(semantic_map, axis=1)  # [B, H, W]
    
    # 创建彩色图像
    color_maps = []
    for i in range(batch_size):
        h, w = semantic_map[i].shape
        color_map = np.zeros((h, w, 3), dtype=np.uint8)
        
        for class_idx, color in colors.items():
            mask = semantic_map[i] == class_idx
            color_map[mask] = color
        
        color_maps.append(color_map)
    
    return np.array(color_maps)


def get_semantic_attention_masks(semantic_probs, class_indices=None):
    """
    从语义概率图获取各类别的注意力掩码
    :param semantic_probs: 语义概率图 [B, num_classes, H, W]
    :param class_indices: 要获取的类别索引列表（默认全部）
    :return: 各类别的注意力掩码字典
    """
    if class_indices is None:
        class_indices = list(range(semantic_probs.shape[1]))
    
    attention_masks = {}
    
    for class_idx in class_indices:
        # 获取该类别的概率图作为注意力掩码
        mask = semantic_probs[:, class_idx:class_idx+1, :, :]  # [B, 1, H, W]
        class_name = SEMANTIC_CLASSES.get(class_idx, f'class_{class_idx}')
        attention_masks[class_name] = mask
    
    return attention_masks
