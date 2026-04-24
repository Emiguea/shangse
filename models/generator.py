import torch
import torch.nn as nn
import torch.nn.functional as F


class DoubleConv(nn.Module):
    """
    双卷积块：包含两个卷积层，每个卷积层后接BatchNorm和ReLU
    这是U-Net的基本构建块
    """
    
    def __init__(self, in_channels, out_channels, mid_channels=None):
        """
        初始化双卷积块
        :param in_channels: 输入通道数
        :param out_channels: 输出通道数
        :param mid_channels: 中间通道数，默认为out_channels
        """
        super().__init__()
        if not mid_channels:
            mid_channels = out_channels
        
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
    
    def forward(self, x):
        """前向传播"""
        return self.double_conv(x)


class Down(nn.Module):
    """
    下采样块：包含最大池化层和双卷积块
    用于编码器部分，逐步降低空间维度，增加通道数
    """
    
    def __init__(self, in_channels, out_channels):
        """
        初始化下采样块
        :param in_channels: 输入通道数
        :param out_channels: 输出通道数
        """
        super().__init__()
        self.maxpool_conv = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv(in_channels, out_channels)
        )
    
    def forward(self, x):
        """前向传播"""
        return self.maxpool_conv(x)


class Up(nn.Module):
    """
    上采样块：包含上采样层和双卷积块
    用于解码器部分，逐步恢复空间维度，减少通道数
    同时包含跳跃连接，将编码器的特征与解码器的特征拼接
    """
    
    def __init__(self, in_channels, out_channels, bilinear=True):
        """
        初始化上采样块
        :param in_channels: 输入通道数
        :param out_channels: 输出通道数
        :param bilinear: 是否使用双线性插值上采样，否则使用转置卷积
        """
        super().__init__()
        
        # 上采样方式
        if bilinear:
            # 使用双线性插值
            self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
            self.conv = DoubleConv(in_channels, out_channels, in_channels // 2)
        else:
            # 使用转置卷积
            self.up = nn.ConvTranspose2d(in_channels, in_channels // 2, kernel_size=2, stride=2)
            self.conv = DoubleConv(in_channels, out_channels)
    
    def forward(self, x1, x2):
        """
        前向传播
        :param x1: 解码器的特征（来自上一层）
        :param x2: 编码器的特征（跳跃连接）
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
        
        # 应用双卷积
        return self.conv(x)


class OutConv(nn.Module):
    """
    输出卷积层：将特征映射转换为最终输出
    """
    
    def __init__(self, in_channels, out_channels):
        """
        初始化输出卷积层
        :param in_channels: 输入通道数
        :param out_channels: 输出通道数
        """
        super(OutConv, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)
    
    def forward(self, x):
        """前向传播"""
        return self.conv(x)


class UNetGenerator(nn.Module):
    """
    U-Net生成器模型
    用于图像上色任务：输入L通道，输出AB通道
    采用经典的U-Net结构，包含编码器和解码器，以及跳跃连接
    """
    
    def __init__(self, n_channels=1, n_classes=2, bilinear=True):
        """
        初始化U-Net生成器
        :param n_channels: 输入通道数，默认为1（L通道）
        :param n_classes: 输出通道数，默认为2（AB通道）
        :param bilinear: 是否使用双线性插值上采样
        """
        super(UNetGenerator, self).__init__()
        self.n_channels = n_channels
        self.n_classes = n_classes
        self.bilinear = bilinear
        
        # 编码器（下采样路径）
        self.inc = DoubleConv(n_channels, 64)
        self.down1 = Down(64, 128)
        self.down2 = Down(128, 256)
        self.down3 = Down(256, 512)
        
        # 瓶颈层
        factor = 2 if bilinear else 1
        self.down4 = Down(512, 1024 // factor)
        
        # 解码器（上采样路径）
        self.up1 = Up(1024, 512 // factor, bilinear)
        self.up2 = Up(512, 256 // factor, bilinear)
        self.up3 = Up(256, 128 // factor, bilinear)
        self.up4 = Up(128, 64, bilinear)
        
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
    
    def forward(self, x):
        """
        前向传播
        :param x: 输入张量，形状为[batch_size, 1, height, width]，对应L通道
        :return: 输出张量，形状为[batch_size, 2, height, width]，对应AB通道
        """
        # 编码器路径
        x1 = self.inc(x)      # [B, 64, H, W]
        x2 = self.down1(x1)   # [B, 128, H/2, W/2]
        x3 = self.down2(x2)   # [B, 256, H/4, W/4]
        x4 = self.down3(x3)   # [B, 512, H/8, W/8]
        x5 = self.down4(x4)   # [B, 1024//factor, H/16, W/16]
        
        # 解码器路径，包含跳跃连接
        x = self.up1(x5, x4)  # [B, 512//factor, H/8, W/8]
        x = self.up2(x, x3)   # [B, 256//factor, H/4, W/4]
        x = self.up3(x, x2)   # [B, 128//factor, H/2, W/2]
        x = self.up4(x, x1)   # [B, 64, H, W]
        
        # 输出层，使用tanh激活函数将输出限制在[-1, 1]范围内
        logits = self.outc(x)  # [B, 2, H, W]
        output = torch.tanh(logits)
        
        return output
    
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
        
        # 解码器路径
        x = self.up1(x5, x4)
        features['up1'] = x
        
        x = self.up2(x, x3)
        features['up2'] = x
        
        x = self.up3(x, x2)
        features['up3'] = x
        
        x = self.up4(x, x1)
        features['up4'] = x
        
        # 输出
        logits = self.outc(x)
        output = torch.tanh(logits)
        features['output'] = output
        
        return features
