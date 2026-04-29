"""
高级编码器和注意力门控模块
用于提升图像上色的准确率和全局上下文理解

包含：
1. SpatialAttentionGating - 空间注意力门控（用于跳跃连接）
2. ConvNeXtBlock - ConvNeXt 块
3. ConvNeXtEncoder - ConvNeXt 编码器
4. SwinTransformerBlock - Swin Transformer 块
5. SwinTransformerEncoder - Swin Transformer 编码器
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class SpatialAttentionGating(nn.Module):
    """
    空间注意力门控模块
    用于解码器跳跃连接处，抑制划痕、霉斑等退化区域干扰，聚焦有效语义区域上色
    
    工作原理：
    1. 对编码器特征（跳跃连接）和解码器特征进行门控
    2. 学习识别"有效区域"和"退化区域"
    3. 抑制退化区域的特征传播，增强有效区域
    
    解决的问题：
    - 天空误上草地绿
    - 人脸染衣物色
    - 划痕、霉斑等退化区域影响上色结果
    """
    
    def __init__(self, in_channels, gating_channels, reduction_ratio=8):
        """
        初始化空间注意力门控
        
        :param in_channels: 编码器特征通道数（跳跃连接）
        :param gating_channels: 解码器特征通道数
        :param reduction_ratio: 压缩比例，用于减少参数量
        """
        super(SpatialAttentionGating, self).__init__()
        
        # 编码器特征的变换
        self.W_x = nn.Conv2d(in_channels, in_channels // reduction_ratio, kernel_size=1)
        self.W_g = nn.Conv2d(gating_channels, in_channels // reduction_ratio, kernel_size=1)
        
        # 注意力门控
        self.attention = nn.Sequential(
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels // reduction_ratio, 1, kernel_size=1),
            nn.Sigmoid()
        )
        
        # 可选：退化区域检测模块
        # 学习识别高对比度、高频的退化区域（划痕、霉斑）
        self.degradation_detector = nn.Sequential(
            nn.Conv2d(in_channels, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 1, kernel_size=1),
            nn.Sigmoid()
        )
        
        # 可学习的权重参数
        self.alpha = nn.Parameter(torch.tensor(0.5))  # 退化区域抑制权重
    
    def forward(self, x, g):
        """
        前向传播
        
        :param x: 编码器特征（跳跃连接）[B, C, H, W]
        :param g: 解码器特征（来自上一层）[B, C', H, W]
        :return: 门控后的特征 + 注意力权重
        """
        # 调整 g 的大小以匹配 x
        if g.size()[2:] != x.size()[2:]:
            g = F.interpolate(g, size=x.size()[2:], mode='bilinear', align_corners=False)
        
        # 特征变换
        x1 = self.W_x(x)
        g1 = self.W_g(g)
        
        # 计算注意力权重
        attention = self.attention(x1 + g1)  # [B, 1, H, W]
        
        # 检测退化区域
        degradation_mask = self.degradation_detector(x)  # [B, 1, H, W]
        
        # 组合注意力：增强有效区域，抑制退化区域
        # attention 表示有效区域的注意力
        # degradation_mask 表示退化区域的概率
        combined_attention = attention * (1 - self.alpha * degradation_mask)
        
        # 应用门控
        gated_x = x * combined_attention
        
        return gated_x, {
            'attention': attention,
            'degradation_mask': degradation_mask,
            'combined_attention': combined_attention
        }


class LayerNorm(nn.Module):
    """
    LayerNorm 层
    支持指定维度的归一化
    """
    
    def __init__(self, normalized_shape, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))
        self.eps = eps
        self.normalized_shape = (normalized_shape,)
    
    def forward(self, x):
        u = x.mean(1, keepdim=True)
        s = (x - u).pow(2).mean(1, keepdim=True)
        x = (x - u) / torch.sqrt(s + self.eps)
        x = self.weight[:, None, None] * x + self.bias[:, None, None]
        return x


class ConvNeXtBlock(nn.Module):
    """
    ConvNeXt Block
    参考论文：A ConvNet for the 2020s
    
    结构：
    depthwise conv (7x7) -> layer norm -> pointwise conv (1x1) -> GELU -> pointwise conv (1x1)
    
    优势：
    - 比传统卷积有更强的全局上下文理解
    - 类似 Transformer 的设计，但保持卷积的高效性
    - 减少跨域污染（天空误上草地绿等）
    """
    
    def __init__(self, dim, layer_scale_init_value=1e-6):
        """
        初始化 ConvNeXt Block
        
        :param dim: 特征维度
        :param layer_scale_init_value: LayerScale 初始值
        """
        super().__init__()
        
        # Depthwise 卷积 (7x7)
        self.dwconv = nn.Conv2d(dim, dim, kernel_size=7, padding=3, groups=dim)
        
        # LayerNorm
        self.norm = LayerNorm(dim, eps=1e-6)
        
        # Pointwise 卷积
        self.pwconv1 = nn.Linear(dim, 4 * dim)
        
        # 激活函数
        self.gelu = nn.GELU()
        
        # Pointwise 卷积（投影回原始维度）
        self.pwconv2 = nn.Linear(4 * dim, dim)
        
        # LayerScale（可选的可学习缩放）
        self.gamma = nn.Parameter(
            layer_scale_init_value * torch.ones(dim),
            requires_grad=True
        ) if layer_scale_init_value > 0 else None
    
    def forward(self, x):
        """
        前向传播
        
        :param x: 输入特征 [B, C, H, W]
        :return: 输出特征 [B, C, H, W]
        """
        input = x
        
        # Depthwise 卷积
        x = self.dwconv(x)
        
        # LayerNorm
        x = self.norm(x)
        
        # 调整维度以适配 Linear 层
        x = x.permute(0, 2, 3, 1)  # [B, H, W, C]
        
        # Pointwise 卷积 1
        x = self.pwconv1(x)
        
        # GELU 激活
        x = self.gelu(x)
        
        # Pointwise 卷积 2
        x = self.pwconv2(x)
        
        # LayerScale
        if self.gamma is not None:
            x = self.gamma * x
        
        # 调整维度回原来的顺序
        x = x.permute(0, 3, 1, 2)  # [B, C, H, W]
        
        # 残差连接
        x = x + input
        
        return x


class ConvNeXtEncoder(nn.Module):
    """
    ConvNeXt 编码器
    用于替换 U-Net 的卷积编码器，增强全局上下文理解
    
    优势：
    1. 更强的全局上下文理解（减少跨域污染）
    2. 类似 Transformer 的设计，但保持卷积的高效性
    3. 可直接集成到 U-Net 架构中
    
    解决的问题：
    - 天空误上草地绿
    - 人脸染衣物色
    - 缺乏全局上下文理解
    """
    
    def __init__(self, in_channels=1, depths=[2, 2, 6, 2], dims=[64, 128, 256, 512]):
        """
        初始化 ConvNeXt 编码器
        
        :param in_channels: 输入通道数（默认 1，L 通道）
        :param depths: 每个 stage 的 block 数量
        :param dims: 每个 stage 的特征维度
        """
        super().__init__()
        
        self.depths = depths
        self.dims = dims
        
        # Stem 层（初始下采样）
        self.downsample_layers = nn.ModuleList()
        
        # 第一个 stem 层
        stem = nn.Sequential(
            nn.Conv2d(in_channels, dims[0], kernel_size=4, stride=4),
            LayerNorm(dims[0], eps=1e-6)
        )
        self.downsample_layers.append(stem)
        
        # 后续的下采样层
        for i in range(3):
            downsample_layer = nn.Sequential(
                LayerNorm(dims[i], eps=1e-6),
                nn.Conv2d(dims[i], dims[i + 1], kernel_size=2, stride=2)
            )
            self.downsample_layers.append(downsample_layer)
        
        # ConvNeXt Block 层
        self.stages = nn.ModuleList()
        for i in range(4):
            stage = nn.Sequential(
                *[ConvNeXtBlock(dim=dims[i]) for _ in range(depths[i])]
            )
            self.stages.append(stage)
        
        # 应用 LayerNorm 到每个 stage 的输出
        self.norms = nn.ModuleList([
            LayerNorm(dims[i], eps=1e-6) for i in range(4)
        ])
    
    def forward(self, x):
        """
        前向传播
        
        :param x: 输入特征 [B, 1, H, W]
        :return: 各 stage 的特征列表（用于 U-Net 跳跃连接）
        """
        features = []
        
        for i in range(4):
            # 下采样
            x = self.downsample_layers[i](x)
            
            # ConvNeXt blocks
            x = self.stages[i](x)
            
            # LayerNorm
            x = self.norms[i](x)
            
            # 保存特征（用于跳跃连接）
            features.append(x)
        
        # features[0]: [B, 64, H/4, W/4]
        # features[1]: [B, 128, H/8, W/8]
        # features[2]: [B, 256, H/16, W/16]
        # features[3]: [B, 512, H/32, W/32]
        return features


class WindowAttention(nn.Module):
    """
    窗口注意力模块
    基于窗口的多头自注意力
    """
    
    def __init__(self, dim, window_size, num_heads, qkv_bias=True, attn_drop=0., proj_drop=0.):
        """
        初始化窗口注意力
        
        :param dim: 特征维度
        :param window_size: 窗口大小
        :param num_heads: 注意力头数量
        :param qkv_bias: 是否使用 qkv 偏置
        :param attn_drop: 注意力 dropout
        :param proj_drop: 投影 dropout
        """
        super().__init__()
        self.dim = dim
        self.window_size = window_size
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim ** -0.5
        
        # 相对位置偏置表
        self.relative_position_bias_table = nn.Parameter(
            torch.zeros((2 * window_size[0] - 1) * (2 * window_size[1] - 1), num_heads)
        )
        
        # 计算相对位置索引
        coords_h = torch.arange(self.window_size[0])
        coords_w = torch.arange(self.window_size[1])
        coords = torch.stack(torch.meshgrid([coords_h, coords_w], indexing='ij'))
        coords_flatten = torch.flatten(coords, 1)
        relative_coords = coords_flatten[:, :, None] - coords_flatten[:, None, :]
        relative_coords = relative_coords.permute(1, 2, 0).contiguous()
        relative_coords[:, :, 0] += self.window_size[0] - 1
        relative_coords[:, :, 1] += self.window_size[1] - 1
        relative_coords[:, :, 0] *= 2 * self.window_size[1] - 1
        relative_position_index = relative_coords.sum(-1)
        self.register_buffer("relative_position_index", relative_position_index)
        
        # QKV 投影
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)
        
        # 初始化相对位置偏置
        nn.init.trunc_normal_(self.relative_position_bias_table, std=.02)
        self.softmax = nn.Softmax(dim=-1)
    
    def forward(self, x, mask=None):
        """
        前向传播
        
        :param x: 输入特征 [B, N, C]，N 为窗口大小的乘积
        :param mask: 注意力掩码
        :return: 输出特征 [B, N, C]
        """
        B_, N, C = x.shape
        
        # QKV 投影
        qkv = self.qkv(x).reshape(B_, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        
        # 缩放
        q = q * self.scale
        
        # 计算注意力
        attn = (q @ k.transpose(-2, -1))
        
        # 相对位置偏置
        relative_position_bias = self.relative_position_bias_table[self.relative_position_index.view(-1)].view(
            self.window_size[0] * self.window_size[1], self.window_size[0] * self.window_size[1], -1
        )
        relative_position_bias = relative_position_bias.permute(2, 0, 1).contiguous()
        attn = attn + relative_position_bias.unsqueeze(0)
        
        # 应用掩码
        if mask is not None:
            nW = mask.shape[0]
            attn = attn.view(B_ // nW, nW, self.num_heads, N, N) + mask.unsqueeze(1).unsqueeze(0)
            attn = attn.view(-1, self.num_heads, N, N)
            attn = self.softmax(attn)
        else:
            attn = self.softmax(attn)
        
        attn = self.attn_drop(attn)
        
        # 应用注意力
        x = (attn @ v).transpose(1, 2).reshape(B_, N, C)
        
        # 投影
        x = self.proj(x)
        x = self.proj_drop(x)
        
        return x


class SwinTransformerBlock(nn.Module):
    """
    Swin Transformer Block
    参考论文：Swin Transformer: Hierarchical Vision Transformer using Shifted Windows
    
    优势：
    - 层次化特征提取
    - 窗口注意力（高效）
    - 移位窗口（增强上下文连接）
    """
    
    def __init__(self, dim, input_resolution, num_heads, window_size=7, shift_size=0,
                 mlp_ratio=4., qkv_bias=True, drop=0., attn_drop=0.):
        """
        初始化 Swin Transformer Block
        
        :param dim: 特征维度
        :param input_resolution: 输入分辨率 (H, W)
        :param num_heads: 注意力头数量
        :param window_size: 窗口大小
        :param shift_size: 移位窗口大小
        :param mlp_ratio: MLP 比例
        :param qkv_bias: QKV 偏置
        :param drop: Dropout 比例
        :param attn_drop: 注意力 Dropout
        """
        super().__init__()
        self.dim = dim
        self.input_resolution = input_resolution
        self.num_heads = num_heads
        self.window_size = window_size
        self.shift_size = shift_size
        self.mlp_ratio = mlp_ratio
        
        # 如果输入分辨率小于窗口大小，不使用移位
        if min(self.input_resolution) <= self.window_size:
            self.shift_size = 0
            self.window_size = min(self.input_resolution)
        assert 0 <= self.shift_size < self.window_size, "shift_size must in 0-window_size"
        
        # LayerNorm 1
        self.norm1 = nn.LayerNorm(dim)
        
        # 窗口注意力
        self.attn = WindowAttention(
            dim, window_size=(self.window_size, self.window_size), num_heads=num_heads,
            qkv_bias=qkv_bias, attn_drop=attn_drop, proj_drop=drop
        )
        
        # Dropout
        self.drop_path = nn.Identity()
        
        # LayerNorm 2
        self.norm2 = nn.LayerNorm(dim)
        
        # MLP
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, mlp_hidden_dim),
            nn.GELU(),
            nn.Linear(mlp_hidden_dim, dim),
            nn.Dropout(drop)
        )
        
        # 移位窗口的注意力掩码
        if self.shift_size > 0:
            # 计算注意力掩码
            H, W = self.input_resolution
            img_mask = torch.zeros((1, H, W, 1))
            h_slices = (slice(0, -self.window_size),
                        slice(-self.window_size, -self.shift_size),
                        slice(-self.shift_size, None))
            w_slices = (slice(0, -self.window_size),
                        slice(-self.window_size, -self.shift_size),
                        slice(-self.shift_size, None))
            cnt = 0
            for h in h_slices:
                for w in w_slices:
                    img_mask[:, h, w, :] = cnt
                    cnt += 1
            
            mask_windows = self.window_partition(img_mask)
            mask_windows = mask_windows.view(-1, self.window_size * self.window_size)
            attn_mask = mask_windows.unsqueeze(1) - mask_windows.unsqueeze(2)
            attn_mask = attn_mask.masked_fill(attn_mask != 0, float(-100.0)).masked_fill(attn_mask == 0, float(0.0))
        else:
            attn_mask = None
        
        self.register_buffer("attn_mask", attn_mask)
    
    def window_partition(self, x):
        """
        将特征划分为窗口
        """
        B, H, W, C = x.shape
        x = x.view(B, H // self.window_size, self.window_size, W // self.window_size, self.window_size, C)
        windows = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, self.window_size, self.window_size, C)
        return windows
    
    def window_reverse(self, windows, H, W):
        """
        将窗口合并为特征
        """
        B = int(windows.shape[0] / (H * W / self.window_size / self.window_size))
        x = windows.view(B, H // self.window_size, W // self.window_size, self.window_size, self.window_size, -1)
        x = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(B, H, W, -1)
        return x
    
    def forward(self, x):
        """
        前向传播
        
        :param x: 输入特征 [B, H, W, C]
        :return: 输出特征 [B, H, W, C]
        """
        H, W = self.input_resolution
        B, L, C = x.shape
        assert L == H * W, "input feature has wrong size"
        
        shortcut = x
        x = self.norm1(x)
        x = x.view(B, H, W, C)
        
        # 循环移位
        if self.shift_size > 0:
            shifted_x = torch.roll(x, shifts=(-self.shift_size, -self.shift_size), dims=(1, 2))
        else:
            shifted_x = x
        
        # 划分窗口
        x_windows = self.window_partition(shifted_x)
        x_windows = x_windows.view(-1, self.window_size * self.window_size, C)
        
        # 窗口注意力
        attn_windows = self.attn(x_windows, mask=self.attn_mask)
        
        # 合并窗口
        attn_windows = attn_windows.view(-1, self.window_size, self.window_size, C)
        shifted_x = self.window_reverse(attn_windows, H, W)
        
        # 反向循环移位
        if self.shift_size > 0:
            x = torch.roll(shifted_x, shifts=(self.shift_size, self.shift_size), dims=(1, 2))
        else:
            x = shifted_x
        
        x = x.view(B, H * W, C)
        
        # FFN
        x = shortcut + self.drop_path(x)
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        
        return x


class PatchMerging(nn.Module):
    """
    Patch Merging 层
    用于 Swin Transformer 的下采样
    """
    
    def __init__(self, input_resolution, dim, norm_layer=nn.LayerNorm):
        super().__init__()
        self.input_resolution = input_resolution
        self.dim = dim
        self.reduction = nn.Linear(4 * dim, 2 * dim, bias=False)
        self.norm = norm_layer(4 * dim)
    
    def forward(self, x):
        """
        前向传播
        
        :param x: 输入特征 [B, H*W, C]
        :return: 输出特征 [B, H/2 * W/2, 2*C]
        """
        H, W = self.input_resolution
        B, L, C = x.shape
        assert L == H * W, "input feature has wrong size"
        assert H % 2 == 0 and W % 2 == 0, f"x size ({H}*{W}) are not even."
        
        x = x.view(B, H, W, C)
        
        # 按 2x2 划分
        x0 = x[:, 0::2, 0::2, :]  # [B, H/2, W/2, C]
        x1 = x[:, 1::2, 0::2, :]  # [B, H/2, W/2, C]
        x2 = x[:, 0::2, 1::2, :]  # [B, H/2, W/2, C]
        x3 = x[:, 1::2, 1::2, :]  # [B, H/2, W/2, C]
        
        # 拼接
        x = torch.cat([x0, x1, x2, x3], -1)  # [B, H/2, W/2, 4*C]
        x = x.view(B, -1, 4 * C)  # [B, H/2*W/2, 4*C]
        
        # LayerNorm + Linear
        x = self.norm(x)
        x = self.reduction(x)
        
        return x


class PatchEmbed(nn.Module):
    """
    Patch Embedding 层
    将图像划分为 patch 并嵌入
    """
    
    def __init__(self, img_size=256, patch_size=4, in_chans=1, embed_dim=96, norm_layer=None):
        super().__init__()
        img_size = (img_size, img_size)
        patch_size = (patch_size, patch_size)
        patches_resolution = [img_size[0] // patch_size[0], img_size[1] // patch_size[1]]
        
        self.img_size = img_size
        self.patch_size = patch_size
        self.patches_resolution = patches_resolution
        self.num_patches = patches_resolution[0] * patches_resolution[1]
        
        self.in_chans = in_chans
        self.embed_dim = embed_dim
        
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)
        if norm_layer is not None:
            self.norm = norm_layer(embed_dim)
        else:
            self.norm = None
    
    def forward(self, x):
        """
        前向传播
        
        :param x: 输入图像 [B, C, H, W]
        :return: 嵌入特征 [B, num_patches, embed_dim]
        """
        B, C, H, W = x.shape
        
        # 投影
        x = self.proj(x).flatten(2).transpose(1, 2)  # [B, num_patches, embed_dim]
        
        # LayerNorm
        if self.norm is not None:
            x = self.norm(x)
        
        return x


class SwinTransformerEncoder(nn.Module):
    """
    Swin Transformer 编码器
    用于替换 U-Net 的卷积编码器，增强全局上下文理解
    
    优势：
    1. 层次化特征提取（类似 U-Net）
    2. 窗口注意力（高效且保留全局上下文）
    3. 移位窗口（增强不同窗口间的连接）
    4. 减少跨域污染（天空误上草地绿等）
    
    解决的问题：
    - 天空误上草地绿
    - 人脸染衣物色
    - 缺乏全局上下文理解
    """
    
    def __init__(self, in_channels=1, img_size=256, patch_size=4,
                 embed_dim=96, depths=[2, 2, 6, 2], num_heads=[3, 6, 12, 24],
                 window_size=7, mlp_ratio=4., qkv_bias=True, drop_rate=0., attn_drop_rate=0.):
        """
        初始化 Swin Transformer 编码器
        
        :param in_channels: 输入通道数（默认 1，L 通道）
        :param img_size: 输入图像大小
        :param patch_size: Patch 大小
        :param embed_dim: 嵌入维度
        :param depths: 每个 stage 的 block 数量
        :param num_heads: 每个 stage 的注意力头数量
        :param window_size: 窗口大小
        :param mlp_ratio: MLP 比例
        :param qkv_bias: QKV 偏置
        :param drop_rate: Dropout 比例
        :param attn_drop_rate: 注意力 Dropout
        """
        super().__init__()
        
        self.num_layers = len(depths)
        self.embed_dim = embed_dim
        self.num_features = int(embed_dim * 2 ** (self.num_layers - 1))
        
        # Patch Embedding
        self.patch_embed = PatchEmbed(
            img_size=img_size, patch_size=patch_size, in_chans=in_channels,
            embed_dim=embed_dim, norm_layer=nn.LayerNorm
        )
        
        patches_resolution = self.patch_embed.patches_resolution
        self.patches_resolution = patches_resolution
        
        # Dropout
        self.pos_drop = nn.Dropout(p=drop_rate)
        
        # 构建各 stage
        self.layers = nn.ModuleList()
        self.downsample_layers = nn.ModuleList()
        
        for i_layer in range(self.num_layers):
            # 计算当前 stage 的分辨率
            stage_resolution = (
                patches_resolution[0] // (2 ** i_layer),
                patches_resolution[1] // (2 ** i_layer)
            )
            
            # Swin Transformer blocks
            layer = nn.ModuleList([
                SwinTransformerBlock(
                    dim=int(embed_dim * 2 ** i_layer),
                    input_resolution=stage_resolution,
                    num_heads=num_heads[i_layer],
                    window_size=window_size,
                    shift_size=0 if (j % 2 == 0) else window_size // 2,
                    mlp_ratio=mlp_ratio,
                    qkv_bias=qkv_bias,
                    drop=drop_rate,
                    attn_drop=attn_drop_rate
                )
                for j in range(depths[i_layer])
            ])
            self.layers.append(layer)
            
            # Patch Merging（下采样），最后一层不需要
            if i_layer < self.num_layers - 1:
                downsample = PatchMerging(
                    input_resolution=stage_resolution,
                    dim=int(embed_dim * 2 ** i_layer),
                    norm_layer=nn.LayerNorm
                )
                self.downsample_layers.append(downsample)
        
        # 最后的 LayerNorm
        self.norm = nn.LayerNorm(self.num_features)
    
    def forward(self, x):
        """
        前向传播
        
        :param x: 输入图像 [B, 1, H, W]
        :return: 各 stage 的特征列表（用于 U-Net 跳跃连接）
        """
        features = []
        
        # Patch Embedding
        x = self.patch_embed(x)
        x = self.pos_drop(x)
        
        # 各 stage
        for i_layer in range(self.num_layers):
            layer = self.layers[i_layer]
            
            # 计算当前 stage 的分辨率
            stage_resolution = (
                self.patches_resolution[0] // (2 ** i_layer),
                self.patches_resolution[1] // (2 ** i_layer)
            )
            
            # Swin Transformer blocks
            for blk in layer:
                x = blk(x)
            
            # 保存特征（转换为 4D 张量）
            B, L, C = x.shape
            H, W = stage_resolution
            feature_4d = x.view(B, H, W, C).permute(0, 3, 1, 2).contiguous()
            features.append(feature_4d)
            
            # Patch Merging（下采样）
            if i_layer < self.num_layers - 1:
                x = self.downsample_layers[i_layer](x)
        
        # features[0]: [B, 96, H/4, W/4]
        # features[1]: [B, 192, H/8, W/8]
        # features[2]: [B, 384, H/16, W/16]
        # features[3]: [B, 768, H/32, W/32]
        return features
