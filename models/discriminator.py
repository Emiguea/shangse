import torch
import torch.nn as nn
from torch.nn.utils.parametrizations import spectral_norm


class PatchDiscriminator(nn.Module):
    """
    PatchGAN判别器模型
    用于图像上色任务的GAN判别器，不是对整个图像进行分类，
    而是对图像的每个patch进行分类，能够捕获更多的局部细节和纹理信息
    
    输入：L通道 + AB通道（拼接在一起）
    输出：一个特征图，表示每个patch是真实还是生成的
    """
    
    def __init__(self, in_channels=3, ndf=64, n_layers=3):
        """
        初始化PatchGAN判别器
        :param in_channels: 输入通道数，默认为3（L通道 + AB通道）
        :param ndf: 基础通道数，默认为64
        :param n_layers: 判别器的层数，默认为3
        """
        super(PatchDiscriminator, self).__init__()
        
        # 第一层：卷积 + LeakyReLU
        sequence = [
            nn.Conv2d(in_channels, ndf, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True)
        ]
        
        # 中间层：卷积 + BatchNorm + LeakyReLU
        nf_mult = 1
        nf_mult_prev = 1
        for n in range(1, n_layers):
            nf_mult_prev = nf_mult
            nf_mult = min(2 ** n, 8)
            sequence += [
                nn.Conv2d(ndf * nf_mult_prev, ndf * nf_mult, kernel_size=4, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(ndf * nf_mult),
                nn.LeakyReLU(0.2, inplace=True)
            ]
        
        # 额外的一层：卷积 + BatchNorm + LeakyReLU
        nf_mult_prev = nf_mult
        nf_mult = min(2 ** n_layers, 8)
        sequence += [
            nn.Conv2d(ndf * nf_mult_prev, ndf * nf_mult, kernel_size=4, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(ndf * nf_mult),
            nn.LeakyReLU(0.2, inplace=True)
        ]
        
        # 输出层：卷积，输出单个通道的特征图
        sequence += [
            nn.Conv2d(ndf * nf_mult, 1, kernel_size=4, stride=1, padding=1)
        ]
        
        self.model = nn.Sequential(*sequence)
        
        # 初始化权重
        self._initialize_weights()
    
    def _initialize_weights(self):
        """
        初始化模型权重
        使用正态分布初始化，均值为0，标准差为0.02
        """
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.normal_(m.weight, mean=1.0, std=0.02)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, x):
        """
        前向传播
        :param x: 输入张量，形状为[batch_size, 3, height, width]
                  包含L通道和AB通道（拼接在一起）
        :return: 输出张量，形状为[batch_size, 1, H', W']
                 表示每个patch是真实还是生成的概率
        """
        return self.model(x)
    
    def predict_with_features(self, x):
        """
        预测并返回中间特征图，用于可视化或特征分析
        :param x: 输入张量
        :return: 包含预测结果和各层特征的字典
        """
        features = {}
        out = x
        
        for i, layer in enumerate(self.model):
            out = layer(out)
            if isinstance(layer, nn.Conv2d):
                features[f'conv_{i}'] = out
            elif isinstance(layer, nn.LeakyReLU):
                features[f'relu_{i}'] = out
        
        return {
            'prediction': out,
            'features': features
        }


class NLayerDiscriminator(nn.Module):
    """
    N层判别器（备用实现）
    与PatchGAN类似，但提供更多的配置选项
    """
    
    def __init__(self, input_nc=3, ndf=64, n_layers=3, norm_layer=nn.BatchNorm2d):
        """
        初始化N层判别器
        :param input_nc: 输入通道数
        :param ndf: 基础通道数
        :param n_layers: 判别器的层数
        :param norm_layer: 归一化层类型
        """
        super(NLayerDiscriminator, self).__init__()
        
        # 判断是否使用偏置项（当使用BatchNorm时不需要偏置）
        if type(norm_layer) == type(nn.InstanceNorm2d):
            use_bias = True
        else:
            use_bias = False
        
        # 第一层
        sequence = [
            nn.Conv2d(input_nc, ndf, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True)
        ]
        
        # 中间层
        nf_mult = 1
        for n in range(1, n_layers):
            nf_mult_prev = nf_mult
            nf_mult = min(2 ** n, 8)
            sequence += [
                nn.Conv2d(ndf * nf_mult_prev, ndf * nf_mult, kernel_size=4, stride=2, padding=1, bias=use_bias),
                norm_layer(ndf * nf_mult),
                nn.LeakyReLU(0.2, inplace=True)
            ]
        
        # 额外的一层
        nf_mult_prev = nf_mult
        nf_mult = min(2 ** n_layers, 8)
        sequence += [
            nn.Conv2d(ndf * nf_mult_prev, ndf * nf_mult, kernel_size=4, stride=1, padding=1, bias=use_bias),
            norm_layer(ndf * nf_mult),
            nn.LeakyReLU(0.2, inplace=True)
        ]
        
        # 输出层
        sequence += [
            nn.Conv2d(ndf * nf_mult, 1, kernel_size=4, stride=1, padding=1)
        ]
        
        self.model = nn.Sequential(*sequence)
        
        # 初始化权重
        self._initialize_weights()
    
    def _initialize_weights(self):
        """
        初始化模型权重
        """
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.normal_(m.weight, mean=1.0, std=0.02)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, x):
        """
        前向传播
        """
        return self.model(x)


class SpectralNormPatchDiscriminator(nn.Module):
    """
    带谱归一化的PatchGAN判别器模型
    使用谱归一化（Spectral Normalization）稳定GAN训练，增强局部纹理真实感判别
    
    谱归一化的优势：
    1. 稳定GAN训练，防止模式崩溃
    2. 约束判别器的Lipschitz常数，使训练更加稳定
    3. 不需要精心调整学习率
    4. 更适合捕获局部纹理和细节信息
    
    输入：L通道 + AB通道（拼接在一起）
    输出：一个特征图，表示每个patch是真实还是生成的
    """
    
    def __init__(self, in_channels=3, ndf=64, n_layers=3):
        """
        初始化带谱归一化的PatchGAN判别器
        :param in_channels: 输入通道数，默认为3（L通道 + AB通道）
        :param ndf: 基础通道数，默认为64
        :param n_layers: 判别器的层数，默认为3
        """
        super(SpectralNormPatchDiscriminator, self).__init__()
        
        # 第一层：谱归一化卷积 + LeakyReLU
        # 注意：谱归一化不需要BatchNorm（根据原始论文推荐）
        sequence = [
            spectral_norm(nn.Conv2d(in_channels, ndf, kernel_size=4, stride=2, padding=1)),
            nn.LeakyReLU(0.2, inplace=True)
        ]
        
        # 中间层：谱归一化卷积 + LeakyReLU
        # 注意：谱归一化判别器通常不使用BatchNorm
        nf_mult = 1
        nf_mult_prev = 1
        for n in range(1, n_layers):
            nf_mult_prev = nf_mult
            nf_mult = min(2 ** n, 8)
            sequence += [
                spectral_norm(nn.Conv2d(ndf * nf_mult_prev, ndf * nf_mult, kernel_size=4, stride=2, padding=1)),
                nn.LeakyReLU(0.2, inplace=True)
            ]
        
        # 额外的一层：谱归一化卷积 + LeakyReLU
        nf_mult_prev = nf_mult
        nf_mult = min(2 ** n_layers, 8)
        sequence += [
            spectral_norm(nn.Conv2d(ndf * nf_mult_prev, ndf * nf_mult, kernel_size=4, stride=1, padding=1)),
            nn.LeakyReLU(0.2, inplace=True)
        ]
        
        # 输出层：谱归一化卷积，输出单个通道的特征图
        sequence += [
            spectral_norm(nn.Conv2d(ndf * nf_mult, 1, kernel_size=4, stride=1, padding=1))
        ]
        
        self.model = nn.Sequential(*sequence)
        
        # 初始化权重
        self._initialize_weights()
    
    def _initialize_weights(self):
        """
        初始化模型权重
        使用正态分布初始化，均值为0，标准差为0.02
        """
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
    
    def forward(self, x):
        """
        前向传播
        :param x: 输入张量，形状为[batch_size, 3, height, width]
                  包含L通道和AB通道（拼接在一起）
        :return: 输出张量，形状为[batch_size, 1, H', W']
                 表示每个patch是真实还是生成的概率
        """
        return self.model(x)
    
    def predict_with_features(self, x):
        """
        预测并返回中间特征图，用于可视化或特征分析
        :param x: 输入张量
        :return: 包含预测结果和各层特征的字典
        """
        features = {}
        out = x
        
        for i, layer in enumerate(self.model):
            out = layer(out)
            # 检查是否是谱归一化的卷积层
            # 注意：spectral_norm包装的层需要特殊处理
            if isinstance(layer, nn.modules.parametrized.Parametrized):
                # 检查原始模块是否是Conv2d
                if hasattr(layer, 'parametrizations') and 'weight' in layer.parametrizations:
                    features[f'spectral_conv_{i}'] = out
            elif isinstance(layer, nn.LeakyReLU):
                features[f'relu_{i}'] = out
        
        return {
            'prediction': out,
            'features': features
        }


class SpectralNormNLayerDiscriminator(nn.Module):
    """
    带谱归一化的N层判别器（备用实现）
    与SpectralNormPatchDiscriminator类似，但提供更多配置选项
    """
    
    def __init__(self, input_nc=3, ndf=64, n_layers=3, norm_layer=None):
        """
        初始化带谱归一化的N层判别器
        :param input_nc: 输入通道数
        :param ndf: 基础通道数
        :param n_layers: 判别器的层数
        :param norm_layer: 归一化层类型（默认None，因为谱归一化判别器通常不使用额外归一化）
        """
        super(SpectralNormNLayerDiscriminator, self).__init__()
        
        # 第一层
        sequence = [
            spectral_norm(nn.Conv2d(input_nc, ndf, kernel_size=4, stride=2, padding=1)),
            nn.LeakyReLU(0.2, inplace=True)
        ]
        
        # 中间层
        nf_mult = 1
        for n in range(1, n_layers):
            nf_mult_prev = nf_mult
            nf_mult = min(2 ** n, 8)
            sequence += [
                spectral_norm(nn.Conv2d(ndf * nf_mult_prev, ndf * nf_mult, kernel_size=4, stride=2, padding=1)),
                nn.LeakyReLU(0.2, inplace=True)
            ]
        
        # 额外的一层
        nf_mult_prev = nf_mult
        nf_mult = min(2 ** n_layers, 8)
        sequence += [
            spectral_norm(nn.Conv2d(ndf * nf_mult_prev, ndf * nf_mult, kernel_size=4, stride=1, padding=1)),
            nn.LeakyReLU(0.2, inplace=True)
        ]
        
        # 输出层
        sequence += [
            spectral_norm(nn.Conv2d(ndf * nf_mult, 1, kernel_size=4, stride=1, padding=1))
        ]
        
        self.model = nn.Sequential(*sequence)
        
        # 初始化权重
        self._initialize_weights()
    
    def _initialize_weights(self):
        """
        初始化模型权重
        """
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
    
    def forward(self, x):
        """
        前向传播
        """
        return self.model(x)
