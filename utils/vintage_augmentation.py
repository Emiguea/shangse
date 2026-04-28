"""
老照片退化模拟模块
用于训练时模拟老照片的各种退化，让模型学习从低质量输入恢复

包含的退化类型：
1. 高斯模糊 (Gaussian Blur) - 模拟镜头模糊、年代久远导致的清晰度下降
2. 椒盐噪声 (Salt & Pepper Noise) - 模拟胶片损坏、扫描噪声
3. 对比度衰减 (Contrast Reduction) - 模拟年代久远导致的对比度下降
4. 棕褐色调 (Sepia Tone) - 模拟老照片特有的泛黄/棕褐色调
5. 银盐颗粒 (Film Grain) - 模拟胶片的颗粒感
6. 亮度变化 (Brightness Variation) - 模拟曝光问题
7. 色彩偏移 (Color Shift) - 模拟胶片色彩老化
"""

import random

import cv2
import numpy as np
from PIL import Image, ImageFilter, ImageEnhance


class VintageAugmentation:
    """
    老照片退化模拟增强器
    对彩色图像应用各种随机退化，模拟真实老照片的效果
    
    使用方式：
        >>> augmenter = VintageAugmentation(enable_all=True)
        >>> # 对彩色图像应用退化
        >>> degraded_image = augmenter.apply_degradations(color_image)
        >>> # 然后转换为灰度（可选，取决于训练策略）
        >>> gray_image = augmenter.to_grayscale(degraded_image)
    """
    
    def __init__(self, 
                 enable_gaussian_blur=True,
                 enable_salt_pepper=True,
                 enable_contrast=True,
                 enable_sepia=True,
                 enable_film_grain=True,
                 enable_brightness=True,
                 enable_color_shift=True,
                 enable_all=True,
                 
                 # 各退化的概率
                 blur_prob=0.3,
                 noise_prob=0.25,
                 contrast_prob=0.3,
                 sepia_prob=0.4,
                 grain_prob=0.35,
                 brightness_prob=0.25,
                 color_shift_prob=0.2,
                 
                 # 各退化的强度参数
                 blur_sigma_min=0.5,
                 blur_sigma_max=2.5,
                 noise_density_min=0.005,
                 noise_density_max=0.05,
                 contrast_factor_min=0.6,
                 contrast_factor_max=0.9,
                 sepia_intensity_min=0.3,
                 sepia_intensity_max=0.8,
                 grain_intensity_min=10,
                 grain_intensity_max=40,
                 brightness_factor_min=0.7,
                 brightness_factor_max=1.3,
                 color_shift_range=20):
        """
        初始化老照片退化增强器
        
        :param enable_gaussian_blur: 是否启用高斯模糊
        :param enable_salt_pepper: 是否启用椒盐噪声
        :param enable_contrast: 是否启用对比度衰减
        :param enable_sepia: 是否启用棕褐色调
        :param enable_film_grain: 是否启用银盐颗粒
        :param enable_brightness: 是否启用亮度变化
        :param enable_color_shift: 是否启用色彩偏移
        :param enable_all: 启用所有退化（覆盖其他enable参数）
        
        :param blur_prob: 应用高斯模糊的概率
        :param noise_prob: 应用椒盐噪声的概率
        :param contrast_prob: 应用对比度衰减的概率
        :param sepia_prob: 应用棕褐色调的概率
        :param grain_prob: 应用银盐颗粒的概率
        :param brightness_prob: 应用亮度变化的概率
        :param color_shift_prob: 应用色彩偏移的概率
        
        :param blur_sigma_min/max: 高斯模糊的sigma范围
        :param noise_density_min/max: 椒盐噪声的密度范围
        :param contrast_factor_min/max: 对比度因子范围（<1为降低）
        :param sepia_intensity_min/max: 棕褐色调强度范围
        :param grain_intensity_min/max: 银盐颗粒强度范围
        :param brightness_factor_min/max: 亮度因子范围
        :param color_shift_range: 色彩偏移范围（每个通道）
        """
        # 如果启用所有退化
        if enable_all:
            enable_gaussian_blur = True
            enable_salt_pepper = True
            enable_contrast = True
            enable_sepia = True
            enable_film_grain = True
            enable_brightness = True
            enable_color_shift = True
        
        # 启用的退化类型
        self.enable_gaussian_blur = enable_gaussian_blur
        self.enable_salt_pepper = enable_salt_pepper
        self.enable_contrast = enable_contrast
        self.enable_sepia = enable_sepia
        self.enable_film_grain = enable_film_grain
        self.enable_brightness = enable_brightness
        self.enable_color_shift = enable_color_shift
        
        # 各退化的应用概率
        self.blur_prob = blur_prob
        self.noise_prob = noise_prob
        self.contrast_prob = contrast_prob
        self.sepia_prob = sepia_prob
        self.grain_prob = grain_prob
        self.brightness_prob = brightness_prob
        self.color_shift_prob = color_shift_prob
        
        # 各退化的强度参数
        self.blur_sigma_min = blur_sigma_min
        self.blur_sigma_max = blur_sigma_max
        self.noise_density_min = noise_density_min
        self.noise_density_max = noise_density_max
        self.contrast_factor_min = contrast_factor_min
        self.contrast_factor_max = contrast_factor_max
        self.sepia_intensity_min = sepia_intensity_min
        self.sepia_intensity_max = sepia_intensity_max
        self.grain_intensity_min = grain_intensity_min
        self.grain_intensity_max = grain_intensity_max
        self.brightness_factor_min = brightness_factor_min
        self.brightness_factor_max = brightness_factor_max
        self.color_shift_range = color_shift_range
    
    def gaussian_blur(self, image, sigma=None):
        """
        应用高斯模糊
        :param image: PIL Image 对象
        :param sigma: 模糊标准差，如果为None则随机选择
        :return: 模糊后的图像
        """
        if sigma is None:
            sigma = random.uniform(self.blur_sigma_min, self.blur_sigma_max)
        
        # 计算kernel大小 (通常为 2*ceil(3*sigma) + 1)
        kernel_size = int(2 * np.ceil(3 * sigma) + 1)
        if kernel_size % 2 == 0:
            kernel_size += 1
        
        return image.filter(ImageFilter.GaussianBlur(radius=sigma))
    
    def salt_pepper_noise(self, image, density=None):
        """
        应用椒盐噪声
        :param image: PIL Image 对象
        :param density: 噪声密度（0-1），如果为None则随机选择
        :return: 添加噪声后的图像
        """
        if density is None:
            density = random.uniform(self.noise_density_min, self.noise_density_max)
        
        # 转换为numpy数组
        img_array = np.array(image)
        h, w = img_array.shape[:2]
        
        # 生成盐噪声（白色）
        salt_mask = np.random.choice([0, 1], size=(h, w), p=[1-density/2, density/2])
        salt_mask = salt_mask.astype(bool)
        
        # 生成椒噪声（黑色）
        pepper_mask = np.random.choice([0, 1], size=(h, w), p=[1-density/2, density/2])
        pepper_mask = pepper_mask.astype(bool)
        
        # 应用噪声
        if len(img_array.shape) == 3:
            # 彩色图像
            img_array[salt_mask] = [255, 255, 255]
            img_array[pepper_mask] = [0, 0, 0]
        else:
            # 灰度图像
            img_array[salt_mask] = 255
            img_array[pepper_mask] = 0
        
        return Image.fromarray(img_array)
    
    def reduce_contrast(self, image, factor=None):
        """
        降低对比度
        :param image: PIL Image 对象
        :param factor: 对比度因子（0-1），如果为None则随机选择
        :return: 对比度降低后的图像
        """
        if factor is None:
            factor = random.uniform(self.contrast_factor_min, self.contrast_factor_max)
        
        enhancer = ImageEnhance.Contrast(image)
        return enhancer.enhance(factor)
    
    def sepia_tone(self, image, intensity=None):
        """
        应用棕褐色调（Sepia Tone）
        模拟老照片特有的泛黄/棕褐色调
        
        Sepia变换公式：
        outputRed = inputRed * 0.393 + inputGreen * 0.769 + inputBlue * 0.189
        outputGreen = inputRed * 0.349 + inputGreen * 0.686 + inputBlue * 0.168
        outputBlue = inputRed * 0.272 + inputGreen * 0.534 + inputBlue * 0.131
        
        :param image: PIL Image 对象
        :param intensity: 棕褐色调强度（0-1），如果为None则随机选择
        :return: 应用棕褐色调后的图像
        """
        if intensity is None:
            intensity = random.uniform(self.sepia_intensity_min, self.sepia_intensity_max)
        
        # 转换为numpy数组
        img_array = np.array(image, dtype=np.float32)
        
        # Sepia变换矩阵
        sepia_matrix = np.array([
            [0.393, 0.769, 0.189],
            [0.349, 0.686, 0.168],
            [0.272, 0.534, 0.131]
        ])
        
        # 应用sepia变换
        sepia_image = np.dot(img_array[..., :3], sepia_matrix.T)
        
        # 限制在0-255范围内
        sepia_image = np.clip(sepia_image, 0, 255)
        
        # 与原图混合（根据intensity）
        if intensity < 1.0:
            sepia_image = img_array * (1 - intensity) + sepia_image * intensity
        
        sepia_image = sepia_image.astype(np.uint8)
        
        return Image.fromarray(sepia_image)
    
    def film_grain(self, image, intensity=None):
        """
        应用银盐颗粒（Film Grain）
        模拟胶片的颗粒感
        
        :param image: PIL Image 对象
        :param intensity: 颗粒强度，如果为None则随机选择
        :return: 添加颗粒后的图像
        """
        if intensity is None:
            intensity = random.uniform(self.grain_intensity_min, self.grain_intensity_max)
        
        # 转换为numpy数组
        img_array = np.array(image, dtype=np.float32)
        h, w = img_array.shape[:2]
        
        # 生成随机噪声
        noise = np.random.normal(0, intensity, (h, w, 3) if len(img_array.shape) == 3 else (h, w))
        
        # 应用噪声
        grain_image = img_array + noise
        
        # 限制在0-255范围内
        grain_image = np.clip(grain_image, 0, 255).astype(np.uint8)
        
        return Image.fromarray(grain_image)
    
    def adjust_brightness(self, image, factor=None):
        """
        调整亮度
        :param image: PIL Image 对象
        :param factor: 亮度因子，如果为None则随机选择
        :return: 调整亮度后的图像
        """
        if factor is None:
            factor = random.uniform(self.brightness_factor_min, self.brightness_factor_max)
        
        enhancer = ImageEnhance.Brightness(image)
        return enhancer.enhance(factor)
    
    def color_shift(self, image, shift_range=None):
        """
        应用色彩偏移
        模拟胶片色彩老化导致的颜色偏移
        
        :param image: PIL Image 对象
        :param shift_range: 色彩偏移范围（每个通道），如果为None则使用默认值
        :return: 应用色彩偏移后的图像
        """
        if shift_range is None:
            shift_range = self.color_shift_range
        
        # 转换为numpy数组
        img_array = np.array(image, dtype=np.float32)
        
        # 生成随机偏移
        r_shift = random.randint(-shift_range, shift_range)
        g_shift = random.randint(-shift_range, shift_range)
        b_shift = random.randint(-shift_range, shift_range)
        
        # 应用偏移
        if len(img_array.shape) == 3:
            img_array[..., 0] += r_shift
            img_array[..., 1] += g_shift
            img_array[..., 2] += b_shift
        else:
            img_array += (r_shift + g_shift + b_shift) / 3
        
        # 限制在0-255范围内
        img_array = np.clip(img_array, 0, 255).astype(np.uint8)
        
        return Image.fromarray(img_array)
    
    def to_grayscale(self, image):
        """
        将图像转换为灰度
        :param image: PIL Image 对象
        :return: 灰度图像（3通道，方便后续处理）
        """
        gray = image.convert('L')
        return Image.merge('RGB', (gray, gray, gray))
    
    def apply_degradations(self, image, apply_random_order=True):
        """
        对图像应用随机退化组合
        
        :param image: PIL Image 对象（彩色）
        :param apply_random_order: 是否随机应用退化顺序
        :return: 应用退化后的图像
        """
        # 确保是RGB模式
        if image.mode != 'RGB':
            image = image.convert('RGB')
        
        degraded = image.copy()
        
        # 确定要应用的退化列表
        degradations = []
        
        if self.enable_gaussian_blur and random.random() < self.blur_prob:
            degradations.append(('blur', lambda img: self.gaussian_blur(img)))
        
        if self.enable_salt_pepper and random.random() < self.noise_prob:
            degradations.append(('noise', lambda img: self.salt_pepper_noise(img)))
        
        if self.enable_contrast and random.random() < self.contrast_prob:
            degradations.append(('contrast', lambda img: self.reduce_contrast(img)))
        
        if self.enable_sepia and random.random() < self.sepia_prob:
            degradations.append(('sepia', lambda img: self.sepia_tone(img)))
        
        if self.enable_film_grain and random.random() < self.grain_prob:
            degradations.append(('grain', lambda img: self.film_grain(img)))
        
        if self.enable_brightness and random.random() < self.brightness_prob:
            degradations.append(('brightness', lambda img: self.adjust_brightness(img)))
        
        if self.enable_color_shift and random.random() < self.color_shift_prob:
            degradations.append(('color_shift', lambda img: self.color_shift(img)))
        
        # 如果没有选择任何退化，至少应用一种
        if len(degradations) == 0:
            # 随机选择一种退化
            all_degradations = [
                ('blur', lambda img: self.gaussian_blur(img)),
                ('contrast', lambda img: self.reduce_contrast(img)),
                ('grain', lambda img: self.film_grain(img))
            ]
            chosen = random.choice(all_degradations)
            degradations.append(chosen)
        
        # 随机顺序应用（如果启用）
        if apply_random_order:
            random.shuffle(degradations)
        
        # 应用退化
        for name, deg_func in degradations:
            degraded = deg_func(degraded)
        
        return degraded
    
    def apply_vintage_preset(self, image, preset_type='random'):
        """
        应用预设的老照片风格组合
        
        :param image: PIL Image 对象
        :param preset_type: 预设类型
            - 'random': 随机选择一种
            - 'sepia_grain': 棕褐色调 + 银盐颗粒（典型老照片）
            - 'faded': 低对比度 + 亮度变化（褪色老照片）
            - 'damaged': 高斯模糊 + 椒盐噪声（损坏老照片）
        :return: 应用预设后的图像
        """
        if preset_type == 'random':
            preset_type = random.choice(['sepia_grain', 'faded', 'damaged'])
        
        degraded = image.copy()
        
        if preset_type == 'sepia_grain':
            # 典型老照片：棕褐色调 + 银盐颗粒
            degraded = self.sepia_tone(degraded, intensity=random.uniform(0.5, 0.8))
            degraded = self.film_grain(degraded, intensity=random.uniform(20, 40))
            degraded = self.reduce_contrast(degraded, factor=random.uniform(0.7, 0.9))
        
        elif preset_type == 'faded':
            # 褪色老照片：低对比度 + 亮度变化
            degraded = self.reduce_contrast(degraded, factor=random.uniform(0.6, 0.8))
            degraded = self.adjust_brightness(degraded, factor=random.uniform(0.8, 1.1))
            degraded = self.film_grain(degraded, intensity=random.uniform(10, 25))
        
        elif preset_type == 'damaged':
            # 损坏老照片：模糊 + 噪声 + 低对比度
            degraded = self.gaussian_blur(degraded, sigma=random.uniform(1.0, 2.5))
            degraded = self.salt_pepper_noise(degraded, density=random.uniform(0.01, 0.05))
            degraded = self.reduce_contrast(degraded, factor=random.uniform(0.6, 0.85))
        
        return degraded
    
    def get_augmentation_info(self):
        """
        获取当前增强器的配置信息
        :return: 配置字典
        """
        return {
            'enabled_degradations': {
                'gaussian_blur': self.enable_gaussian_blur,
                'salt_pepper': self.enable_salt_pepper,
                'contrast': self.enable_contrast,
                'sepia': self.enable_sepia,
                'film_grain': self.enable_film_grain,
                'brightness': self.enable_brightness,
                'color_shift': self.enable_color_shift
            },
            'probabilities': {
                'blur': self.blur_prob,
                'noise': self.noise_prob,
                'contrast': self.contrast_prob,
                'sepia': self.sepia_prob,
                'grain': self.grain_prob,
                'brightness': self.brightness_prob,
                'color_shift': self.color_shift_prob
            }
        }


class VintageDegradationPipeline:
    """
    完整的老照片退化处理管道
    用于训练时：彩色原图 → 随机退化 → 灰度图
    让模型学习从低质量灰度输入恢复高质量彩色输出
    
    训练策略说明：
    - 输入：彩色原图（用于计算损失）
    - 处理：对彩色原图应用各种退化，然后转换为灰度
    - 输出：退化后的灰度图（模型输入） + 原始彩色图（监督信号）
    
    这种策略的优势：
    1. 模型学习从低质量输入恢复
    2. 无需收集真实的老照片-彩色对
    3. 可以控制退化程度和类型
    """
    
    def __init__(self, 
                 augmentation_prob=0.7,
                 augmenter=None,
                 **augmenter_kwargs):
        """
        初始化退化处理管道
        
        :param augmentation_prob: 应用退化的概率（0-1）
        :param augmenter: 可选的VintageAugmentation实例
        :param augmenter_kwargs: 传递给VintageAugmentation的参数
        """
        self.augmentation_prob = augmentation_prob
        
        if augmenter is not None:
            self.augmenter = augmenter
        else:
            self.augmenter = VintageAugmentation(**augmenter_kwargs)
    
    def process_train_sample(self, color_image):
        """
        处理训练样本
        
        :param color_image: 原始彩色图像（PIL Image）
        :return: 字典包含：
            - 'degraded_gray': 退化后的灰度图像（模型输入）
            - 'original_color': 原始彩色图像（监督信号）
            - 'degraded_color': 退化后的彩色图像（用于调试）
            - 'applied_degradations': 应用的退化类型列表
        """
        # 确保是RGB
        if color_image.mode != 'RGB':
            color_image = color_image.convert('RGB')
        
        original_color = color_image.copy()
        
        # 决定是否应用退化
        if random.random() < self.augmentation_prob:
            # 应用退化
            degraded_color = self.augmenter.apply_degradations(color_image)
            
            # 转换为灰度
            degraded_gray = self.augmenter.to_grayscale(degraded_color)
        else:
            # 不应用退化，直接转换为灰度
            degraded_color = color_image.copy()
            degraded_gray = self.augmenter.to_grayscale(color_image)
        
        return {
            'degraded_gray': degraded_gray,
            'original_color': original_color,
            'degraded_color': degraded_color
        }
    
    def process_val_sample(self, color_image, apply_degradation=True):
        """
        处理验证样本
        与训练样本相同，但可以选择是否应用退化
        
        :param color_image: 原始彩色图像
        :param apply_degradation: 是否应用退化
        :return: 同 process_train_sample
        """
        if not apply_degradation:
            # 直接转换为灰度，不应用退化
            degraded_gray = self.augmenter.to_grayscale(color_image)
            return {
                'degraded_gray': degraded_gray,
                'original_color': color_image,
                'degraded_color': color_image
            }
        
        # 应用退化（确定性，不随机）
        return self.process_train_sample(color_image)


def create_default_vintage_pipeline(strength='medium'):
    """
    创建默认配置的老照片退化管道
    
    :param strength: 退化强度
        - 'light': 轻度退化（轻微噪声和对比度）
        - 'medium': 中度退化（推荐用于训练）
        - 'strong': 强度退化（模拟严重损坏）
    :return: VintageDegradationPipeline 实例
    """
    if strength == 'light':
        return VintageDegradationPipeline(
            augmentation_prob=0.5,
            blur_prob=0.15,
            noise_prob=0.1,
            contrast_prob=0.2,
            sepia_prob=0.15,
            grain_prob=0.2,
            brightness_prob=0.1,
            color_shift_prob=0.05,
            
            blur_sigma_min=0.3,
            blur_sigma_max=1.0,
            noise_density_min=0.002,
            noise_density_max=0.01,
            contrast_factor_min=0.8,
            contrast_factor_max=0.95,
            sepia_intensity_min=0.1,
            sepia_intensity_max=0.3,
            grain_intensity_min=5,
            grain_intensity_max=15
        )
    
    elif strength == 'medium':
        return VintageDegradationPipeline(
            augmentation_prob=0.7,
            blur_prob=0.3,
            noise_prob=0.25,
            contrast_prob=0.3,
            sepia_prob=0.4,
            grain_prob=0.35,
            brightness_prob=0.25,
            color_shift_prob=0.15,
            
            blur_sigma_min=0.5,
            blur_sigma_max=2.0,
            noise_density_min=0.005,
            noise_density_max=0.03,
            contrast_factor_min=0.65,
            contrast_factor_max=0.9,
            sepia_intensity_min=0.3,
            sepia_intensity_max=0.7,
            grain_intensity_min=10,
            grain_intensity_max=35
        )
    
    elif strength == 'strong':
        return VintageDegradationPipeline(
            augmentation_prob=0.9,
            blur_prob=0.5,
            noise_prob=0.4,
            contrast_prob=0.5,
            sepia_prob=0.6,
            grain_prob=0.5,
            brightness_prob=0.4,
            color_shift_prob=0.3,
            
            blur_sigma_min=1.0,
            blur_sigma_max=3.5,
            noise_density_min=0.02,
            noise_density_max=0.08,
            contrast_factor_min=0.5,
            contrast_factor_max=0.8,
            sepia_intensity_min=0.5,
            sepia_intensity_max=0.9,
            grain_intensity_min=20,
            grain_intensity_max=60
        )
    
    else:
        raise ValueError(f"Unknown strength: {strength}. Choose from 'light', 'medium', 'strong'")
