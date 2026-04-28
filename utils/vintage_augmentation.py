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

【重要】可复现性说明：
- 默认情况下使用随机顺序，这会产生多样化的训练数据
- 如需可复现结果，可通过 seed 参数设置随机种子
- 推荐的固定退化顺序：色彩偏移 → 棕褐色调 → 亮度变化 → 对比度衰减 → 高斯模糊 → 银盐颗粒 → 椒盐噪声
"""

import random

import cv2
import numpy as np
from PIL import Image, ImageFilter, ImageEnhance


class VintageAugmentation:
    """
    老照片退化模拟增强器
    对彩色图像应用各种随机退化，模拟真实老照片的效果
    
    【可复现性】
    - 通过 seed 参数可以实现确定性的随机退化
    - 当 apply_random_order=False 时，使用固定的退化顺序
    
    使用方式：
        >>> # 随机模式（默认）
        >>> augmenter = VintageAugmentation(enable_all=True)
        >>> degraded_image = augmenter.apply_degradations(color_image)
        >>> 
        >>> # 确定性模式（可复现）
        >>> augmenter = VintageAugmentation(enable_all=True, seed=42)
        >>> # 或在调用时指定
        >>> degraded_image = augmenter.apply_degradations(color_image, seed=42)
    """
    
    # 推荐的固定退化顺序（从物理角度合理）
    # 1. 色彩相关（胶片老化的化学反应）
    # 2. 对比度/亮度（年代久远的褪色）
    # 3. 模糊（清晰度下降）
    # 4. 噪声（胶片损坏、颗粒感）
    RECOMMENDED_ORDER = [
        'color_shift',   # 色彩偏移（胶片色彩老化）
        'sepia',         # 棕褐色调（泛黄）
        'brightness',    # 亮度变化（曝光问题）
        'contrast',      # 对比度衰减（褪色）
        'blur',          # 高斯模糊（清晰度下降）
        'grain',         # 银盐颗粒（胶片颗粒）
        'noise',         # 椒盐噪声（胶片损坏）
    ]
    
    # 退化名称到显示名称的映射
    DEGRADATION_NAMES = {
        'blur': '高斯模糊',
        'noise': '椒盐噪声',
        'contrast': '对比度衰减',
        'sepia': '棕褐色调',
        'grain': '银盐颗粒',
        'brightness': '亮度变化',
        'color_shift': '色彩偏移',
    }
    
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
                 color_shift_range=20,
                 
                 # 可复现性参数
                 seed=None):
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
        
        :param seed: 随机种子，用于可复现的结果。如果为None，使用全局随机状态。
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
        
        # 随机种子和随机数生成器（用于可复现性）
        self._seed = seed
        if seed is not None:
            self._rng = random.Random(seed)
        else:
            self._rng = None  # 使用全局随机状态
    
    def _get_rng(self, seed=None):
        """
        获取随机数生成器
        :param seed: 可选的临时种子。如果为None，使用实例的rng或全局随机状态。
        :return: 随机数生成器对象
        """
        if seed is not None:
            return random.Random(seed)
        elif self._rng is not None:
            return self._rng
        else:
            # 使用全局random模块（保持向后兼容）
            return random
    
    def gaussian_blur(self, image, sigma=None, seed=None):
        """
        应用高斯模糊
        :param image: PIL Image 对象
        :param sigma: 模糊标准差，如果为None则随机选择
        :param seed: 可选的随机种子（覆盖全局设置）
        :return: 模糊后的图像
        """
        rng = self._get_rng(seed)
        
        if sigma is None:
            sigma = rng.uniform(self.blur_sigma_min, self.blur_sigma_max)
        
        # 计算kernel大小 (通常为 2*ceil(3*sigma) + 1)
        kernel_size = int(2 * np.ceil(3 * sigma) + 1)
        if kernel_size % 2 == 0:
            kernel_size += 1
        
        return image.filter(ImageFilter.GaussianBlur(radius=sigma))
    
    def salt_pepper_noise(self, image, density=None, seed=None):
        """
        应用椒盐噪声
        :param image: PIL Image 对象
        :param density: 噪声密度（0-1），如果为None则随机选择
        :param seed: 可选的随机种子（覆盖全局设置）
        :return: 添加噪声后的图像
        """
        rng = self._get_rng(seed)
        
        if density is None:
            density = rng.uniform(self.noise_density_min, self.noise_density_max)
        
        # 转换为numpy数组
        img_array = np.array(image)
        h, w = img_array.shape[:2]
        
        # 使用rng生成随机种子，然后设置numpy的随机状态
        rng_state = np.random.RandomState(rng.randint(0, 2**32 - 1))
        
        # 生成盐噪声（白色）
        salt_rand = rng_state.rand(h, w)
        salt_mask = salt_rand < density / 2
        
        # 生成椒噪声（黑色）
        pepper_rand = rng_state.rand(h, w)
        pepper_mask = pepper_rand < density / 2
        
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
    
    def reduce_contrast(self, image, factor=None, seed=None):
        """
        降低对比度
        :param image: PIL Image 对象
        :param factor: 对比度因子（0-1），如果为None则随机选择
        :param seed: 可选的随机种子（覆盖全局设置）
        :return: 对比度降低后的图像
        """
        rng = self._get_rng(seed)
        
        if factor is None:
            factor = rng.uniform(self.contrast_factor_min, self.contrast_factor_max)
        
        enhancer = ImageEnhance.Contrast(image)
        return enhancer.enhance(factor)
    
    def sepia_tone(self, image, intensity=None, seed=None):
        """
        应用棕褐色调（Sepia Tone）
        模拟老照片特有的泛黄/棕褐色调
        
        Sepia变换公式：
        outputRed = inputRed * 0.393 + inputGreen * 0.769 + inputBlue * 0.189
        outputGreen = inputRed * 0.349 + inputGreen * 0.686 + inputBlue * 0.168
        outputBlue = inputRed * 0.272 + inputGreen * 0.534 + inputBlue * 0.131
        
        :param image: PIL Image 对象
        :param intensity: 棕褐色调强度（0-1），如果为None则随机选择
        :param seed: 可选的随机种子（覆盖全局设置）
        :return: 应用棕褐色调后的图像
        """
        rng = self._get_rng(seed)
        
        if intensity is None:
            intensity = rng.uniform(self.sepia_intensity_min, self.sepia_intensity_max)
        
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
    
    def film_grain(self, image, intensity=None, seed=None):
        """
        应用银盐颗粒（Film Grain）
        模拟胶片的颗粒感
        
        :param image: PIL Image 对象
        :param intensity: 颗粒强度，如果为None则随机选择
        :param seed: 可选的随机种子（覆盖全局设置）
        :return: 添加颗粒后的图像
        """
        rng = self._get_rng(seed)
        
        if intensity is None:
            intensity = rng.uniform(self.grain_intensity_min, self.grain_intensity_max)
        
        # 转换为numpy数组
        img_array = np.array(image, dtype=np.float32)
        h, w = img_array.shape[:2]
        
        # 使用rng生成随机种子，然后设置numpy的随机状态
        rng_state = np.random.RandomState(rng.randint(0, 2**32 - 1))
        
        # 生成随机噪声
        noise = rng_state.normal(0, intensity, (h, w, 3) if len(img_array.shape) == 3 else (h, w))
        
        # 应用噪声
        grain_image = img_array + noise
        
        # 限制在0-255范围内
        grain_image = np.clip(grain_image, 0, 255).astype(np.uint8)
        
        return Image.fromarray(grain_image)
    
    def adjust_brightness(self, image, factor=None, seed=None):
        """
        调整亮度
        :param image: PIL Image 对象
        :param factor: 亮度因子，如果为None则随机选择
        :param seed: 可选的随机种子（覆盖全局设置）
        :return: 调整亮度后的图像
        """
        rng = self._get_rng(seed)
        
        if factor is None:
            factor = rng.uniform(self.brightness_factor_min, self.brightness_factor_max)
        
        enhancer = ImageEnhance.Brightness(image)
        return enhancer.enhance(factor)
    
    def color_shift(self, image, shift_range=None, seed=None):
        """
        应用色彩偏移
        模拟胶片色彩老化导致的颜色偏移
        
        :param image: PIL Image 对象
        :param shift_range: 色彩偏移范围（每个通道），如果为None则使用默认值
        :param seed: 可选的随机种子（覆盖全局设置）
        :return: 应用色彩偏移后的图像
        """
        rng = self._get_rng(seed)
        
        if shift_range is None:
            shift_range = self.color_shift_range
        
        # 转换为numpy数组
        img_array = np.array(image, dtype=np.float32)
        
        # 生成随机偏移
        r_shift = rng.randint(-shift_range, shift_range + 1)
        g_shift = rng.randint(-shift_range, shift_range + 1)
        b_shift = rng.randint(-shift_range, shift_range + 1)
        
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
    
    def apply_degradations(self, image, apply_random_order=True, seed=None, 
                          return_applied_info=False):
        """
        对图像应用随机退化组合
        
        【可复现性】
        - 如果在初始化时指定了 seed，或调用时指定了 seed，结果是可复现的
        - 如果 apply_random_order=False，使用推荐的固定顺序
        
        :param image: PIL Image 对象（彩色）
        :param apply_random_order: 是否随机应用退化顺序
            - True: 随机顺序（多样化训练数据）
            - False: 使用推荐的固定顺序（色彩偏移→棕褐色调→亮度变化→对比度衰减→高斯模糊→银盐颗粒→椒盐噪声）
        :param seed: 可选的随机种子（覆盖全局设置）
        :param return_applied_info: 是否返回应用的退化信息
        :return: 应用退化后的图像，或 (图像, 退化信息字典)
        """
        # 确保是RGB模式
        if image.mode != 'RGB':
            image = image.convert('RGB')
        
        degraded = image.copy()
        
        # 获取随机数生成器
        rng = self._get_rng(seed)
        
        # 记录应用的退化（用于调试和分析）
        applied_degradations = []
        
        # 确定要应用的退化列表
        # 使用字典存储，方便按推荐顺序排序
        selected_degradations = {}
        
        if self.enable_color_shift and rng.random() < self.color_shift_prob:
            selected_degradations['color_shift'] = lambda img, s=rng.getstate(): self.color_shift(img)
            applied_degradations.append('色彩偏移')
        
        if self.enable_sepia and rng.random() < self.sepia_prob:
            selected_degradations['sepia'] = lambda img, s=rng.getstate(): self.sepia_tone(img)
            applied_degradations.append('棕褐色调')
        
        if self.enable_brightness and rng.random() < self.brightness_prob:
            selected_degradations['brightness'] = lambda img, s=rng.getstate(): self.adjust_brightness(img)
            applied_degradations.append('亮度变化')
        
        if self.enable_contrast and rng.random() < self.contrast_prob:
            selected_degradations['contrast'] = lambda img, s=rng.getstate(): self.reduce_contrast(img)
            applied_degradations.append('对比度衰减')
        
        if self.enable_gaussian_blur and rng.random() < self.blur_prob:
            selected_degradations['blur'] = lambda img, s=rng.getstate(): self.gaussian_blur(img)
            applied_degradations.append('高斯模糊')
        
        if self.enable_film_grain and rng.random() < self.grain_prob:
            selected_degradations['grain'] = lambda img, s=rng.getstate(): self.film_grain(img)
            applied_degradations.append('银盐颗粒')
        
        if self.enable_salt_pepper and rng.random() < self.noise_prob:
            selected_degradations['noise'] = lambda img, s=rng.getstate(): self.salt_pepper_noise(img)
            applied_degradations.append('椒盐噪声')
        
        # 如果没有选择任何退化，至少应用一种
        if len(selected_degradations) == 0:
            # 随机选择一种退化
            available_degradations = []
            
            if self.enable_gaussian_blur:
                available_degradations.append('blur')
            if self.enable_contrast:
                available_degradations.append('contrast')
            if self.enable_film_grain:
                available_degradations.append('grain')
            if self.enable_sepia:
                available_degradations.append('sepia')
            if self.enable_brightness:
                available_degradations.append('brightness')
            
            # 如果仍然没有可用的，使用默认的
            if len(available_degradations) == 0:
                available_degradations = ['blur', 'contrast', 'grain']
            
            chosen = rng.choice(available_degradations)
            
            # 添加到选中的退化
            if chosen == 'blur':
                selected_degradations['blur'] = lambda img: self.gaussian_blur(img)
                applied_degradations.append('高斯模糊')
            elif chosen == 'contrast':
                selected_degradations['contrast'] = lambda img: self.reduce_contrast(img)
                applied_degradations.append('对比度衰减')
            elif chosen == 'grain':
                selected_degradations['grain'] = lambda img: self.film_grain(img)
                applied_degradations.append('银盐颗粒')
            elif chosen == 'sepia':
                selected_degradations['sepia'] = lambda img: self.sepia_tone(img)
                applied_degradations.append('棕褐色调')
            elif chosen == 'brightness':
                selected_degradations['brightness'] = lambda img: self.adjust_brightness(img)
                applied_degradations.append('亮度变化')
        
        # 确定应用顺序
        if apply_random_order:
            # 随机顺序：将键列表打乱
            order_list = list(selected_degradations.keys())
            rng.shuffle(order_list)
        else:
            # 固定顺序：使用推荐的顺序
            # 只包含选中的退化
            order_list = [k for k in self.RECOMMENDED_ORDER if k in selected_degradations]
        
        # 应用退化
        for name in order_list:
            deg_func = selected_degradations[name]
            degraded = deg_func(degraded)
        
        # 准备返回值
        if return_applied_info:
            info = {
                'applied_degradations': applied_degradations,
                'order': order_list,
                'order_type': 'random' if apply_random_order else 'fixed'
            }
            return degraded, info
        
        return degraded
    
    def apply_vintage_preset(self, image, preset_type='random', seed=None):
        """
        应用预设的老照片风格组合
        
        :param image: PIL Image 对象
        :param preset_type: 预设类型
            - 'random': 随机选择一种
            - 'sepia_grain': 棕褐色调 + 银盐颗粒（典型老照片）
            - 'faded': 低对比度 + 亮度变化（褪色老照片）
            - 'damaged': 高斯模糊 + 椒盐噪声（损坏老照片）
        :param seed: 可选的随机种子
        :return: 应用预设后的图像
        """
        rng = self._get_rng(seed)
        
        if preset_type == 'random':
            preset_type = rng.choice(['sepia_grain', 'faded', 'damaged'])
        
        degraded = image.copy()
        
        if preset_type == 'sepia_grain':
            # 典型老照片：棕褐色调 + 银盐颗粒
            degraded = self.sepia_tone(degraded, intensity=rng.uniform(0.5, 0.8))
            degraded = self.film_grain(degraded, intensity=rng.uniform(20, 40))
            degraded = self.reduce_contrast(degraded, factor=rng.uniform(0.7, 0.9))
        
        elif preset_type == 'faded':
            # 褪色老照片：低对比度 + 亮度变化
            degraded = self.reduce_contrast(degraded, factor=rng.uniform(0.6, 0.8))
            degraded = self.adjust_brightness(degraded, factor=rng.uniform(0.8, 1.1))
            degraded = self.film_grain(degraded, intensity=rng.uniform(10, 25))
        
        elif preset_type == 'damaged':
            # 损坏老照片：模糊 + 噪声 + 低对比度
            degraded = self.gaussian_blur(degraded, sigma=rng.uniform(1.0, 2.5))
            degraded = self.salt_pepper_noise(degraded, density=rng.uniform(0.01, 0.05))
            degraded = self.reduce_contrast(degraded, factor=rng.uniform(0.6, 0.85))
        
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
            },
            'recommended_order': self.RECOMMENDED_ORDER,
            'seed': self._seed
        }


class VintageDegradationPipeline:
    """
    完整的老照片退化处理管道
    用于训练时：彩色原图 → 随机退化 → 灰度图
    让模型学习从低质量灰度输入恢复高质量彩色输出
    
    【可复现性】
    - 通过 seed 参数可以实现确定性的随机退化
    - 适用于调试和可复现的训练
    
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
                 seed=None,
                 **augmenter_kwargs):
        """
        初始化退化处理管道
        
        :param augmentation_prob: 应用退化的概率（0-1）
        :param augmenter: 可选的VintageAugmentation实例
        :param seed: 随机种子，用于可复现的结果
        :param augmenter_kwargs: 传递给VintageAugmentation的参数
        """
        self.augmentation_prob = augmentation_prob
        
        # 随机种子和随机数生成器
        self._seed = seed
        if seed is not None:
            self._rng = random.Random(seed)
        else:
            self._rng = None
        
        if augmenter is not None:
            self.augmenter = augmenter
        else:
            # 如果有seed，传递给VintageAugmentation
            if seed is not None and 'seed' not in augmenter_kwargs:
                augmenter_kwargs['seed'] = seed
            self.augmenter = VintageAugmentation(**augmenter_kwargs)
    
    def _get_rng(self):
        """获取随机数生成器"""
        if self._rng is not None:
            return self._rng
        else:
            return random
    
    def process_train_sample(self, color_image, seed=None):
        """
        处理训练样本
        
        :param color_image: 原始彩色图像（PIL Image）
        :param seed: 可选的临时随机种子（覆盖全局设置）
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
        
        # 获取随机数生成器
        if seed is not None:
            rng = random.Random(seed)
        else:
            rng = self._get_rng()
        
        # 决定是否应用退化
        if rng.random() < self.augmentation_prob:
            # 应用退化
            degraded_color = self.augmenter.apply_degradations(color_image, seed=seed)
            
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
    
    def process_val_sample(self, color_image, apply_degradation=True, seed=None):
        """
        处理验证样本
        与训练样本相同，但可以选择是否应用退化
        
        :param color_image: 原始彩色图像
        :param apply_degradation: 是否应用退化
        :param seed: 可选的随机种子（用于可复现验证）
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
        
        # 应用退化（可以使用seed来保证可复现）
        return self.process_train_sample(color_image, seed=seed)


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
