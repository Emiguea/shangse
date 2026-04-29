"""
色彩迁移和区域锁定模块
用于图像上色后的精修，提升用户对结果的可控性

包含功能：
1. 色彩迁移：将参考图的色彩风格迁移到目标图
2. 区域锁定：对指定区域应用固定色彩锚点
3. 色彩锚点优化：在约束范围内优化其余区域
"""

import cv2
import numpy as np
from PIL import Image


class ColorTransfer:
    """
    色彩迁移类
    实现多种色彩迁移算法，用于将参考图的色彩风格迁移到目标图
    
    主要算法：
    1. Reinhard 算法：基于统计量（均值、标准差）的色彩迁移
    2. 直方图匹配：基于直方图的色彩迁移
    3. 自适应色彩迁移：结合多种方法的自适应迁移
    
    使用方式：
        >>> ct = ColorTransfer()
        >>> # Reinhard 色彩迁移
        >>> result = ct.transfer_reinhard(target_image, reference_image)
        >>> # 直方图匹配
        >>> result = ct.transfer_histogram(target_image, reference_image)
    """
    
    def __init__(self):
        """初始化色彩迁移器"""
        pass
    
    def _to_lab(self, image):
        """
        将图像从 RGB 转换到 LAB 颜色空间
        :param image: RGB 图像 (numpy array, uint8)
        :return: LAB 图像
        """
        return cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
    
    def _to_rgb(self, image):
        """
        将图像从 LAB 转换到 RGB 颜色空间
        :param image: LAB 图像
        :return: RGB 图像
        """
        return cv2.cvtColor(image, cv2.COLOR_LAB2RGB)
    
    def _image_stats(self, image):
        """
        计算图像的颜色统计量（均值和标准差）
        :param image: LAB 或 RGB 图像
        :return: 均值和标准差元组 (mean, std)
        """
        # 计算每个通道的均值和标准差
        mean = np.mean(image, axis=(0, 1))
        std = np.std(image, axis=(0, 1))
        
        return mean, std
    
    def transfer_reinhard(self, target_image, reference_image, 
                          preserve_luminance=True,
                          intensity=1.0):
        """
        Reinhard 色彩迁移算法
        基于统计量（均值、标准差）的色彩迁移，在 LAB 颜色空间中进行
        
        原理：
        1. 将目标图和参考图转换到 LAB 颜色空间
        2. 计算两张图的均值和标准差
        3. 对目标图进行标准化（减去均值，除以标准差）
        4. 用参考图的统计量进行重缩放（乘以参考图标准差，加上参考图均值）
        
        :param target_image: 目标图像 (PIL Image 或 numpy array)
        :param reference_image: 参考图像 (PIL Image 或 numpy array)
        :param preserve_luminance: 是否保留目标图的亮度（L通道）
        :param intensity: 迁移强度 (0.0-1.0)，1.0表示完全迁移
        :return: 迁移后的图像 (numpy array, RGB)
        """
        # 转换为 numpy array
        if isinstance(target_image, Image.Image):
            target = np.array(target_image.convert('RGB'))
        else:
            target = target_image.copy()
        
        if isinstance(reference_image, Image.Image):
            reference = np.array(reference_image.convert('RGB'))
        else:
            reference = reference_image.copy()
        
        # 转换到 LAB 颜色空间
        target_lab = self._to_lab(target).astype(np.float32)
        reference_lab = self._to_lab(reference).astype(np.float32)
        
        # 计算统计量
        target_mean, target_std = self._image_stats(target_lab)
        ref_mean, ref_std = self._image_stats(reference_lab)
        
        # 执行色彩迁移
        result_lab = target_lab.copy()
        
        for channel in range(3):
            if channel == 0 and preserve_luminance:
                # 保留亮度通道
                continue
            
            # 标准化
            result_lab[:, :, channel] = (target_lab[:, :, channel] - target_mean[channel])
            
            # 重缩放
            if target_std[channel] > 1e-6:  # 防止除零
                result_lab[:, :, channel] *= (ref_std[channel] / target_std[channel])
            
            # 平移
            result_lab[:, :, channel] += ref_mean[channel]
            
            # 应用强度因子
            if intensity < 1.0:
                result_lab[:, :, channel] = (
                    target_lab[:, :, channel] * (1 - intensity) +
                    result_lab[:, :, channel] * intensity
                )
        
        # 限制在 LAB 有效范围内
        result_lab[:, :, 0] = np.clip(result_lab[:, :, 0], 0, 100)  # L: 0-100
        result_lab[:, :, 1:] = np.clip(result_lab[:, :, 1:], -128, 127)  # a, b: -128-127
        
        # 转换回 RGB
        result_lab = result_lab.astype(np.uint8)
        result_rgb = self._to_rgb(result_lab)
        
        return result_rgb
    
    def transfer_histogram(self, target_image, reference_image, 
                           preserve_luminance=True,
                           intensity=1.0):
        """
        基于直方图匹配的色彩迁移
        将目标图的颜色直方图匹配到参考图的直方图
        
        :param target_image: 目标图像
        :param reference_image: 参考图像
        :param preserve_luminance: 是否保留目标图的亮度
        :param intensity: 迁移强度 (0.0-1.0)
        :return: 迁移后的图像
        """
        # 转换为 numpy array
        if isinstance(target_image, Image.Image):
            target = np.array(target_image.convert('RGB'))
        else:
            target = target_image.copy()
        
        if isinstance(reference_image, Image.Image):
            reference = np.array(reference_image.convert('RGB'))
        else:
            reference = reference_image.copy()
        
        # 转换到 LAB 颜色空间
        target_lab = self._to_lab(target).astype(np.float32)
        reference_lab = self._to_lab(reference).astype(np.float32)
        
        result_lab = target_lab.copy()
        
        # 对每个通道进行直方图匹配
        for channel in range(3):
            if channel == 0 and preserve_luminance:
                continue
            
            target_channel = target_lab[:, :, channel]
            ref_channel = reference_lab[:, :, channel]
            
            # 计算直方图
            target_hist, _ = np.histogram(target_channel.flatten(), bins=256, range=[-128, 128])
            ref_hist, _ = np.histogram(ref_channel.flatten(), bins=256, range=[-128, 128])
            
            # 计算累积分布函数
            target_cdf = self._compute_cdf(target_hist)
            ref_cdf = self._compute_cdf(ref_hist)
            
            # 创建查找表
            lookup_table = self._create_lookup_table(target_cdf, ref_cdf)
            
            # 应用查找表
            # 转换为 [0, 255] 索引
            target_indices = ((target_channel + 128) * 255 / 255).astype(np.int32)
            target_indices = np.clip(target_indices, 0, 255)
            
            result_channel = lookup_table[target_indices]
            
            # 转换回原始范围
            result_channel = result_channel / 255 * 255 - 128
            
            # 应用强度因子
            if intensity < 1.0:
                result_channel = (
                    target_channel * (1 - intensity) +
                    result_channel * intensity
                )
            
            result_lab[:, :, channel] = result_channel
        
        # 限制在有效范围内
        result_lab[:, :, 0] = np.clip(result_lab[:, :, 0], 0, 100)
        result_lab[:, :, 1:] = np.clip(result_lab[:, :, 1:], -128, 127)
        
        # 转换回 RGB
        result_lab = result_lab.astype(np.uint8)
        result_rgb = self._to_rgb(result_lab)
        
        return result_rgb
    
    def _compute_cdf(self, histogram):
        """
        计算累积分布函数
        """
        cdf = histogram.cumsum()
        cdf = cdf / cdf[-1]  # 归一化
        return cdf
    
    def _create_lookup_table(self, source_cdf, reference_cdf):
        """
        创建直方图匹配的查找表
        """
        lookup_table = np.zeros(256, dtype=np.uint8)
        
        for source_val in range(256):
            # 找到最接近的参考值
            source_cdf_val = source_cdf[source_val]
            
            # 找到参考CDF中最接近的值
            ref_val = np.argmin(np.abs(reference_cdf - source_cdf_val))
            lookup_table[source_val] = ref_val
        
        return lookup_table
    
    def transfer_adaptive(self, target_image, reference_image,
                          preserve_luminance=True,
                          intensity=1.0,
                          method='auto',
                          return_decision_info=False):
        """
        自适应色彩迁移
        根据图像特征自动选择最佳迁移方法
        
        【改进的自适应选择逻辑】
        不再使用硬编码阈值，而是基于多维度特征评估：
        
        1. 颜色丰富度评估（参考图）
           - RGB 标准差均值（颜色变化）
           - LAB AB 通道标准差（饱和度）
           - 颜色直方图熵（颜色多样性）
        
        2. 对比度评估
           - L 通道标准差（亮度对比度）
           - 直方图动态范围
        
        3. 两张图的差异评估
           - 颜色均值差异
           - 颜色标准差差异
           - 直方图相关性
        
        决策原则：
        - Reinhard 更适合：
          * 两张图颜色分布差异较大
          * 参考图颜色较单调（单色调、低饱和度）
          * 需要保持目标图的整体结构
        
        - 直方图匹配更适合：
          * 两张图颜色分布相似但风格不同
          * 参考图颜色丰富（高饱和度、多色彩）
          * 需要精确的色彩匹配
        
        :param method: 迁移方法
            - 'auto': 自动选择
            - 'reinhard': Reinhard 算法
            - 'histogram': 直方图匹配
            - 'blend': 混合两种方法（根据评估分数动态混合）
        :param return_decision_info: 是否返回决策信息（用于调试）
        """
        if method in ['reinhard', 'histogram']:
            # 用户指定了方法，直接使用
            if method == 'reinhard':
                result = self.transfer_reinhard(
                    target_image, reference_image, 
                    preserve_luminance, intensity
                )
            else:
                result = self.transfer_histogram(
                    target_image, reference_image,
                    preserve_luminance, intensity
                )
            
            if return_decision_info:
                return result, {'method': method, 'reason': 'user_specified'}
            return result
        
        # 转换为 numpy array
        if isinstance(target_image, Image.Image):
            target = np.array(target_image.convert('RGB'))
        else:
            target = target_image.copy()
        
        if isinstance(reference_image, Image.Image):
            reference = np.array(reference_image.convert('RGB'))
        else:
            reference = reference_image.copy()
        
        # 计算多维度特征
        features = self._extract_color_features(target, reference)
        
        # 评估两种方法的适用性分数
        scores = self._evaluate_method_scores(features)
        
        # 决策逻辑
        if method == 'auto':
            # 选择分数更高的方法
            if scores['histogram_score'] > scores['reinhard_score']:
                chosen_method = 'histogram'
                reason = 'histogram_score_higher'
            elif scores['reinhard_score'] > scores['histogram_score']:
                chosen_method = 'reinhard'
                reason = 'reinhard_score_higher'
            else:
                # 分数相近，选择 Reinhard（更稳定）
                chosen_method = 'reinhard'
                reason = 'scores_equal_reinhard_default'
        
        elif method == 'blend':
            # 动态混合：根据分数决定混合比例
            # 计算混合权重（softmax 归一化）
            score_sum = scores['histogram_score'] + scores['reinhard_score']
            if score_sum > 0:
                # 使用 softmax-like 归一化
                hist_weight = scores['histogram_score'] / score_sum
                reinh_weight = scores['reinhard_score'] / score_sum
            else:
                hist_weight = 0.5
                reinh_weight = 0.5
            
            # 执行两种方法
            result_reinh = self.transfer_reinhard(
                target_image, reference_image, 
                preserve_luminance, intensity
            )
            result_hist = self.transfer_histogram(
                target_image, reference_image,
                preserve_luminance, intensity
            )
            
            # 混合
            result = (
                result_reinh.astype(np.float32) * reinh_weight +
                result_hist.astype(np.float32) * hist_weight
            ).astype(np.uint8)
            
            if return_decision_info:
                decision_info = {
                    'method': 'blend',
                    'reinhard_weight': reinh_weight,
                    'histogram_weight': hist_weight,
                    'scores': scores,
                    'features': features
                }
                return result, decision_info
            return result
        
        else:
            raise ValueError(f"Unknown method: {method}")
        
        # 执行选择的方法
        if chosen_method == 'reinhard':
            result = self.transfer_reinhard(
                target_image, reference_image, 
                preserve_luminance, intensity
            )
        else:
            result = self.transfer_histogram(
                target_image, reference_image,
                preserve_luminance, intensity
            )
        
        if return_decision_info:
            decision_info = {
                'method': chosen_method,
                'reason': reason,
                'scores': scores,
                'features': features
            }
            return result, decision_info
        
        return result
    
    def _extract_color_features(self, target, reference):
        """
        提取颜色特征，用于评估迁移方法适用性
        
        提取的特征包括：
        1. 单图特征（目标图和参考图）
        2. 跨图差异特征
        """
        features = {}
        
        # 转换到 LAB 空间
        target_lab = self._to_lab(target).astype(np.float32)
        reference_lab = self._to_lab(reference).astype(np.float32)
        
        # === 1. 参考图特征 ===
        # RGB 颜色标准差（颜色丰富度）
        ref_rgb_std = np.std(reference, axis=(0, 1))
        features['ref_rgb_std_mean'] = np.mean(ref_rgb_std)
        features['ref_rgb_std_max'] = np.max(ref_rgb_std)
        
        # LAB 特征
        ref_l_mean, ref_l_std = np.mean(reference_lab[:, :, 0]), np.std(reference_lab[:, :, 0])
        ref_a_mean, ref_a_std = np.mean(reference_lab[:, :, 1]), np.std(reference_lab[:, :, 1])
        ref_b_mean, ref_b_std = np.mean(reference_lab[:, :, 2]), np.std(reference_lab[:, :, 2])
        
        features['ref_l_mean'] = ref_l_mean
        features['ref_l_std'] = ref_l_std  # 亮度对比度
        features['ref_a_std'] = ref_a_std  # 红-绿变化
        features['ref_b_std'] = ref_b_std  # 黄-蓝变化
        
        # 颜色饱和度（AB 通道的标准差均值）
        features['ref_saturation_std'] = (ref_a_std + ref_b_std) / 2
        
        # 颜色直方图熵
        features['ref_hist_entropy'] = self._compute_histogram_entropy(reference)
        
        # 动态范围
        features['ref_dynamic_range'] = np.max(reference) - np.min(reference)
        
        # === 2. 目标图特征 ===
        target_l_std = np.std(target_lab[:, :, 0])
        target_a_std = np.std(target_lab[:, :, 1])
        target_b_std = np.std(target_lab[:, :, 2])
        
        features['target_l_std'] = target_l_std
        features['target_a_std'] = target_a_std
        features['target_b_std'] = target_b_std
        features['target_hist_entropy'] = self._compute_histogram_entropy(target)
        
        # === 3. 两张图的差异特征 ===
        # 颜色均值差异
        target_mean = np.mean(target, axis=(0, 1))
        ref_mean = np.mean(reference, axis=(0, 1))
        features['mean_diff'] = np.mean(np.abs(target_mean - ref_mean))
        
        # 颜色标准差差异
        target_std = np.std(target, axis=(0, 1))
        features['std_diff'] = np.mean(np.abs(target_std - ref_rgb_std))
        
        # 饱和度差异
        target_saturation = (target_a_std + target_b_std) / 2
        ref_saturation = features['ref_saturation_std']
        features['saturation_diff'] = np.abs(target_saturation - ref_saturation)
        
        # 直方图相关性
        features['histogram_correlation'] = self._compute_histogram_correlation(target, reference)
        
        return features
    
    def _compute_histogram_entropy(self, image):
        """
        计算颜色直方图熵
        熵越高表示颜色多样性越大
        """
        entropy = 0.0
        
        for channel in range(3):
            hist, _ = np.histogram(image[:, :, channel].flatten(), bins=64, range=[0, 256])
            hist = hist / (hist.sum() + 1e-10)  # 归一化
            
            # 计算熵：-sum(p * log(p))
            hist_nonzero = hist[hist > 0]
            channel_entropy = -np.sum(hist_nonzero * np.log2(hist_nonzero))
            entropy += channel_entropy
        
        return entropy / 3.0  # 平均熵
    
    def _compute_histogram_correlation(self, image1, image2):
        """
        计算两张图的直方图相关性
        返回值范围 [-1, 1]，1 表示完全相同
        """
        correlation = 0.0
        
        for channel in range(3):
            hist1, _ = np.histogram(image1[:, :, channel].flatten(), bins=64, range=[0, 256])
            hist2, _ = np.histogram(image2[:, :, channel].flatten(), bins=64, range=[0, 256])
            
            # 归一化
            hist1 = hist1.astype(np.float64)
            hist2 = hist2.astype(np.float64)
            
            # 计算相关性系数
            hist1_mean = np.mean(hist1)
            hist2_mean = np.mean(hist2)
            
            numerator = np.sum((hist1 - hist1_mean) * (hist2 - hist2_mean))
            denominator = np.sqrt(np.sum((hist1 - hist1_mean) ** 2) * np.sum((hist2 - hist2_mean) ** 2))
            
            if denominator > 0:
                corr = numerator / denominator
            else:
                corr = 0.0
            
            correlation += corr
        
        return correlation / 3.0  # 平均相关性
    
    def _evaluate_method_scores(self, features):
        """
        评估 Reinhard 和直方图匹配的适用性分数
        
        分数计算原则：
        1. 参考图颜色丰富度高 → 直方图匹配分数高
        2. 两张图差异大 → Reinhard 分数高
        3. 直方图相关性高 → 直方图匹配分数高
        """
        # 初始化分数
        reinhard_score = 0.0
        histogram_score = 0.0
        
        # === 1. 基于参考图颜色丰富度 ===
        # RGB 标准差均值（> 40 表示颜色丰富）
        ref_std_mean = features['ref_rgb_std_mean']
        if ref_std_mean > 60:
            histogram_score += 30
        elif ref_std_mean > 40:
            histogram_score += 20
        else:
            reinhard_score += 15
        
        # 饱和度（AB 通道标准差）
        saturation_std = features['ref_saturation_std']
        if saturation_std > 15:
            histogram_score += 20
        elif saturation_std > 10:
            histogram_score += 10
        else:
            reinhard_score += 10
        
        # 直方图熵（> 4 表示颜色多样性高）
        hist_entropy = features['ref_hist_entropy']
        if hist_entropy > 5:
            histogram_score += 25
        elif hist_entropy > 4:
            histogram_score += 15
        else:
            reinhard_score += 15
        
        # 动态范围
        dynamic_range = features['ref_dynamic_range']
        if dynamic_range > 200:
            histogram_score += 10
        elif dynamic_range > 150:
            histogram_score += 5
        
        # === 2. 基于两张图的差异 ===
        # 颜色均值差异
        mean_diff = features['mean_diff']
        if mean_diff > 40:
            # 差异大，Reinhard 更稳定
            reinhard_score += 25
        elif mean_diff > 20:
            reinhard_score += 10
        
        # 标准差差异
        std_diff = features['std_diff']
        if std_diff > 30:
            reinhard_score += 20
        elif std_diff > 15:
            reinhard_score += 10
        
        # 直方图相关性
        hist_corr = features['histogram_correlation']
        if hist_corr > 0.8:
            # 高度相关，直方图匹配效果好
            histogram_score += 30
        elif hist_corr > 0.6:
            histogram_score += 15
        elif hist_corr < 0.3:
            # 相关性低，Reinhard 更安全
            reinhard_score += 15
        
        # === 3. 基于目标图特征 ===
        # 目标图颜色丰富度
        target_entropy = features['target_hist_entropy']
        if target_entropy > 4.5:
            # 目标图颜色丰富，可以尝试更精确的匹配
            histogram_score += 10
        
        # === 4. 基础分数 ===
        # 给两种方法一些基础分数，避免得分为 0
        reinhard_score += 10
        histogram_score += 10
        
        return {
            'reinhard_score': reinhard_score,
            'histogram_score': histogram_score
        }
    
    def transfer_regional(self, target_image, reference_image,
                          target_mask=None, reference_mask=None,
                          preserve_luminance=True,
                          intensity=1.0):
        """
        区域色彩迁移
        只对指定区域进行色彩迁移，其他区域保持不变
        
        :param target_mask: 目标图的区域掩码 (0/1 numpy array)
        :param reference_mask: 参考图的区域掩码 (0/1 numpy array)
        """
        if target_mask is None:
            # 没有掩码，执行全局迁移
            return self.transfer_reinhard(
                target_image, reference_image,
                preserve_luminance, intensity
            )
        
        # 转换为 numpy array
        if isinstance(target_image, Image.Image):
            target = np.array(target_image.convert('RGB'))
        else:
            target = target_image.copy()
        
        # 执行全局迁移
        result = self.transfer_reinhard(
            target_image, reference_image,
            preserve_luminance, intensity
        )
        
        # 应用掩码：只在掩码区域使用迁移结果
        if len(target_mask.shape) == 2:
            target_mask = np.stack([target_mask] * 3, axis=-1)
        
        result = np.where(target_mask > 0.5, result, target)
        
        return result


class ColorAnchor:
    """
    色彩锚点类
    用于区域锁定功能，对指定区域应用固定色彩
    """
    
    # 预定义的锚点颜色（基于统计的典型颜色）
    PREDEFINED_COLORS = {
        'skin_light': (255, 224, 189),      # 浅色皮肤
        'skin_medium': (241, 194, 125),     # 中等皮肤
        'skin_dark': (198, 134, 66),         # 深色皮肤
        'sky_blue': (135, 206, 235),         # 天空蓝
        'sky_sunset': (255, 153, 51),        # 日落天空
        'grass_green': (34, 139, 34),        # 草地绿
        'tree_green': (0, 100, 0),           # 树木绿
        'ocean_blue': (0, 105, 148),         # 海洋蓝
        'sand_brown': (238, 214, 175),       # 沙色
        'snow_white': (255, 250, 250),       # 雪色
        'brick_red': (178, 34, 34),          # 砖红
    }
    
    # 语义类别到预定义颜色的映射
    SEMANTIC_TO_COLOR = {
        'skin': ['skin_light', 'skin_medium', 'skin_dark'],
        'sky': ['sky_blue', 'sky_sunset'],
        'grass': ['grass_green'],
        'tree': ['tree_green'],
        'water': ['ocean_blue'],
        'ground': ['sand_brown'],
        'snow': ['snow_white'],
        'building': ['brick_red'],
    }
    
    def __init__(self):
        """初始化色彩锚点"""
        pass
    
    def get_predefined_color(self, color_name):
        """
        获取预定义颜色
        :param color_name: 颜色名称
        :return: RGB 颜色元组
        """
        return self.PREDEFINED_COLORS.get(color_name)
    
    def get_suggested_colors(self, semantic_class):
        """
        获取指定语义类别的建议颜色
        :param semantic_class: 语义类别名称
        :return: 建议的颜色列表
        """
        color_names = self.SEMANTIC_TO_COLOR.get(semantic_class, [])
        return [(name, self.PREDEFINED_COLORS[name]) for name in color_names]


class RegionalColorLock:
    """
    区域色彩锁定类
    实现区域锁定功能，对关键区域（肤色、天空、植被等）指定色彩锚点，
    模型在约束范围内优化其余区域
    
    工作流程：
    1. 语义分割识别关键区域
    2. 用户为每个区域指定色彩锚点
    3. 在锚点约束下优化其余区域
    """
    
    def __init__(self):
        """初始化区域色彩锁定"""
        self.color_anchor = ColorAnchor()
    
    def lock_region_with_color(self, image, mask, anchor_color, 
                                blend_mode='smooth',
                                blend_strength=0.8):
        """
        对指定区域应用色彩锁定
        
        :param image: 原始图像 (numpy array)
        :param mask: 区域掩码 (0/1 numpy array, HxW)
        :param anchor_color: 锚点颜色 (R, G, B)
        :param blend_mode: 混合模式
            - 'direct': 直接替换颜色
            - 'smooth': 平滑混合（保持纹理）
            - 'luminance': 保持亮度，只改变颜色
        :param blend_strength: 混合强度 (0.0-1.0)
        :return: 处理后的图像
        """
        # 确保图像是 float32
        image_float = image.astype(np.float32)
        result = image_float.copy()
        
        # 确保掩码是 2D 或 3D
        if len(mask.shape) == 2:
            mask_3d = np.stack([mask] * 3, axis=-1)
        else:
            mask_3d = mask
        
        # 转换锚点颜色
        anchor = np.array(anchor_color, dtype=np.float32)
        
        if blend_mode == 'direct':
            # 直接替换
            region_color = anchor[None, None, :]
            result = np.where(mask_3d > 0.5, region_color, image_float)
        
        elif blend_mode == 'smooth':
            # 平滑混合：保持原始纹理，调整颜色
            # 计算原始颜色的均值
            region_mask = mask_3d[:, :, 0] > 0.5
            if np.any(region_mask):
                original_mean = np.mean(image_float[region_mask], axis=0)
                color_diff = anchor - original_mean
                
                # 对区域应用颜色偏移
                region_pixels = image_float[region_mask]
                region_pixels = region_pixels + color_diff * blend_strength
                region_pixels = np.clip(region_pixels, 0, 255)
                result[region_mask] = region_pixels
        
        elif blend_mode == 'luminance':
            # 保持亮度，只改变颜色（在 LAB 空间中操作）
            image_lab = cv2.cvtColor(image.astype(np.uint8), cv2.COLOR_RGB2LAB)
            image_lab = image_lab.astype(np.float32)
            
            # 转换锚点颜色到 LAB
            anchor_rgb = np.ones((1, 1, 3), dtype=np.uint8) * anchor.astype(np.uint8)
            anchor_lab = cv2.cvtColor(anchor_rgb, cv2.COLOR_RGB2LAB)
            anchor_lab = anchor_lab.astype(np.float32)
            
            # 应用：保持 L（亮度），替换 a 和 b（颜色）
            region_mask = mask_3d[:, :, 0] > 0.5
            if np.any(region_mask):
                # 保持 L 通道
                # 替换 a 和 b 通道
                for channel in [1, 2]:
                    image_lab[region_mask, channel] = anchor_lab[0, 0, channel] * blend_strength + \
                        image_lab[region_mask, channel] * (1 - blend_strength)
                
                # 限制范围
                image_lab[:, :, 0] = np.clip(image_lab[:, :, 0], 0, 100)
                image_lab[:, :, 1:] = np.clip(image_lab[:, :, 1:], -128, 127)
                
                # 转换回 RGB
                result = cv2.cvtColor(image_lab.astype(np.uint8), cv2.COLOR_LAB2RGB)
                result = result.astype(np.float32)
        
        else:
            raise ValueError(f"Unknown blend_mode: {blend_mode}")
        
        return np.clip(result, 0, 255).astype(np.uint8)
    
    def optimize_with_anchors(self, image, semantic_masks, color_anchors,
                              non_anchor_regions=None):
        """
        在色彩锚点约束下优化图像
        
        工作原理：
        1. 对锚定区域应用固定色彩
        2. 对非锚定区域进行平滑过渡优化
        3. 保持整体色彩一致性
        
        :param image: 原始图像
        :param semantic_masks: 语义掩码字典 {class_name: mask}
        :param color_anchors: 色彩锚点字典 {class_name: (R, G, B)}
        :param non_anchor_regions: 非锚定区域列表（可选）
        :return: 优化后的图像
        """
        result = image.copy().astype(np.float32)
        
        # 首先处理所有锚定区域
        for class_name, anchor_color in color_anchors.items():
            if class_name in semantic_masks:
                mask = semantic_masks[class_name]
                result = self.lock_region_with_color(
                    result, mask, anchor_color,
                    blend_mode='luminance',
                    blend_strength=0.8
                )
        
        # 对非锚定区域进行平滑优化（可选）
        if non_anchor_regions:
            # 简单的边界平滑
            result = self._smooth_boundaries(result, semantic_masks, color_anchors)
        
        return result.astype(np.uint8)
    
    def _smooth_boundaries(self, image, semantic_masks, color_anchors,
                           smooth_radius=5):
        """
        平滑区域边界，防止生硬过渡
        """
        result = image.copy().astype(np.float32)
        
        # 创建边界掩码
        boundary_mask = np.zeros(image.shape[:2], dtype=np.float32)
        
        for class_name in color_anchors.keys():
            if class_name in semantic_masks:
                mask = semantic_masks[class_name]
                
                # 使用形态学操作找到边界
                kernel = np.ones((smooth_radius, smooth_radius), np.uint8)
                dilated = cv2.dilate(mask.astype(np.uint8), kernel)
                eroded = cv2.erode(mask.astype(np.uint8), kernel)
                boundary = dilated - eroded
                
                boundary_mask = np.maximum(boundary_mask, boundary.astype(np.float32))
        
        # 对边界区域应用高斯模糊
        if np.any(boundary_mask > 0):
            blurred = cv2.GaussianBlur(result, (smooth_radius * 2 + 1, smooth_radius * 2 + 1), 0)
            
            # 只在边界区域使用模糊结果
            boundary_mask_3d = np.stack([boundary_mask] * 3, axis=-1)
            result = result * (1 - boundary_mask_3d) + blurred * boundary_mask_3d
        
        return result


class ColorRefinement:
    """
    色彩精修类
    整合色彩迁移和区域锁定功能，提供完整的精修流程
    """
    
    def __init__(self):
        """初始化色彩精修"""
        self.color_transfer = ColorTransfer()
        self.regional_lock = RegionalColorLock()
        self.color_anchor = ColorAnchor()
    
    def refine_with_reference(self, target_image, reference_image,
                               transfer_method='adaptive',
                               preserve_luminance=True,
                               transfer_intensity=1.0,
                               semantic_masks=None,
                               color_anchors=None):
        """
        使用参考图进行色彩精修
        
        流程：
        1. 执行全局色彩迁移
        2. 应用区域色彩锚点（如果提供）
        
        :param target_image: 目标图像（上色结果）
        :param reference_image: 参考图像（同期彩色照片）
        :param transfer_method: 色彩迁移方法
        :param preserve_luminance: 是否保留目标图亮度
        :param transfer_intensity: 迁移强度
        :param semantic_masks: 语义掩码（用于区域锁定）
        :param color_anchors: 色彩锚点 {class_name: (R, G, B)}
        :return: 精修后的图像
        """
        # 步骤1：执行色彩迁移
        result = self.color_transfer.transfer_adaptive(
            target_image, reference_image,
            preserve_luminance=preserve_luminance,
            intensity=transfer_intensity,
            method=transfer_method
        )
        
        # 步骤2：应用区域色彩锚点（如果提供）
        if semantic_masks and color_anchors:
            result = self.regional_lock.optimize_with_anchors(
                result, semantic_masks, color_anchors
            )
        
        return result
    
    def refine_with_anchors_only(self, image, semantic_masks, color_anchors):
        """
        仅使用锚点进行精修（不进行色彩迁移）
        
        :param image: 原始图像
        :param semantic_masks: 语义掩码
        :param color_anchors: 色彩锚点
        :return: 精修后的图像
        """
        return self.regional_lock.optimize_with_anchors(
            image, semantic_masks, color_anchors
        )
    
    def get_suggested_anchors(self, semantic_classes):
        """
        获取建议的色彩锚点
        :param semantic_classes: 语义类别列表
        :return: 建议的锚点字典 {class_name: [(name, color), ...]}
        """
        suggestions = {}
        for class_name in semantic_classes:
            colors = self.color_anchor.get_suggested_colors(class_name)
            if colors:
                suggestions[class_name] = colors
        return suggestions


def array_to_pil(image_array):
    """
    将 numpy array 转换为 PIL Image
    """
    return Image.fromarray(image_array.astype(np.uint8))


def pil_to_array(pil_image):
    """
    将 PIL Image 转换为 numpy array
    """
    return np.array(pil_image.convert('RGB'))
