"""
主编排器模块

PaperScanner 类封装完整的扫描处理管线。

管线流程：
  加载 → 降采样(如需要) → 边缘检测 → 透视矫正
  → 阴影去除 → 增强(彩色/黑白) → 后处理
"""

import cv2
import numpy as np
import time
from typing import Dict, Optional, Union


def _imread_unicode(path: str) -> np.ndarray:
    """Unicode 安全读取图片，解决 Windows 中文路径 cv2.imread 乱码问题。"""
    with open(path, 'rb') as f:
        data = np.frombuffer(f.read(), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"无法读取图像: {path}")
    return img


def _upscale_if_small(image: np.ndarray,
                      min_megapixels: float = 10.0) -> np.ndarray:
    """
    如果图像像素数低于阈值，用 Lanczos 插值放大。

    Lanczos 是业界标准放大算法：sinc 加权核，保留边缘锐度，
    远优于像素复制（最邻近插值）的锯齿效果。

    Args:
        image: 输入图像
        min_megapixels: 最小目标像素数（百万），默认 10MP

    Returns:
        放大后的图像（如果不需要放大则返回原图）
    """
    h, w = image.shape[:2]
    current_mp = (h * w) / 1_000_000
    if current_mp >= min_megapixels:
        return image

    scale = (min_megapixels / current_mp) ** 0.5
    new_w = int(w * scale)
    new_h = int(h * scale)
    return cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LANCZOS4)

from .edge_detector import detect_corners
from .transformer import four_point_transform, rotate_if_needed
from .shadow_remover import remove_shadow
from .enhancer import enhance


class PaperScanner:
    """
    纸张扫描器。

    封装了从原始照片到扫描件输出的完整管线。

    使用示例:
        scanner = PaperScanner()
        result = scanner.process('input.jpg', mode='color')
        cv2.imwrite('output.jpg', result['scanned'])
    """

    def __init__(self, max_dimension: int = 4000):
        """
        Args:
            max_dimension: 输入图像最大尺寸（超过则等比缩放）
        """
        self.max_dimension = max_dimension

    # ------------------------------------------------------------------
    # 公开方法
    # ------------------------------------------------------------------

    def process(
        self,
        image: Union[str, np.ndarray],
        mode: str = 'color',
        auto_rotate: bool = False,
        bw_block_size: int = 0,
        bw_c: int = 2
    ) -> Dict:
        """
        执行完整的扫描处理管线。

        Args:
            image: 图像文件路径或 BGR numpy 数组
            mode: 'color'（彩色扫描）或 'bw'（黑白扫描）
            auto_rotate: 是否自动检测并旋转文字方向

        Returns:
            {
                'original': np.ndarray,    # 原始图像
                'scanned': np.ndarray,     # 扫描结果
                'corners': np.ndarray,     # 检测到的四角 (4×2)
                'mode': str,               # 处理模式
                'time': float,             # 处理耗时(秒)
                'shape_original': tuple,    # 原图尺寸
                'shape_scanned': tuple,     # 结果尺寸
            }
        """
        t0 = time.perf_counter()

        # --- 加载 ---
        if isinstance(image, str):
            original = _imread_unicode(image)
        else:
            original = image.copy()

        # --- 降采样（保留原始信息用于角点检测） ---
        working = self._maybe_downscale(original)

        # --- 角点检测 ---
        corners = detect_corners(working)

        # 如果原图被降采样了，需要把角点坐标映射回原图
        if working.shape != original.shape:
            scale_y = original.shape[0] / working.shape[0]
            scale_x = original.shape[1] / working.shape[1]
            corners[:, 0] *= scale_x
            corners[:, 1] *= scale_y

        # --- 透视矫正 ---
        warped = four_point_transform(original, corners)

        # --- 上采样前先去纸面纹理（防 Lanczos 放大纹理成噪点） ---
        warped = cv2.bilateralFilter(warped, d=9, sigmaColor=75, sigmaSpace=75)

        # --- 上采样（小图放大，Lanczos 插值） ---
        warped = _upscale_if_small(warped, min_megapixels=10)

        # --- 自动旋转 ---
        if auto_rotate:
            warped = rotate_if_needed(warped)

        # --- 阴影去除 ---
        is_color = (mode == 'color')
        deshadowed = remove_shadow(warped, is_color=is_color)

        # --- 增强 ---
        scanned = enhance(deshadowed, mode=mode,
                         block_size=bw_block_size, C=bw_c)

        elapsed = time.perf_counter() - t0

        return {
            'original': original,
            'scanned': scanned,
            'corners': corners,
            'mode': mode,
            'time': elapsed,
            'shape_original': original.shape[:2],
            'shape_scanned': scanned.shape[:2],
        }

    def detect_only(self, image: Union[str, np.ndarray]) -> Dict:
        """
        仅执行角点检测（不进行完整处理）。

        用于GUI预览：在原图上叠加检测到的边缘/角点。

        Returns:
            {
                'original': np.ndarray,
                'corners': np.ndarray,
                'edges': np.ndarray,       # 二值边缘图
                'image_with_overlay': np.ndarray,  # 带角点标注的原图
            }
        """
        from .edge_detector import _canny_multi as detect_edges

        if isinstance(image, str):
            original = _imread_unicode(image)
        else:
            original = image.copy()

        working = self._maybe_downscale(original)
        corners = detect_corners(working)

        # 映射回原图
        if working.shape != original.shape:
            scale_y = original.shape[0] / working.shape[0]
            scale_x = original.shape[1] / working.shape[1]
            corners[:, 0] *= scale_x
            corners[:, 1] *= scale_y

        # 在原图上计算边缘
        edges = detect_edges(original)

        # 生成标注图
        overlay = original.copy()
        for i, pt in enumerate(corners.astype(int)):
            cv2.circle(overlay, tuple(pt), 15, (0, 255, 0), 3)
            cv2.putText(
                overlay, str(i + 1), (pt[0] + 20, pt[1] - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2
            )
        # 绘制四边形
        pts = corners.astype(np.int32).reshape((-1, 1, 2))
        cv2.polylines(overlay, [pts], True, (0, 255, 0), 3)

        return {
            'original': original,
            'corners': corners,
            'edges': edges,
            'image_with_overlay': overlay,
        }

    # ------------------------------------------------------------------
    # 内部方法
    # ------------------------------------------------------------------

    def _maybe_downscale(self, image: np.ndarray) -> np.ndarray:
        """如果图像任一维度超过 max_dimension，等比缩放到 max_dimension。"""
        h, w = image.shape[:2]
        max_dim = max(h, w)
        if max_dim <= self.max_dimension:
            return image

        scale = self.max_dimension / max_dim
        new_w = int(w * scale)
        new_h = int(h * scale)
        return cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
