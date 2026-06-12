"""
阴影去除模块

算法原理：
  使用形态学闭运算估计背景光照分布，然后用除法归一化消除阴影。
  - 纸张阴影是低频信号（变化缓慢）
  - 文字内容是高频信号
  - 形态学闭运算滤除高频内容，保留低频背景估计
  - 原图除以背景估计 → 阴影被归一化消除

彩色处理：LAB色彩空间，仅对L通道去阴影，保留a/b颜色通道。
"""

import cv2
import numpy as np


def _estimate_background(gray: np.ndarray, kernel_size: int) -> np.ndarray:
    """使用形态学闭运算估计背景光照分布。"""
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    return cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kernel)


def remove_shadow_grayscale(
    image: np.ndarray,
    kernel_ratio: float = 1.0 / 30.0,
    min_kernel: int = 15,
    max_kernel: int = 121
) -> np.ndarray:
    """
    去除灰度图像阴影。

    1. 形态学闭运算估计背景光照
    2. 原图 / 背景 → 除法归一化
    3. 亮度拉伸 + 轻微伽马校正

    Args:
        image: 灰度图像 (uint8)
        kernel_ratio: 核占短边比例
        min_kernel: 核最小值
        max_kernel: 核最大值

    Returns:
        去阴影后的灰度图像
    """
    h, w = image.shape[:2]
    short_edge = min(h, w)
    kernel_size = int(short_edge * kernel_ratio)
    if kernel_size % 2 == 0:
        kernel_size += 1
    kernel_size = max(min_kernel, min(kernel_size, max_kernel))

    background = _estimate_background(image, kernel_size)

    img_f = image.astype(np.float32)
    bg_f = background.astype(np.float32)
    bg_f = np.where(bg_f < 1, 1, bg_f)

    normalized = img_f / bg_f
    normalized = cv2.normalize(normalized, None, 0, 255, cv2.NORM_MINMAX)
    result = normalized.astype(np.uint8)

    # 轻微伽马校正提亮
    gamma = 1.1
    lut = np.array([((i / 255.0) ** gamma) * 255 for i in range(256)], dtype=np.uint8)
    result = cv2.LUT(result, lut)

    return result


def remove_shadow_color(
    image: np.ndarray,
    kernel_ratio: float = 1.0 / 30.0,
    min_kernel: int = 15,
    max_kernel: int = 121
) -> np.ndarray:
    """
    去除彩色图像阴影。

    LAB色彩空间中仅对L通道处理，保留颜色。

    Args:
        image: BGR彩色图像
        kernel_ratio: 核占短边比例
        min_kernel: 核最小值
        max_kernel: 核最大值

    Returns:
        去阴影后的BGR图像
    """
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    L, a, b = cv2.split(lab)
    L_clean = remove_shadow_grayscale(L, kernel_ratio, min_kernel, max_kernel)
    lab_clean = cv2.merge([L_clean, a, b])
    return cv2.cvtColor(lab_clean, cv2.COLOR_LAB2BGR)


def remove_shadow(
    image: np.ndarray,
    is_color: bool = True,
    kernel_ratio: float = 1.0 / 30.0
) -> np.ndarray:
    """
    去除图像阴影的统一入口。

    Args:
        image: 输入图像
        is_color: 是否彩色
        kernel_ratio: 核大小比例

    Returns:
        去阴影后的图像
    """
    if is_color:
        return remove_shadow_color(image, kernel_ratio)
    else:
        return remove_shadow_grayscale(image, kernel_ratio)
