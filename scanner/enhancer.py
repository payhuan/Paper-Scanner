"""
图像增强模块

彩色模式：CLAHE(LAB-L) → UnsharpMask → 纯白背景
黑白模式：双边滤波 → 自适应阈值 → 形态学清理
"""

import cv2
import numpy as np


def apply_clahe(image: np.ndarray, clip_limit: float = 2.0, tile_grid: int = 8) -> np.ndarray:
    """在LAB色彩空间L通道上应用CLAHE增强局部对比度。"""
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    L, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile_grid, tile_grid))
    L_eq = clahe.apply(L)
    lab_eq = cv2.merge([L_eq, a, b])
    return cv2.cvtColor(lab_eq, cv2.COLOR_LAB2BGR)


def sharpen(image: np.ndarray, strength: float = 0.4) -> np.ndarray:
    """
    Unsharp Masking 锐化。

    公式: output = image * (1+strength) - blur * strength
    即: output = image + strength * (image - blur)
    """
    blurred = cv2.GaussianBlur(image, (0, 0), sigmaX=3.0)
    return cv2.addWeighted(image, 1.0 + strength, blurred, -strength, 0)


def normalize_white_background(image: np.ndarray, threshold: int = 230) -> np.ndarray:
    """
    将接近白色的像素软过渡到纯白(255)，消除纸面纹理和残余色斑。

    使用线性过渡避免硬边缘伪影。
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    # 软掩码：threshold~255 之间线性过渡
    transition = (gray.astype(np.float32) - threshold) / max(1, (255 - threshold))
    transition = np.clip(transition, 0, 1)

    result = image.astype(np.float32).copy()
    for c in range(3):
        result[:, :, c] = result[:, :, c] * (1.0 - transition) + 255.0 * transition
    return np.clip(result, 0, 255).astype(np.uint8)


def enhance_color(image: np.ndarray) -> np.ndarray:
    """
    彩色扫描增强管线：CLAHE → 锐化 → 白背景。
    """
    enhanced = apply_clahe(image, clip_limit=2.0, tile_grid=8)
    enhanced = sharpen(enhanced, strength=0.3)
    enhanced = normalize_white_background(enhanced, threshold=230)
    return enhanced


def enhance_bw(
    image: np.ndarray,
    block_size: int = 10,
    C: int = 2,
    clean_morph: bool = True
) -> np.ndarray:
    """
    黑白扫描增强管线。

    1. 灰度化
    2. 双边滤波降噪保边
    3. 高斯自适应阈值二值化
    4. 形态学开闭运算清理

    Args:
        image: BGR 图像
        block_size: 自适应阈值块大小（奇数）
        C: 阈值偏移（正值 → 更多黑色）
        clean_morph: 是否形态学清理

    Returns:
        二值化图像 (0/255)
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray = cv2.bilateralFilter(gray, d=9, sigmaColor=75, sigmaSpace=75)

    if block_size % 2 == 0:
        block_size += 1
    block_size = max(3, block_size)

    binary = cv2.adaptiveThreshold(
        gray, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        block_size,
        C
    )

    if clean_morph:
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

    return binary


def enhance(image: np.ndarray, mode: str = 'color',
            block_size: int = 10, C: int = 2) -> np.ndarray:
    """
    图像增强统一入口。

    Args:
        image: BGR 图像
        mode: 'color'（彩色）或 'bw'（黑白）
        block_size: 黑白模式局部阈值窗口大小（奇数，越小对比越强）
        C: 黑白模式阈值偏移（越大字越黑）

    Returns:
        增强后的图像
    """
    if mode == 'bw':
        return enhance_bw(image, block_size=block_size, C=C)
    else:
        return enhance_color(image)
