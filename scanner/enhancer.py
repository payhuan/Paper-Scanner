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
    block_size: int = 0,
    C: int = 2,
    clean_morph: bool = True
) -> np.ndarray:
    """
    黑白扫描增强管线。

    1. 灰度化
    2. 中值滤波（去椒盐噪点，k=3 不伤文字）
    3. 双边滤波降噪保边
    4. 高斯自适应阈值（block_size=0 则自动: max(11,短边//150), 上限25）
    5. 连通域分析去孤立噪点（精准，不误伤小字符）
    6. 形态学 OPEN→CLOSE（OPEN除黑点 → CLOSE填白洞）

    Args:
        image: BGR 图像
        block_size: 阈值窗口大小，0=自动
        C: 阈值偏移
        clean_morph: 是否形态学清理

    Returns:
        二值化图像 (0/255)
    """
    h, w = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # --- 中值滤波：杀孤立椒盐噪点，k=3 几乎不伤文字边缘 ---
    gray = cv2.medianBlur(gray, 3)

    # --- 双边滤波：降噪保边 ---
    gray = cv2.bilateralFilter(gray, d=9, sigmaColor=75, sigmaSpace=75)

    # --- 自适应 block_size ---
    if block_size <= 0:
        short = min(h, w)
        block_size = max(11, short // 150)
        if block_size % 2 == 0:
            block_size += 1
        block_size = min(block_size, 25)  # 上限，防止字体变粗
    else:
        if block_size % 2 == 0:
            block_size += 1
        block_size = max(3, block_size)

    # --- 自适应阈值 ---
    binary = cv2.adaptiveThreshold(
        gray, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        block_size,
        C
    )

    # --- 连通域去孤立噪点 ---
    binary = _remove_specks(binary)

    # --- 形态学清理：自适应核大小 ---
    if clean_morph:
        ksz = max(2, min(h, w) // 1000)
        kernel = cv2.getStructuringElement(
            cv2.MORPH_RECT, (ksz, ksz))
        # OPEN: 去除小黑点
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
        # CLOSE: 填补文字中的小白洞
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

    return binary


def _remove_specks(binary: np.ndarray) -> np.ndarray:
    """
    连通域分析去孤立噪点。

    面积 < 短边/600 的孤立区域视为噪点。
    比盲目扩大形态学核更精准——3px 黑点直接删，而小字符 'i' 的点保留。
    """
    h, w = binary.shape[:2]
    min_area = max(3, min(h, w) // 600)

    # 去黑点（值为 0 的孤立区域 → 填白 255）
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        cv2.bitwise_not(binary), connectivity=8)
    for i in range(1, num_labels):
        if stats[i, cv2.CC_STAT_AREA] < min_area:
            binary[labels == i] = 255

    # 去白点（值为 255 的孤立区域 → 填黑 0）
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        binary, connectivity=8)
    for i in range(1, num_labels):
        if stats[i, cv2.CC_STAT_AREA] < min_area:
            binary[labels == i] = 0

    return binary


def enhance(image: np.ndarray, mode: str = 'color',
            block_size: int = 0, C: int = 2) -> np.ndarray:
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
