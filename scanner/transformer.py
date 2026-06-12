"""
透视变换模块

功能：
- 基于四个角点计算透视变换矩阵
- 将倾斜纸张矫正为矩形
- 自动计算目标尺寸（保持长宽比）
- 可选自动旋转（检测文字方向）
"""

import cv2
import numpy as np
from typing import Tuple


# A4 纸标准比例
A4_RATIO = np.sqrt(2)   # 1 : 1.4142


def compute_target_size(
    corners: np.ndarray,
    min_short_edge: int = 800,
    force_a4: bool = True
) -> Tuple[int, int]:
    """
    根据四角点计算矫正后的目标尺寸，强制 A4 纸比例。

    策略：
    1. 从角点计算平均像素宽度和高度
    2. 判断纸张方向（竖版/横版）
    3. 按 A4 比例 (1:√2) 计算目标尺寸
    4. 用较长边为基准，保证清晰度

    Args:
        corners: 排序后的 4×2 角点 [TL, TR, BR, BL]
        min_short_edge: 短边最小像素数
        force_a4: 是否强制 A4 比例（默认 True）

    Returns:
        (width, height) 目标尺寸
    """
    tl, tr, br, bl = corners

    # 平均像素宽度/高度
    avg_width = (np.linalg.norm(tr - tl) + np.linalg.norm(br - bl)) / 2.0
    avg_height = (np.linalg.norm(bl - tl) + np.linalg.norm(br - tr)) / 2.0

    if force_a4:
        # 判断方向：如果检测到的平均宽度 > 平均高度 → 横版，否则 → 竖版
        if avg_width > avg_height:
            # 横版 A4: w = h × √2，以平均高度为基准
            target_h = int(avg_height)
            target_w = int(target_h * A4_RATIO)
        else:
            # 竖版 A4: h = w × √2，以平均宽度为基准
            target_w = int(avg_width)
            target_h = int(target_w * A4_RATIO)
    else:
        target_w = int(avg_width)
        target_h = int(avg_height)

    # 短边至少 min_short_edge
    short_edge = min(target_w, target_h)
    if short_edge < min_short_edge:
        scale = min_short_edge / short_edge
        target_w = int(target_w * scale)
        target_h = int(target_h * scale)

    # 长边不超过 6000
    max_edge = 6000
    long_edge = max(target_w, target_h)
    if long_edge > max_edge:
        scale = max_edge / long_edge
        target_w = int(target_w * scale)
        target_h = int(target_h * scale)

    return target_w, target_h


def four_point_transform(
    image: np.ndarray,
    corners: np.ndarray,
    target_width: int = None,
    target_height: int = None,
    min_short_edge: int = 800
) -> np.ndarray:
    """
    基于四个角点的透视矫正。

    将图像中由 corners 定义的四边形区域变换为矩形。

    Args:
        image: 输入 BGR 图像
        corners: 4×2 角点 [TL, TR, BR, BL]
        target_width: 目标宽度，None 表示自动计算
        target_height: 目标高度，None 表示自动计算
        min_short_edge: 最小短边尺寸（自动模式）

    Returns:
        矫正后的 BGR 图像
    """
    corners = corners.reshape(4, 2).astype(np.float32)

    if target_width is None or target_height is None:
        target_width, target_height = compute_target_size(
            corners, min_short_edge, force_a4=True)

    dst = np.float32([
        [0, 0],
        [target_width - 1, 0],
        [target_width - 1, target_height - 1],
        [0, target_height - 1],
    ])

    M = cv2.getPerspectiveTransform(corners, dst)
    warped = cv2.warpPerspective(
        image, M, (target_width, target_height),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(255, 255, 255)
    )

    return warped


def rotate_if_needed(image: np.ndarray) -> np.ndarray:
    """
    检测文字方向并自动旋转使文本水平。

    使用最小外接矩形法估计文本行方向。

    Args:
        image: 输入 BGR 图像

    Returns:
        旋转后的图像
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return image

    h_img, w_img = image.shape[:2]
    min_area = w_img * h_img * 0.0001
    valid_contours = [c for c in contours if cv2.contourArea(c) > min_area]

    if not valid_contours:
        return image

    angles = []
    weights = []
    for c in valid_contours:
        rect = cv2.minAreaRect(c)
        angle = rect[2]
        area = cv2.contourArea(c)

        if angle < -45:
            angle += 90
        if angle > 45:
            angle -= 90

        angles.append(angle)
        weights.append(area)

    angles = np.array(angles)
    weights = np.array(weights)

    if np.max(np.abs(angles)) < 0.5:
        return image

    weighted_angle = np.average(angles, weights=weights)

    if abs(weighted_angle) < 1.0:
        return image

    center = (w_img // 2, h_img // 2)
    M = cv2.getRotationMatrix2D(center, weighted_angle, 1.0)
    rotated = cv2.warpAffine(
        image, M, (w_img, h_img),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(255, 255, 255)
    )

    return rotated
