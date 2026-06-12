"""
导出模块：JPG / PNG / PDF
"""

import cv2
import numpy as np
import os
from typing import List


def _imwrite_unicode(path: str, img: np.ndarray, params: list = None) -> bool:
    """Unicode 安全写入，解决 Windows 中文路径 cv2.imwrite 乱码。"""
    ext = os.path.splitext(path)[1]
    success, buf = cv2.imencode(ext, img, params or [])
    if not success:
        raise IOError(f"无法编码图像: {path}")
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, 'wb') as f:
        f.write(buf.tobytes())
    return True


def save_jpg(image: np.ndarray, path: str, quality: int = 95) -> str:
    """保存为高质量渐进式JPEG。"""
    params = [cv2.IMWRITE_JPEG_QUALITY, quality,
              cv2.IMWRITE_JPEG_PROGRESSIVE, 1,
              cv2.IMWRITE_JPEG_OPTIMIZE, 1]
    _imwrite_unicode(path, image, params)
    return path


def save_png(image: np.ndarray, path: str, compression: int = 3) -> str:
    """保存为PNG。"""
    _imwrite_unicode(path, image, [cv2.IMWRITE_PNG_COMPRESSION, compression])
    return path


def save_pdf(images: List[np.ndarray], output_path: str) -> str:
    """将多张图像无损导出为PDF（每张一页），使用img2pdf。"""
    try:
        import img2pdf
    except ImportError:
        raise ImportError("PDF导出需要img2pdf库。运行: pip install img2pdf")

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)

    png_bytes_list = []
    for img in images:
        _, buf = cv2.imencode('.png', img)
        png_bytes_list.append(buf.tobytes())

    pdf_bytes = img2pdf.convert(png_bytes_list)
    with open(output_path, 'wb') as f:
        f.write(pdf_bytes)
    return output_path


def save_image(image: np.ndarray, path: str, quality: int = 95) -> str:
    """根据扩展名自动选择保存格式。"""
    ext = os.path.splitext(path)[1].lower()
    if ext in ('.jpg', '.jpeg'):
        return save_jpg(image, path, quality)
    elif ext == '.png':
        return save_png(image, path)
    else:
        return save_jpg(image, path, quality)
