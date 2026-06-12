"""
批量处理模块

提供目录扫描和批量处理功能，支持进度回调。
"""

import os
import cv2
import time
from typing import List, Callable, Optional


def _collect_images(
    input_paths: List[str],
    extensions: tuple = ('.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif')
) -> List[str]:
    """
    收集所有待处理的图像文件路径。

    Args:
        input_paths: 输入路径列表（可以是文件或目录）
        extensions: 支持的图像扩展名

    Returns:
        图像文件绝对路径列表
    """
    files = []
    for path in input_paths:
        path = os.path.abspath(path)
        if os.path.isfile(path):
            ext = os.path.splitext(path)[1].lower()
            if ext in extensions:
                files.append(path)
        elif os.path.isdir(path):
            for root, _, filenames in os.walk(path):
                for fname in sorted(filenames):
                    ext = os.path.splitext(fname)[1].lower()
                    if ext in extensions:
                        files.append(os.path.join(root, fname))
    return files


def batch_process(
    input_paths: List[str],
    output_dir: str,
    mode: str = 'color',
    progress_callback: Optional[Callable[[int, int, str], None]] = None,
    stop_check: Optional[Callable[[], bool]] = None
) -> List[dict]:
    """
    批量处理图像。

    Args:
        input_paths: 输入路径列表（文件/目录）
        output_dir: 输出目录
        mode: 'color' 或 'bw'
        progress_callback: 进度回调 (current, total, filename)
        stop_check: 中断检查回调，返回 True 时停止

    Returns:
        结果列表 [{'input': path, 'output': path, 'success': bool, 'error': str, 'time': float}, ...]
    """
    from .processor import PaperScanner

    files = _collect_images(input_paths)
    total = len(files)
    results = []

    if not files:
        return results

    os.makedirs(output_dir, exist_ok=True)
    scanner = PaperScanner()

    for idx, filepath in enumerate(files, 1):
        if stop_check and stop_check():
            break

        if progress_callback:
            progress_callback(idx, total, os.path.basename(filepath))

        result = {
            'input': filepath,
            'output': None,
            'success': False,
            'error': None,
            'time': 0.0,
        }

        try:
            t0 = time.perf_counter()

            # 生成输出文件名
            basename = os.path.splitext(os.path.basename(filepath))[0]
            suffix = '_scanned' if mode == 'color' else '_bw'
            out_name = f"{basename}{suffix}.jpg"
            out_path = os.path.join(output_dir, out_name)

            output = scanner.process(filepath, mode=mode)
            from .exporter import save_jpg
            save_jpg(output['scanned'], out_path, quality=95)

            elapsed = time.perf_counter() - t0
            result['output'] = out_path
            result['success'] = True
            result['time'] = elapsed

        except Exception as e:
            result['error'] = str(e)

        results.append(result)

    return results
