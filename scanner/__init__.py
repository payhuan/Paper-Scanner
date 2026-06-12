"""
Paper Scanner — 纸张扫描工具核心库

用法:
    from scanner import PaperScanner

    scanner = PaperScanner()
    result = scanner.process('input.jpg', mode='color')
    cv2.imwrite('output.jpg', result['scanned'])

    # 批量处理
    from scanner.batch import batch_process
    results = batch_process(['./photos/'], './output/', mode='bw')
"""

from .processor import PaperScanner
from .edge_detector import detect_corners, order_corners
from .transformer import four_point_transform
from .shadow_remover import remove_shadow
from .enhancer import enhance, enhance_color, enhance_bw
from .exporter import save_jpg, save_png, save_pdf, save_image
from .batch import batch_process

__all__ = [
    'PaperScanner',
    'detect_corners',
    'order_corners',
    'four_point_transform',
    'remove_shadow',
    'enhance',
    'enhance_color',
    'enhance_bw',
    'save_jpg',
    'save_png',
    'save_pdf',
    'save_image',
    'batch_process',
]
