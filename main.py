#!/usr/bin/env python3
"""
Paper Scanner -- CLI

用法:
    python main.py input.jpg                  # 自动输出 output/input_scanned.jpg
    python main.py input.jpg --bw             # 黑白模式
    python main.py input.jpg -o custom.jpg    # 指定输出
    python main.py input.jpg --pdf            # 导出 PDF
    python main.py photos/ --batch            # 批量处理
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scanner import PaperScanner, batch_process, save_image, save_pdf

DEFAULT_OUTPUT_DIR = "output"


def _auto_output(input_path: str, suffix: str, ext: str = ".jpg") -> str:
    """自动生成输出路径: ./output/原文件名_suffix.ext"""
    base = os.path.splitext(os.path.basename(input_path))[0]
    out_dir = os.path.join(os.getcwd(), DEFAULT_OUTPUT_DIR)
    os.makedirs(out_dir, exist_ok=True)
    return os.path.join(out_dir, f"{base}{suffix}{ext}")


def main():
    parser = argparse.ArgumentParser(
        description="Paper Scanner",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python main.py input.jpg                 # 彩色, -> output/input_scanned.jpg
  python main.py input.jpg --bw            # 黑白, -> output/input_scanned.jpg
  python main.py input.jpg -o out.jpg      # 指定输出路径
  python main.py input.jpg --pdf           # -> output/input.pdf
  python main.py photos/ --batch           # -> photos/output/
  python main.py photos/ --batch -o out/   # 指定输出目录
        """
    )

    parser.add_argument("input", help="输入图片路径或目录")
    parser.add_argument("-o", "--output", default=None,
                        help="输出路径 (默认: output/原文件名_scanned.jpg)")
    parser.add_argument("--bw", action="store_true",
                        help="黑白模式 (默认彩色)")
    parser.add_argument("--block-size", type=int, default=0,
                        help="黑白模式阈值窗口，0=自动 (默认0)")
    parser.add_argument("--bw-c", type=int, default=2,
                        help="黑白模式阈值偏移 (默认2)")
    parser.add_argument("--pdf", action="store_true",
                        help="导出为 PDF")
    parser.add_argument("--batch", action="store_true",
                        help="批量处理模式")
    parser.add_argument("--quality", type=int, default=95,
                        help="JPEG 质量 (默认95)")
    parser.add_argument("--verbose", "-v", action="store_true",
                        help="详细输出")

    args = parser.parse_args()
    mode = 'bw' if args.bw else 'color'

    # ---- 批量模式 ----
    if args.batch:
        if not os.path.isdir(args.input):
            print(f"错误: 批量模式下输入必须为目录: {args.input}")
            sys.exit(1)

        output_dir = args.output or os.path.join(os.getcwd(), DEFAULT_OUTPUT_DIR)

        print(f"批量扫描 ({mode})")
        print(f"输入: {args.input}")
        print(f"输出: {output_dir}")
        print("-" * 50)

        def progress_cb(current, total, filename):
            print(f"  [{current}/{total}] {filename}")

        results = batch_process(
            [args.input], output_dir, mode=mode,
            progress_callback=progress_cb
        )

        success = sum(1 for r in results if r['success'])
        fail = len(results) - success
        print("-" * 50)
        print(f"完成! 成功: {success}, 失败: {fail}")

        if fail > 0 and args.verbose:
            for r in results:
                if not r['success']:
                    print(f"  失败: {r['input']} -- {r['error']}")

        sys.exit(0 if fail == 0 else 1)

    # ---- 单张模式 ----
    if not os.path.isfile(args.input):
        print(f"错误: 文件不存在: {args.input}")
        sys.exit(1)

    scanner = PaperScanner()

    if args.verbose:
        print(f"处理: {args.input}")
        print(f"模式: {mode}")

    result = scanner.process(args.input, mode=mode,
                             bw_block_size=args.block_size,
                             bw_c=args.bw_c)

    if args.verbose:
        elapsed = result['time']
        oh, ow = result['shape_original']
        sh, sw = result['shape_scanned']
        print(f"原图: {ow}x{oh}")
        print(f"输出: {sw}x{sh}")
        print(f"耗时: {elapsed:.2f}s")

    scanned = result['scanned']

    # 自动生成输出路径
    if args.output:
        out_path = args.output
    elif args.pdf:
        out_path = _auto_output(args.input, "", ".pdf")
    else:
        out_path = _auto_output(args.input, "_scanned", ".jpg")

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)

    if args.pdf:
        save_pdf([scanned], out_path)
    else:
        save_image(scanned, out_path, quality=args.quality)

    print(f"已保存: {out_path}")


if __name__ == "__main__":
    main()
