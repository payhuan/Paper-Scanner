# Paper Scanner

将手机拍摄的纸张照片自动处理为高清扫描件，完全本地离线运行。

## 功能

- 自动检测纸张边缘（LAB+HSV 颜色分割 + Canny 多阈值 + 线段拟合）
- 透视矫正 + A4 标准比例还原 (1:√2)
- 形态学阴影去除
- 小图自动 Lanczos 放大至 10MP
- 彩色模式：CLAHE + UnsharpMask + 纯白背景
- 黑白模式：中值滤波 + 双边滤波 + 自适应阈值 + 连通域去噪
- Unicode 路径安全读写（Windows 中文路径）
- 批量处理 + PDF 导出

## 安装

```bash
git clone https://github.com/payhuan/Paper-Scanner.git
cd Paper-Scanner
pip install -r requirements.txt
```

## 用法

```bash
# 彩色扫描，自动输出到 output/原文件名_scanned.jpg
python main.py photo.jpg

# 黑白扫描
python main.py photo.jpg --bw

# 导出 PDF
python main.py photo.jpg --pdf

# 指定输出路径
python main.py photo.jpg -o result.jpg

# 批量处理
python main.py photos/ --batch
python main.py photos/ --batch --bw

# 手动调黑白参数
python main.py photo.jpg --bw --block-size 15 --bw-c 3

# 详细输出
python main.py photo.jpg -v
```

## 参数

| 参数 | 默认 | 说明 |
|------|------|------|
| `-o, --output` | `output/原文件名_scanned.jpg` | 输出路径 |
| `--bw` | off | 黑白模式 |
| `--block-size` | 0 (自动) | 阈值窗口大小 |
| `--bw-c` | 2 | 阈值偏移，越大字越黑 |
| `--pdf` | off | 导出 PDF |
| `--batch` | off | 批量模式 |
| `--quality` | 95 | JPEG 质量 |
| `-v, --verbose` | off | 详细输出 |

## 处理管线

```
输入照片
  → Unicode 安全读取
  → 颜色分割 (LAB + HSV)
  → Canny 多阈值 + 轮廓评分 + 四边形拟合
  → 沿边搜索 + RANSAC 直线拟合精化角点
  → 透视矫正 (INTER_CUBIC), A4 比例
  → Bilateral 去纸面纹理
  → Lanczos 放大至 10MP (如需要)
  → LAB-L 通道阴影去除
  → 增强: CLAHE (彩色) / 中值+双边+自适应阈值+连通域去噪 (黑白)
  → 输出
```

## 项目结构

```
scanner/
  edge_detector.py     边缘检测
  transformer.py       透视矫正 + A4 比例
  shadow_remover.py    形态学阴影去除
  enhancer.py          增强 (CLAHE / 自适应阈值)
  exporter.py          JPG + PDF 导出
  batch.py            批量处理
  processor.py        主编排管线
main.py               CLI 入口
requirements.txt      依赖清单
```

## 依赖

- opencv-python-headless
- numpy
- scikit-image
- img2pdf
- Pillow

## License

MIT
