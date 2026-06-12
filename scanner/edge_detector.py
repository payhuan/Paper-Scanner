"""
纸张边缘检测 v3

混合策略：颜色分割 + 边缘检测 + 迭代精化

1. 颜色空间分析（LAB/HSV）找出"纸张色"区域 → 初始掩码
2. 在掩码边界附近做 Canny 边缘检测 → 候选边缘
3. 轮廓评分（面积 + 矩形度 + 边贴合度）
4. 沿边搜索真实边缘 → 局部直线拟合 → 交点精化
5. Hough 直线回退
"""

import cv2
import numpy as np
from typing import Optional, Tuple, List


def _ensure_odd(n: int) -> int:
    return n + 1 if n % 2 == 0 else n


# ================================================================
# 颜色分割：找出"纸张颜色"区域
# ================================================================

def _paper_mask(image: np.ndarray) -> np.ndarray:
    """
    基于 LAB + HSV 颜色空间找出纸张区域。

    纸张特征：
    - LAB: L 高（亮），a/b 接近 128（中性色）
    - HSV: S 低（低饱和度），V 高（亮）

    返回：0-255 二值掩码（255=纸张）
    """
    h, w = image.shape[:2]

    # ---- LAB 空间：亮度 + 中性色 ----
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    L, a, b = cv2.split(lab)

    # L > 阈值（纸张比桌面亮），阈值用 Otsu
    _, L_bin = cv2.threshold(L, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # a/b 通道接近 128 = 中性白/灰
    a_diff = np.abs(a.astype(np.float32) - 128)
    b_diff = np.abs(b.astype(np.float32) - 128)
    neutral = ((a_diff < 20) & (b_diff < 20)).astype(np.uint8) * 255

    # ---- HSV 空间：低饱和度 ----
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    S = hsv[:, :, 1]
    _, S_bin = cv2.threshold(S, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    # ---- 融合 ----
    # 纸张 = 亮度较高 AND (中性色 OR 低饱和度)
    combined = (L_bin.astype(np.float32) * 0.5 +
                neutral.astype(np.float32) * 0.25 +
                S_bin.astype(np.float32) * 0.25)
    combined = (combined > 150).astype(np.uint8) * 255

    # 形态学：闭合小孔洞，然后取最大连通区域
    ksz = max(5, min(w, h) // 100)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (_ensure_odd(ksz), _ensure_odd(ksz)))
    combined = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, kernel, iterations=3)

    # 取最大连通区域（应该是纸张）
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(combined, connectivity=8)
    if num_labels < 2:
        return combined

    # 跳过背景(0)，找最大
    largest_label = 1
    largest_area = stats[1, cv2.CC_STAT_AREA]
    for i in range(2, num_labels):
        area = stats[i, cv2.CC_STAT_AREA]
        if area > largest_area:
            largest_area = area
            largest_label = i

    mask = (labels == largest_label).astype(np.uint8) * 255

    return mask


# ================================================================
# 边缘检测（在掩码边界做）
# ================================================================

def _edge_on_boundary(mask: np.ndarray, gray: np.ndarray) -> np.ndarray:
    """
    只在颜色掩码边界附近做 Canny。

    这样桌面纹理、背景物体就不会干扰边缘检测。
    """
    # 掩码边界
    boundary = cv2.Canny(mask, 50, 150)

    # 膨胀边界带（在边界周围形成一个搜索带）
    ksz = max(5, min(gray.shape) // 80)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (_ensure_odd(ksz), _ensure_odd(ksz)))
    search_zone = cv2.dilate(boundary, kernel, iterations=2)

    # 只在搜索区域内做多阈值 Canny
    gray_f = gray.astype(np.float32)
    median = np.median(gray[search_zone > 0]) if np.any(search_zone > 0) else np.median(gray)

    edge_sum = np.zeros_like(gray, dtype=np.float32)
    for sigma in [0.15, 0.25, 0.33, 0.40]:
        lo = int(max(10, (1.0 - sigma) * median))
        hi = int(min(255, (1.0 + sigma) * median))
        if hi <= lo:
            hi = lo * 2
        e = cv2.Canny(gray, lo, hi)
        # 只保留搜索区内的边缘
        e = cv2.bitwise_and(e, search_zone)
        edge_sum += e.astype(np.float32)

    edge_sum /= 255.0
    edges = (edge_sum >= 2).astype(np.uint8) * 255

    # 连接断边
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel, iterations=1)

    # 如果这个策略产生的边缘太少，回退到全图多阈值 Canny
    if cv2.countNonZero(edges) < gray.shape[0] * 2:
        edge_sum = np.zeros_like(gray, dtype=np.float32)
        for sigma in [0.15, 0.25, 0.33, 0.40, 0.50]:
            lo = int(max(10, (1.0 - sigma) * median))
            hi = int(min(255, (1.0 + sigma) * median))
            if hi <= lo:
                hi = lo * 2
            edge_sum += cv2.Canny(gray, lo, hi).astype(np.float32)
        edges = (edge_sum / 255.0 >= 2).astype(np.uint8) * 255
        edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)

    return edges


# ================================================================
# 轮廓 → 四边形 + 评分
# ================================================================

def _contour_to_quad(contour: np.ndarray) -> Optional[np.ndarray]:
    """尝试多种 epsilon 将轮廓近似为四边形。"""
    peri = cv2.arcLength(contour, True)
    best, best_score = None, -1
    for eps in np.arange(0.01, 0.08, 0.005):
        approx = cv2.approxPolyDP(contour, eps * peri, True)
        if len(approx) != 4 or not cv2.isContourConvex(approx):
            continue
        pts = approx.reshape(4, 2).astype(np.float32)
        # 过滤退化
        sides = [np.linalg.norm(pts[i] - pts[(i + 1) % 4]) for i in range(4)]
        if min(sides) < 30:
            continue
        score = cv2.contourArea(approx)
        if score > best_score:
            best_score = score
            best = pts
    return best


def _score_quad(quad: np.ndarray, edges: np.ndarray, img_area: float) -> float:
    """
    对四边形打分。

    维度：
    - 面积/图像面积（理想 0.15~0.85）
    - 矩形度：面积 / 最小外接矩形面积
    - 边贴合度：四边形边上有多少 Canny 边缘像素
    """
    area = cv2.contourArea(quad.astype(np.float32).reshape(-1, 1, 2))
    area_ratio = area / img_area

    # 面积分
    if area_ratio < 0.05 or area_ratio > 0.95:
        area_score = 0.0
    else:
        area_score = np.exp(-((area_ratio - 0.45) ** 2) / 0.06)

    # 矩形度
    hull = cv2.convexHull(quad.astype(np.float32).reshape(-1, 1, 2))
    hull_area = cv2.contourArea(hull)
    rect_score = area / hull_area if hull_area > 1 else 0.0

    # 边贴合度：沿四边形边采样，检查边缘图上该位置是否有边缘
    edge_score = 0.0
    for i in range(4):
        p1 = quad[i]
        p2 = quad[(i + 1) % 4]
        length = np.linalg.norm(p2 - p1)
        if length < 10:
            continue
        samples = max(5, int(length / 10))
        hits = 0
        for t in np.linspace(0, 1, samples):
            x = int(p1[0] + t * (p2[0] - p1[0]))
            y = int(p1[1] + t * (p2[1] - p1[1]))
            if 0 <= x < edges.shape[1] and 0 <= y < edges.shape[0]:
                if edges[y, x] > 0:
                    hits += 1
        edge_score += hits / samples
    edge_score /= 4.0

    return area_score * 0.35 + rect_score * 0.25 + edge_score * 0.40


# ================================================================
# 线段拟合精化（沿边搜索真实边缘 → 局部 RANSAC 直线 → 求交点）
# ================================================================

def _refine_corners_by_edge(
    gray: np.ndarray,
    edges: np.ndarray,
    corners: np.ndarray,
    search_band: int = 40
) -> np.ndarray:
    """
    对每条边：沿法线方向搜索最近 Canny 边缘点 → 用 RANSAC 直线拟合 →
    两条相邻边的直线求交点 → 新角点。

    这保证角点精确落在实际纸张边缘上。
    """
    refined = corners.copy()

    # 先按边提取边缘点，拟合4条直线
    fitted_lines = []
    edge_pairs = [(0, 1), (1, 2), (2, 3), (3, 0)]

    for idx_a, idx_b in edge_pairs:
        p1 = corners[idx_a]
        p2 = corners[idx_b]
        direction = p2 - p1
        length = np.linalg.norm(direction)
        if length < 10:
            fitted_lines.append(None)
            continue
        direction /= length
        normal = np.array([-direction[1], direction[0]])

        # 沿边均匀采样 + 法线搜索边缘点
        num_samples = max(15, int(length / 3))
        edge_pts = []
        for t in np.linspace(0, 1, num_samples):
            base = p1 + t * (p2 - p1)
            best_d, best_pt = float('inf'), None
            for d in range(-search_band, search_band + 1, 2):
                pt = base + normal * d
                x, y = int(round(pt[0])), int(round(pt[1]))
                if 0 <= x < gray.shape[1] and 0 <= y < gray.shape[0]:
                    if edges[y, x] > 0:
                        if abs(d) < abs(best_d):
                            best_d = d
                            best_pt = pt
            if best_pt is not None and abs(best_d) < search_band * 0.75:
                edge_pts.append(best_pt)

        # RANSAC 直线拟合
        if len(edge_pts) >= 5:
            pts_arr = np.array(edge_pts, dtype=np.float32)
            [vx, vy, x0, y0] = cv2.fitLine(pts_arr, cv2.DIST_L2, 0, 0.01, 0.01)
            fitted_lines.append((vx[0], vy[0], x0[0], y0[0]))
        else:
            fitted_lines.append(None)

    # 用直线交点更新角点
    for i in range(4):
        line_prev = fitted_lines[(i - 1) % 4]  # 左边
        line_curr = fitted_lines[i]              # 右边

        if line_prev is None or line_curr is None:
            continue

        # 两条直线求交点
        vx1, vy1, x01, y01 = line_prev
        vx2, vy2, x02, y02 = line_curr

        # 解: (x01 + t1*vx1, y01 + t1*vy1) = (x02 + t2*vx2, y02 + t2*vy2)
        A = np.array([[vx1, -vx2], [vy1, -vy2]], dtype=np.float64)
        b = np.array([x02 - x01, y02 - y01], dtype=np.float64)

        det = A[0, 0] * A[1, 1] - A[0, 1] * A[1, 0]
        if abs(det) < 1e-10:
            continue

        t = np.linalg.solve(A, b)
        intersection = np.array([x01 + t[0] * vx1, y01 + t[0] * vy1], dtype=np.float32)

        # 约束：移动不超过 search_band * 2
        shift = np.linalg.norm(intersection - corners[i])
        if shift < search_band * 2:
            refined[i] = intersection

    return refined


# ================================================================
#  Hough 直线回退
# ================================================================

def _hough_detect(gray: np.ndarray) -> Optional[np.ndarray]:
    """概率 Hough 找4条最外侧直线 → 交点 → 四角。"""
    h, w = gray.shape[:2]
    edges = cv2.Canny(gray, 50, 150)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=80,
                            minLineLength=min(w, h) // 5, maxLineGap=60)
    if lines is None or len(lines) < 4:
        return None

    # 按角度分为水平/垂直两组
    h_lines, v_lines = [], []
    for line in lines:
        x1, y1, x2, y2 = line[0]
        dx, dy = x2 - x1, y2 - y1
        ang = abs(np.degrees(np.arctan2(dy, dx + 1e-10))) % 180
        if ang > 90:
            ang = 180 - ang
        if ang < 35 or ang > 145:
            h_lines.append(line[0])
        else:
            v_lines.append(line[0])

    if len(h_lines) < 2 or len(v_lines) < 2:
        return None

    # 取最外侧
    h_lines.sort(key=lambda l: (l[1] + l[3]) / 2)
    v_lines.sort(key=lambda l: (l[0] + l[2]) / 2)
    top, bottom = h_lines[0], h_lines[-1]
    left, right = v_lines[0], v_lines[-1]

    def intersect(l1, l2):
        x1, y1, x2, y2 = l1
        x3, y3, x4, y4 = l2
        d = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
        if abs(d) < 1e-10:
            return None
        px = ((x1 * y2 - y1 * x2) * (x3 - x4) - (x1 - x2) * (x3 * y4 - y3 * x4)) / d
        py = ((x1 * y2 - y1 * x2) * (y3 - y4) - (y1 - y2) * (x3 * y4 - y3 * x4)) / d
        return np.array([px, py], dtype=np.float32)

    tl = intersect(top, left)
    tr = intersect(top, right)
    br = intersect(bottom, right)
    bl = intersect(bottom, left)
    if any(p is None for p in [tl, tr, br, bl]):
        return None
    return np.float32([tl, tr, br, bl])


# ================================================================
#  主入口
# ================================================================

def detect_corners(
    image: np.ndarray,
    use_refinement: bool = True,
    min_area_ratio: float = 0.05
) -> np.ndarray:
    """
    检测纸张四角。

    混合管线：
    1. LAB/HSV 颜色分割 → 纸张掩码
    2. 掩码边界附近的 Canny 多阈值边缘
    3. 轮廓查找 → 四边形评分
    4. 沿边搜索真实边缘 → RANSAC 直线拟合 → 交点精化
    5. Hough 直线回退
    """
    h, w = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    img_area = h * w

    # Step 1: 颜色分割找纸张
    paper_mask = _paper_mask(image)

    # Step 2: 在掩码边界附近做边缘检测
    edges = _edge_on_boundary(paper_mask, gray)

    # Step 3: 找轮廓 → 四边形 → 评分
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    contours = [c for c in contours if cv2.contourArea(c) > img_area * min_area_ratio]

    candidates = []
    for c in contours:
        quad = _contour_to_quad(c)
        if quad is not None:
            score = _score_quad(quad, edges, img_area)
            candidates.append((score, quad))

    # 也尝试直接用掩码轮廓
    mask_contours, _ = cv2.findContours(paper_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for c in mask_contours:
        quad = _contour_to_quad(c)
        if quad is not None:
            score = _score_quad(quad, edges, img_area) + 0.1  # 颜色掩码加分
            candidates.append((score, quad))

    if candidates:
        candidates.sort(key=lambda x: x[0], reverse=True)
        corners = candidates[0][1]
    else:
        hough = _hough_detect(gray)
        if hough is not None:
            corners = hough
        else:
            mw, mh = int(w * 0.05), int(h * 0.05)
            corners = np.float32([[mw, mh], [w - mw - 1, mh],
                                  [w - mw - 1, h - mh - 1], [mw, h - mh - 1]])

    # Step 4: 排序
    corners = order_corners(corners)

    # Step 5: 边搜索 + RANSAC 拟合精化
    if use_refinement:
        corners = _refine_corners_by_edge(gray, edges, corners)

    return corners


def order_corners(pts: np.ndarray) -> np.ndarray:
    """排序为 [TL, TR, BR, BL]"""
    pts = pts.reshape(4, 2)
    rect = np.zeros((4, 2), dtype=np.float32)
    y_sorted = pts[np.argsort(pts[:, 1]), :]
    top2, bot2 = y_sorted[:2], y_sorted[2:]
    top2 = top2[np.argsort(top2[:, 0]), :]
    bot2 = bot2[np.argsort(bot2[:, 0]), :]
    rect[0], rect[1] = top2[0], top2[1]
    rect[3], rect[2] = bot2[0], bot2[1]
    return rect
