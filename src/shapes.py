import cv2, numpy as np

def find_circles(gray):
    c = cv2.HoughCircles(cv2.medianBlur(gray, 5), cv2.HOUGH_GRADIENT,
                         dp=1.2, minDist=30, param1=120, param2=35,
                         minRadius=10, maxRadius=80)
    return [] if c is None else [tuple(x) for x in c[0]]

def find_blocks(bw, min_area=100, min_extent=0.9, min_side=20):
    closed = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    cnts, _ = cv2.findContours(closed, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

    blocks = []
    for c in cnts:
        area = cv2.contourArea(c)
        if area < min_area:
            continue
        x, y, w, h = cv2.boundingRect(c)
        if min(w, h) < min_side:
            continue
        if area / (w * h) < min_extent:         
            continue
        (_, _), (rw, rh), _ = cv2.minAreaRect(c)
        if min(rw, rh) / max(rw, rh, 1) < 0.2: 
            continue
        blocks.append((x, y, w, h))
    return blocks

def find_lines(bw, min_len=25):
    segs = cv2.HoughLinesP(bw, 1, np.pi / 360, threshold=30,
                           minLineLength=min_len, maxLineGap=4)
    return [] if segs is None else [tuple(s) for s in segs]

def find_arrowheads(bw, min_area=20, max_area=500):
    cnts, _ = cv2.findContours(bw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    heads = []
    for c in cnts:
        area = cv2.contourArea(c)
        if not (min_area < area < max_area):
            continue
        hull = cv2.convexHull(c)
        if area / max(cv2.contourArea(hull), 1) < 0.85:
            continue
        tri_area, tri = cv2.minEnclosingTriangle(hull)
        if tri_area <= 0 or area / tri_area < 0.7:
            continue
        pts = tri.reshape(3, 2)
        angs = []
        for i in range(3):
            a, b, c2 = pts[i], pts[(i + 1) % 3], pts[(i + 2) % 3]
            v1, v2 = b - a, c2 - a
            cosang = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-9)
            angs.append(np.degrees(np.arccos(np.clip(cosang, -1, 1))))
        ti = int(np.argmin(angs))
        tip = pts[ti].astype(float)
        base = np.delete(pts, ti, axis=0).mean(axis=0)
        heads.append({"tip": tip, "base": base, "contour": c})
    return heads