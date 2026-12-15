
import cv2
import numpy as np

def find_pulleys(bw, min_r=8, max_r_frac=0.25, min_fill=0.85, tmask=None):
    H, W = bw.shape
    closed = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    cnts, _ = cv2.findContours(closed, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    out = []
    for c in cnts:
        a = cv2.contourArea(c)
        if a < np.pi * min_r ** 2:
            continue
        (cx, cy), r = cv2.minEnclosingCircle(c)
        if r <= max_r_frac * min(H, W) and a / (np.pi * r * r) >= min_fill:
            if _mostly_text(tmask, cx - r, cy - r, 2 * r, 2 * r):
                continue
            out.append({"center": (float(cx), float(cy)), "r": float(r)})
    return out

def find_blocks(bw, min_area_frac=0.002, min_side_frac=0.02, min_extent=0.9, tmask=None):
    H, W = bw.shape
    min_area = min_area_frac * H * W
    min_side = min_side_frac * min(H, W)
    closed = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    cnts, _ = cv2.findContours(closed, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    blocks = []
    for c in cnts:
        area = cv2.contourArea(c)
        if area < min_area:
            continue
        x, y, w, h = cv2.boundingRect(c)
        if min(w, h) < min_side or area / (w * h) < min_extent:
            continue
        if _mostly_text(tmask, x, y, w, h):
            continue
        (_, _), (rw, rh), _ = cv2.minAreaRect(c)
        if min(rw, rh) / max(rw, rh, 1) < 0.2:
            continue
        blocks.append((x, y, w, h))
    return blocks

def find_lines(bw, min_len=25):
    segs = cv2.HoughLinesP(bw, 1, np.pi / 360, threshold=30,
                           minLineLength=min_len, maxLineGap=4)
    return [] if segs is None else [tuple(map(int, s)) for s in np.asarray(segs).reshape(-1, 4)]

def stroke_width(bw):
    dt = cv2.distanceTransform(bw, cv2.DIST_L2, 3)
    vals = dt[(dt > 0.5) & (dt < 3)]
    return 2 * np.median(vals) if vals.size else 2.0

def find_arrowheads(bw, tmask=None, k=None, min_area=20, max_area=400,
                    min_fill=0.65, max_march=8):
    work = bw.copy()
    if tmask is not None:
        work[tmask > 0] = 0
    if k is None:
        k = int(round(stroke_width(bw))) + 2
        k += (k % 2 == 0)
    core = cv2.morphologyEx(work, cv2.MORPH_OPEN,
                            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    cnts, _ = cv2.findContours(core, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    heads = []
    for c in cnts:
        area = cv2.contourArea(c)
        if not (min_area < area < max_area):
            continue
        tri_area, _ = cv2.minEnclosingTriangle(c)
        if tri_area <= 0 or area / tri_area < min_fill:
            continue
        m = np.zeros_like(bw); cv2.drawContours(m, [c], -1, 255, -1)
        ys, xs = np.nonzero(m)
        P = np.column_stack([xs, ys]).astype(float)
        cen = P.mean(0)
        _, _, vt = np.linalg.svd(P - cen, full_matrices=False)
        ax = vt[0]
        proj = (P - cen) @ ax
        lo, hi = proj.min(), proj.max(); span = hi - lo

        def width(sel):
            q = (P[sel] - cen) @ vt[1]
            return q.max() - q.min() if sel.any() else 0
        d = ax if width(proj > hi - 0.25 * span) < width(proj < lo + 0.25 * span) else -ax
        pd = (P - cen) @ d
        tip = cen + d * pd.max()
        base = cen + d * pd.min()
        for _ in range(max_march):
            nxt = tip + d
            x, y = int(round(nxt[0])), int(round(nxt[1]))
            if 0 <= y < bw.shape[0] and 0 <= x < bw.shape[1] and bw[y, x] > 0:
                tip = nxt
            else:
                break
        heads.append({"tip": tip, "base": base, "dir": d, "contour": c})
    return heads

def find_arrowheads_multiscale(bw, tmask=None, circles=(), ks=(3, 5, 7), min_shaft=25):
    cands = []
    for k in ks:
        for h in find_arrowheads(bw, tmask, k=k):
            tail, _ = trace_shaft(bw, h, circles=circles)
            cands.append((float(np.linalg.norm(tail - h["tip"])), h))
    kept = []
    for L, h in sorted(cands, key=lambda t: -t[0]):        # longest shaft first
        if L < min_shaft:
            continue
        if any(np.linalg.norm(h["tip"] - k["tip"]) < 8 for k in kept):   # same head at another scale
            continue
        kept.append(h)
    return kept
    
def trace_shaft(bw, head, circles=(), max_len=3000, gap=2, half=3, margin=3):
    d = head["dir"].copy(); h, w = bw.shape
    p = head["base"].copy(); centers = [p.copy()]; miss = 0
    for _ in range(max_len):
        n = np.array([-d[1], d[0]])
        q = p - d
        if any(np.hypot(q[0] - c["center"][0], q[1] - c["center"][1]) < c["r"] + margin
                for c in circles):
            break
        hits = []
        for off in range(-half, half + 1):
            r = q + n * off
            xx, yy = int(round(r[0])), int(round(r[1]))
            if not (0 <= yy < h and 0 <= xx < w):
                return centers[-1], _fit_dir(centers, d)
            if bw[yy, xx] > 0:
                hits.append(off)
        if hits:
            off = min(hits, key=abs)
            run = [o for o in hits if abs(o - off) <= 3]
            q = q + n * float(np.mean(run)) * 0.5
            p = q; centers.append(p.copy()); miss = 0
            if len(centers) > 12:
                d = _shaft_dir(centers[-12:], d)
        else:
            p = q; miss += 1
            if miss > gap:
                break
    return centers[-1], _fit_dir(centers, d)

def _mostly_text(tmask, x, y, w, h, frac=0.5):
    if tmask is None:
        return False
    x, y = max(int(x), 0), max(int(y), 0)
    patch = tmask[y:y + int(h), x:x + int(w)]
    return patch.size > 0 and (patch > 0).mean() > frac

def _fit_dir(centers, fallback, trim=3):
    pts = np.array(centers, float)
    if len(pts) > 2 * trim + 4:
        pts = pts[trim:-trim]
    if len(pts) < 6:
        return _shaft_dir(centers, fallback)
    vx, vy, _, _ = cv2.fitLine(pts.astype(np.float32), cv2.DIST_L2, 0, 0.01, 0.01).ravel()
    v = np.array([vx, vy], float)
    if v @ (pts[0] - pts[-1]) < 0:
        v = -v
    return v


def _shaft_dir(centers, fallback):
    pts = np.array(centers, float)
    if len(pts) < 6:
        return fallback
    v = pts[0] - pts[-1] 
    L = np.linalg.norm(v)
    return v / L if L > 1e-6 else fallback
