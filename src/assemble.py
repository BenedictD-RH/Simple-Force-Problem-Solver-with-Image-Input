import re
import cv2
import numpy as np

from shapes import trace_shaft
from text import _ocr_char


def math_angle(tail, tip):
    return float(np.degrees(np.arctan2(-(tip[1] - tail[1]), tip[0] - tail[0])))

def pt_seg_dist(p, a, b):
    a = np.asarray(a, float); b = np.asarray(b, float); p = np.asarray(p, float)
    ab = b - a
    t = np.clip(np.dot(p - a, ab) / (np.dot(ab, ab) + 1e-9), 0, 1)
    return float(np.linalg.norm(p - (a + t * ab)))

def pt_rect_dist(p, rect):
    x, y, w, h = rect
    cx, cy = np.clip(p[0], x, x + w), np.clip(p[1], y, y + h)
    return float(np.hypot(p[0] - cx, p[1] - cy))

def recover_label(gray, tail, tip, arrows=(), win=40, scale=4):
    tail = np.asarray(tail, float); tip = np.asarray(tip, float)
    d = (tip - tail) / (np.linalg.norm(tip - tail) + 1e-9)
    best = (None, 0.0)
    gray = gray.copy()
    for a in arrows:                       # paint every arrow white so only labels remain
        cv2.line(gray, tuple(int(v) for v in a["tail"]), tuple(int(v) for v in a["tip"]), 255, 7)
        hm = np.zeros_like(gray); cv2.drawContours(hm, [a["head"]["contour"]], -1, 255, -1)
        hm = cv2.dilate(hm, np.ones((9, 9), np.uint8))
        gray[hm > 0] = 255
    for anchor in (tip + d * win * 0.6, tail - d * win * 0.6):
        cx, cy = int(anchor[0]), int(anchor[1])
        x1, y1 = max(cx - win, 0), max(cy - win, 0)
        crop = gray[y1:cy + win, x1:cx + win]
        if crop.size == 0:
            continue
        crop = cv2.copyMakeBorder(crop, 20, 20, 20, 20, cv2.BORDER_CONSTANT, value=255)
        crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        txt, conf = _ocr_char(crop)
        if txt and conf > best[1]:
            best = (txt, conf)
    return best

_NUM = r"\d+(?:\.\d+)?"
_SYM = r"[A-Za-z\u03bc\u03b8]\w{0,2}"                 # m, F, m1, mu, theta
_UNIT = r"[A-Za-z\u00b0]+(?:/[A-Za-z]+[\u00b22]?)?"    # kg, N, deg, m/s, m/s^2
_KNOWN_UNITS = {"kg", "g", "N", "m", "cm", "s", "m/s", "m/s\u00b2", "m/s2",
                "\u00b0", "deg", "rad"}


def _join(num, unit):
    unit = unit or ""
    return f"{num}{unit}" if unit == "\u00b0" else f"{num} {unit}".strip()


def parse_givens(lines):
    """Numeric givens such as 'm = 2.0 kg' or 'F = 40 N' -> {"m": "2.0 kg", "F": "40 N"}."""
    g = {}

    for L in lines:
        for m in re.finditer(rf"(?<![A-Za-z0-9])({_SYM})\s*=\s*({_NUM})\s*({_UNIT})?", L["text"]):
            g[m.group(1)] = _join(m.group(2), m.group(3))
    for a in lines:
        sym = a["text"].strip()
        if not re.fullmatch(_SYM, sym) or sym in g:
            continue
        for b in lines:
            if b is a:
                continue
            m = re.fullmatch(rf"\s*({_NUM})\s*({_UNIT})\s*", b["text"])
            if not m or m.group(2) not in _KNOWN_UNITS or m.group(2) == sym:
                continue          # (sym == unit: a force label like "N" beside "40 N")
            ax1, ay1, ax2, ay2 = a["bbox"]
            bx1, by1, bx2, by2 = b["bbox"]
            h = max(ay2 - ay1, by2 - by1, 1)
            same_row = abs((ay1 + ay2) / 2 - (by1 + by2) / 2) < 0.6 * h
            if same_row and 0 <= bx1 - ax2 < 3 * h:
                g[sym] = _join(m.group(1), m.group(2))
                break
    return g


def snap_angle(angle, tol=3.0):
    for c in (0.0, 90.0, 180.0, -90.0, -180.0):
        if abs(angle - c) <= tol:
            return 180.0 if abs(c) == 180.0 else c
    return angle


def classify_surface(segs):
    if not segs:
        return None
    x1, y1, x2, y2 = max(segs, key=lambda s: np.hypot(s[2] - s[0], s[3] - s[1]))
    ang = math_angle((x1, y1), (x2, y2))
    ang = ((ang + 90) % 180) - 90                       # fold into (-90, 90]
    is_incline = abs(ang) > 5 and abs(abs(ang) - 90) > 5
    return {"type": "incline" if is_incline else "floor",
            "angle_deg": round(abs(ang), 1) if abs(ang) <= 85 else 90.0,
            "segment": [x1, y1, x2, y2]}


def assemble(gray, bw_clean, heads, blocks, segs, text_lines, pulleys=()):
    surface = classify_surface(segs)

    arrows = []
    for h in heads:
        tail, sdir = trace_shaft(bw_clean, h, circles=pulleys)
        raw = float(np.degrees(np.arctan2(-sdir[1], sdir[0])))
        arrows.append({"head": h, "tail": tail, "tip": h["tip"],
                       "angle_raw": round(raw, 1), "angle": round(snap_angle(raw), 1)})

    pairs = sorted(((pt_seg_dist(((L["bbox"][0] + L["bbox"][2]) / 2,
                                  (L["bbox"][1] + L["bbox"][3]) / 2), a["tail"], a["tip"]), i, j)
                    for i, a in enumerate(arrows) for j, L in enumerate(text_lines)))
    used_a, used_l = set(), set()
    for dist, i, j in pairs:
        if dist > 90 or i in used_a or j in used_l:
            continue
        arrows[i]["label"] = text_lines[j]["text"]; arrows[i]["label_src"] = "ocr"
        used_a.add(i); used_l.add(j)

    ambiguities = []
    for a in arrows:
        if "label" not in a:
            txt, conf = recover_label(gray, a["tail"], a["tip"], arrows)
            if txt:
                a["label"], a["label_src"] = txt, f"recovered({conf:.2f})"
            else:
                a["label"], a["label_src"] = None, "none"
                ambiguities.append(f"unlabeled arrow at {a['angle']} deg")

    forces = []
    for a in arrows:
        ends = (a["tail"], a["tip"])
        on, best = None, 40
        for bi, b in enumerate(blocks):
            dd = min(pt_rect_dist(e, b) for e in ends)
            if dd < best:
                on, best = f"b{bi}", dd
        forces.append({"label": a["label"], "label_src": a["label_src"],
                       "angle_deg": a["angle"], "angle_raw_deg": a["angle_raw"], "on": on,
                       "tail": [round(float(a["tail"][0]), 1), round(float(a["tail"][1]), 1)],
                       "tip": [round(float(a["tip"][0]), 1), round(float(a["tip"][1]), 1)]})

    if pulleys:
        scene_type = "pulley_system"
    elif surface and surface["type"] == "incline":
        scene_type = "incline"
    else:
        scene_type = "horizontal"

    return {"scene": scene_type,
            "bodies": [{"id": f"b{i}", "bbox": list(b)} for i, b in enumerate(blocks)],
            "pulleys": [{"id": f"p{i}", "center": [round(c["center"][0], 1), round(c["center"][1], 1)],
                         "radius": round(c["r"], 1)} for i, c in enumerate(pulleys)],
            "surfaces": [surface] if surface else [],
            "forces": forces,
            "givens": parse_givens(text_lines),
            "text": [{"text": L["text"], "bbox": list(L["bbox"])} for L in text_lines],
            "ambiguities": ambiguities}
