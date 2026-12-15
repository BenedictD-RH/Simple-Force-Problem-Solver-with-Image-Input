
import re
import cv2
import numpy as np
import easyocr

_EZ = None


def _ocr_words(g):
    global _EZ
    if _EZ is None:
        _EZ = easyocr.Reader(["en"], gpu=False)
    out = []
    for box, txt, conf in _EZ.readtext(g, min_size=5, text_threshold=0.5,
                                        low_text=0.2, add_margin=0.15):
        xs = [p[0] for p in box]; ys = [p[1] for p in box]
        out.append((txt, float(conf), min(xs), min(ys), max(xs), max(ys)))
    return out

def _ocr_char(crop):
    allow = "NWFTfmgaA0123456789"
    global _EZ
    if _EZ is None:
        _EZ = easyocr.Reader(["en"], gpu=False)
    best = (None, 0.0)
    for _, txt, conf in _EZ.readtext(crop, allowlist=allow, min_size=5,
                                        text_threshold=0.4, low_text=0.2):
        if conf > best[1]:
            best = (txt.strip(), float(conf))
    return best

def read_text(gray, scale=2, pad=40):
    g = cv2.copyMakeBorder(gray, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=255)
    g = cv2.resize(g, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    words = []
    for txt, conf, x1, y1, x2, y2 in _ocr_words(g):
        txt = txt.strip()
        if not re.search(r"[A-Za-z0-9]", txt):
            continue
        words.append({"text": txt, "conf": conf,
                      "bbox": (int(x1 / scale - pad), int(y1 / scale - pad),
                               int(x2 / scale - pad), int(y2 / scale - pad))})
    return words

def group_lines(words):
    lines = []
    for w in sorted(words, key=lambda w: w["bbox"][0]):
        x1, y1, x2, y2 = w["bbox"]
        h = max(y2 - y1, 1); cy = (y1 + y2) / 2
        for L in lines:
            lx1, ly1, lx2, ly2 = L["bbox"]
            lh = max(ly2 - ly1, h)
            if abs(cy - (ly1 + ly2) / 2) < 0.6 * lh and 0 <= x1 - lx2 < 1.5 * lh:
                L["text"] += " " + w["text"]
                L["bbox"] = (min(lx1, x1), min(ly1, y1), max(lx2, x2), max(ly2, y2))
                break
        else:
            lines.append({"text": w["text"], "bbox": w["bbox"]})
    return lines

def text_mask(shape, words, pad=2):
    m = np.zeros(shape, np.uint8)
    for w in words:
        x1, y1, x2, y2 = w["bbox"]
        m[max(0, y1 - pad):y2 + pad + 1, max(0, x1 - pad):x2 + pad + 1] = 255
    return m
