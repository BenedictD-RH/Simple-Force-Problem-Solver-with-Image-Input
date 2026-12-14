import easyocr, cv2

_reader = easyocr.Reader(["en"], gpu=False)

def read_text(gray):
    out = []
    for box, txt, conf in _reader.readtext(gray, low_text=0.3):
        xs = [p[0] for p in box]; ys = [p[1] for p in box]
        out.append({"text": txt.strip(), "conf": float(conf),
                    "bbox": (int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys)))})
    return out

def erase_text(bw, items, pad=2):
    clean = bw.copy()
    for it in items:
        x1, y1, x2, y2 = it["bbox"]
        clean[max(0, y1 - pad):y2 + pad, max(0, x1 - pad):x2 + pad] = 0
    return clean

FIXES = {"0": "θ", "u": "μ", "mq": "mg", "m9": "mg", "ma": "ma"}
def normalize(label):
    return FIXES.get(label, label)