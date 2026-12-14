import easyocr, cv2
import warnings

warnings.filterwarnings("ignore", category=UserWarning, module=r"^torch(\.|$)")
_reader = easyocr.Reader(["en"], gpu=False)

def read_text(gray, scale=2, pad=10):
    g = cv2.copyMakeBorder(gray, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=255)
    g = cv2.resize(g, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)

    out = []
    for box, txt, conf in _reader.readtext(
            g, min_size=5, text_threshold=0.5, low_text=0.2,
            link_threshold=0.4, mag_ratio=1.0, add_margin=0.1):
        xs = [p[0] for p in box]; ys = [p[1] for p in box]
        # map back to original coordinates
        bb = [int((min(xs)) / scale - pad), int((min(ys)) / scale - pad),
              int((max(xs)) / scale - pad), int((max(ys)) / scale - pad)]
        out.append({"text": txt.strip(), "conf": float(conf), "bbox": tuple(bb)})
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