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