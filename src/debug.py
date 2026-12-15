"""Draw detections on top of the input image to tune thresholds visually."""
import cv2


def draw_overlay(img, scene, out_path):
    vis = img.copy()
    for b in scene.bodies:
        x, y, w, h = b.bbox
        cv2.rectangle(vis, (x, y), (x + w, y + h), (255, 120, 0), 2)
    for p in scene.pulleys:
        cv2.circle(vis, (int(p.center[0]), int(p.center[1])), int(p.radius), (200, 0, 200), 2)
        cv2.putText(vis, p.id, (int(p.center[0]) - 6, int(p.center[1]) + 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 0, 200), 1, cv2.LINE_AA)
    for s in scene.surfaces:
        if s.segment:
            x1, y1, x2, y2 = s.segment
            cv2.line(vis, (x1, y1), (x2, y2), (0, 170, 0), 2)
    for t in scene.text:
        x1, y1, x2, y2 = t.bbox
        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 165, 255), 1)
    for f in scene.forces:
        t0 = tuple(int(v) for v in f.tail); t1 = tuple(int(v) for v in f.tip)
        cv2.line(vis, t0, t1, (0, 0, 255), 1)
        cv2.circle(vis, t1, 4, (0, 0, 255), -1)
        cv2.circle(vis, t0, 3, (255, 0, 255), -1)
        cv2.putText(vis, f"{f.label} {f.angle_deg:.0f}d", (t1[0] + 6, t1[1] + 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 200), 1, cv2.LINE_AA)
    cv2.imwrite(out_path, vis)
