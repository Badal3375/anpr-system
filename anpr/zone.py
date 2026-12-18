"""4-point monitoring zone (stored normalised, so it survives resolution changes)."""
import json
from pathlib import Path
import cv2
import numpy as np

DEFAULT = [(0.15, 0.45), (0.85, 0.45), (0.95, 0.95), (0.05, 0.95)]


class Zone:
    def __init__(self, norm_pts=None):
        self.norm = np.array(norm_pts or DEFAULT, dtype=float)
        self._cache = {}

    # ---- persistence ----
    @classmethod
    def load(cls, path):
        p = Path(path)
        if not p.exists():
            return None
        return cls(json.loads(p.read_text())["points"])

    def save(self, path):
        Path(path).write_text(json.dumps({"points": self.norm.tolist()}, indent=2))

    # ---- geometry ----
    def pixels(self, w, h) -> np.ndarray:
        key = (w, h)
        if key not in self._cache:
            self._cache[key] = (self.norm * [w, h]).astype(np.int32)
        return self._cache[key]

    def contains(self, pt, w, h) -> bool:
        poly = self.pixels(w, h).reshape(-1, 1, 2).astype(np.float32)
        return cv2.pointPolygonTest(poly, (float(pt[0]), float(pt[1])), False) >= 0

    def contains_box(self, box, w, h) -> bool:
        x1, y1, x2, y2 = box
        return all(self.contains(c, w, h) for c in ((x1, y1), (x2, y1), (x2, y2), (x1, y2)))


def select_zone(frame, max_width=1280):
    """Click 4 corners. ENTER = save, R = reset, U = undo, Q/ESC = cancel."""
    h, w = frame.shape[:2]
    scale = min(1.0, max_width / w)
    base = cv2.resize(frame, None, fx=scale, fy=scale) if scale < 1 else frame.copy()
    pts = []
    win = "Select monitoring zone - click 4 points, ENTER to save"

    def on_mouse(event, x, y, *_):
        if event == cv2.EVENT_LBUTTONDOWN and len(pts) < 4:
            pts.append((x, y))

    cv2.namedWindow(win)
    cv2.setMouseCallback(win, on_mouse)
    result = None
    while True:
        view = base.copy()
        for i, p in enumerate(pts):
            cv2.circle(view, p, 5, (0, 255, 255), -1)
            cv2.putText(view, str(i + 1), (p[0] + 8, p[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        if len(pts) > 1:
            cv2.polylines(view, [np.array(pts, np.int32)], len(pts) == 4, (255, 200, 0), 2)
        msg = f"{len(pts)}/4 points | ENTER save | U undo | R reset | Q cancel"
        cv2.putText(view, msg, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4)
        cv2.putText(view, msg, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.imshow(win, view)
        k = cv2.waitKey(30) & 0xFF
        if k in (13, 10) and len(pts) == 4:
            vh, vw = base.shape[:2]
            result = Zone([(x / vw, y / vh) for x, y in pts])
            break
        if k in (ord("r"), ord("R")):
            pts.clear()
        if k in (ord("u"), ord("U")) and pts:
            pts.pop()
        if k in (ord("q"), 27):
            break
    cv2.destroyWindow(win)
    return result
