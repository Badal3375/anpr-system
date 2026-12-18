"""Live dashboard: camera view + side panel (plate zoom, confidence, recent plates)."""
import time
import cv2
import numpy as np

BG, CARD, TXT, DIM = (28, 24, 24), (46, 40, 40), (240, 240, 240), (150, 150, 150)
GREEN, AMBER, RED = (80, 220, 80), (0, 200, 255), (60, 60, 220)
FONT = cv2.FONT_HERSHEY_SIMPLEX


def _fit(img, box_w, box_h):
    h, w = img.shape[:2]
    s = min(box_w / w, box_h / h)
    return cv2.resize(img, (max(1, int(w * s)), max(1, int(h * s))),
                      interpolation=cv2.INTER_CUBIC if s > 1 else cv2.INTER_AREA)


def _put(img, text, org, scale=0.6, col=TXT, th=1):
    cv2.putText(img, text, org, FONT, scale, col, th, cv2.LINE_AA)


class Dashboard:
    PANEL_W = 420

    def __init__(self, cfg):
        self.cfg = cfg

    def render(self, frame, live, recent, fps, frame_idx, fmt=lambda t: t):
        H = self.cfg.display_height
        s = H / frame.shape[0]
        view = cv2.resize(frame, (int(frame.shape[1] * s), H))
        panel = np.full((H, self.PANEL_W, 3), BG, np.uint8)
        pad, cw = 20, self.PANEL_W - 40

        _put(panel, "ANPR LIVE", (pad, 36), 0.9, TXT, 2)
        _put(panel, f"{fps:4.1f} FPS", (self.PANEL_W - 105, 36), 0.6, DIM)
        cv2.line(panel, (pad, 50), (pad + cw, 50), CARD, 2)

        # ---- live read card
        _put(panel, "PLATE ZOOM", (pad, 78), 0.5, DIM)
        cv2.rectangle(panel, (pad, 88), (pad + cw, 208), CARD, -1)
        active = live.crop is not None and frame_idx - live.frame <= self.cfg.live_hold
        if active:
            z = _fit(live.crop, cw - 16, 104)
            x0 = pad + (cw - z.shape[1]) // 2
            y0 = 88 + (120 - z.shape[0]) // 2
            panel[y0:y0 + z.shape[0], x0:x0 + z.shape[1]] = z
            col = GREEN if live.status == "locked" else AMBER
            _put(panel, fmt(live.text) if live.text else "...", (pad, 252), 1.0, col, 2)
            _put(panel, "LOCKED" if live.status == "locked" else "READING (voting)", (pad, 278), 0.55, col)
            _put(panel, f"CONFIDENCE  {live.conf * 100:4.0f}%", (pad, 308), 0.5, DIM)
            cv2.rectangle(panel, (pad, 318), (pad + cw, 332), CARD, -1)
            bar_col = GREEN if live.conf >= 0.8 else AMBER if live.conf >= 0.6 else RED
            cv2.rectangle(panel, (pad, 318), (pad + int(cw * min(1.0, live.conf)), 332), bar_col, -1)
        else:
            _put(panel, "Waiting for a plate in the zone...", (pad + 14, 154), 0.55, DIM)

        # ---- recent list
        _put(panel, "RECENT PLATES", (pad, 370), 0.5, DIM)
        row_h, y = 66, 382
        for rec in list(recent)[: max(0, (H - y - 10) // row_h)]:
            cv2.rectangle(panel, (pad, y), (pad + cw, y + row_h - 8), CARD, -1)
            if rec.crop is not None and rec.crop.size:
                t = _fit(rec.crop, 120, row_h - 20)
                panel[y + 6:y + 6 + t.shape[0], pad + 6:pad + 6 + t.shape[1]] = t
            _put(panel, fmt(rec.text), (pad + 140, y + 26), 0.62, TXT, 2)
            _put(panel, f"{rec.conf * 100:.0f}%  |  {time.strftime('%H:%M:%S', time.localtime(rec.ts))}",
                 (pad + 140, y + 46), 0.45, DIM)
            y += row_h
        return np.hstack([view, panel])
