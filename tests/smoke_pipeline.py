"""End-to-end smoke test with fake detector/OCR (no models needed)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import random
import numpy as np
import cv2
from anpr.config import Config
from anpr.detector import Vehicle, Plate
from anpr.pipeline import ANPRPipeline
from anpr.dashboard import Dashboard
from anpr.zone import Zone


class FakeDet:
    def __init__(self): self.t = 0
    def vehicles(self, f):
        self.t += 1
        return [Vehicle(1, 2, .9, (300, 200, 800, 650)),          # car, plate inside zone
                Vehicle(2, 3, .9, (900, 300, 1100, 650))]         # bike
    def plates(self, f):
        return [Plate(.9, (480, 520, 640, 570)), Plate(.9, (960, 560, 1040, 600)),
                Plate(.9, (2, 2, 100, 40))]


class FakeOCR:
    def read(self, crop):
        t = "MP09AB1234"
        if random.random() < .4:
            t = t[:5] + random.choice("8BE") + t[6:]
        return t, random.uniform(.7, .95)


cfg = Config(min_sharpness=0, ocr_interval=1, display_height=480, dedupe_seconds=0)
random.seed(0)
pipe = ANPRPipeline(cfg, Zone([(.1, .2), (.9, .2), (.95, .95), (.05, .95)]), FakeDet(), FakeOCR())
dash = Dashboard(cfg)
rng = np.random.default_rng(0)
base = (rng.random((720, 1280, 3)) * 255).astype(np.uint8)   # noisy -> passes sharpness
for i in range(1, 15):
    ann = pipe.process(base, i)
    out = dash.render(ann, pipe.live, pipe.recent, 25.0, i, pipe.display_text)
assert len(pipe.recent) == 1, pipe.recent
assert pipe.recent[0].text == "MP09AB1234", pipe.recent[0].text
assert pipe.states[2].status == "pending" and not pipe.states[2].votes.reads  # bike never read
cv2.imwrite("/tmp/smoke.jpg", out)
print("smoke ok ->", pipe.recent[0].text, f"{pipe.recent[0].conf:.2f}", out.shape)
