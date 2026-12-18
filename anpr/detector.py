"""YOLO wrappers: tracked vehicles (COCO model) + number plates (custom model)."""
from dataclasses import dataclass
from pathlib import Path
import numpy as np


@dataclass
class Vehicle:
    track_id: int
    cls: int
    conf: float
    xyxy: tuple


@dataclass
class Plate:
    conf: float
    xyxy: tuple


class Detector:
    def __init__(self, cfg):
        from ultralytics import YOLO
        if not Path(cfg.plate_model).exists():
            raise FileNotFoundError(
                f"Plate model not found: {cfg.plate_model}\n"
                "Train or download a YOLO licence-plate detector and put it there "
                "(see README -> 'Plate detection weights')."
            )
        self.cfg = cfg
        self.vehicle_model = YOLO(cfg.vehicle_model)
        self.plate_model = YOLO(cfg.plate_model)
        self._dev = {"device": cfg.device} if cfg.device else {}

    def vehicles(self, frame) -> list[Vehicle]:
        c = self.cfg
        res = self.vehicle_model.track(
            frame, persist=True, tracker=c.tracker, classes=list(c.vehicle_classes),
            conf=c.vehicle_conf, imgsz=c.imgsz, verbose=False, **self._dev)[0]
        b = res.boxes
        if b is None or len(b) == 0:
            return []
        xyxy = b.xyxy.cpu().numpy()
        cls = b.cls.cpu().numpy().astype(int)
        conf = b.conf.cpu().numpy()
        ids = b.id.cpu().numpy().astype(int) if b.id is not None else -np.ones(len(xyxy), int)
        return [Vehicle(int(i), int(k), float(s), tuple(float(v) for v in box))
                for box, k, s, i in zip(xyxy, cls, conf, ids)]

    def plates(self, frame) -> list[Plate]:
        c = self.cfg
        res = self.plate_model.predict(frame, conf=c.plate_conf, imgsz=c.imgsz,
                                       verbose=False, **self._dev)[0]
        b = res.boxes
        if b is None or len(b) == 0:
            return []
        return [Plate(float(s), tuple(float(v) for v in box))
                for box, s in zip(b.xyxy.cpu().numpy(), b.conf.cpu().numpy())]
