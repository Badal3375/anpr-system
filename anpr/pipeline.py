"""Core ANPR logic: detect -> associate -> gate -> OCR -> vote -> lock."""
import time
from collections import deque
from dataclasses import dataclass, field

import cv2
import numpy as np

from .platetext import clean, fix_indian, format_plate, is_valid_indian
from .voting import Consensus, PlateVoter, TrackVotes

CLASS_NAMES = {1: "bicycle", 2: "car", 3: "bike", 5: "bus", 7: "truck"}

# BGR colours
C_ZONE, C_LOCK, C_READ, C_WAIT, C_OUT, C_BIKE, C_CAR = (
    (255, 200, 0), (80, 220, 80), (0, 200, 255), (0, 140, 255), (110, 110, 110), (150, 150, 150), (255, 160, 60))


@dataclass
class Record:
    text: str
    conf: float
    agreement: float
    votes: int
    track_id: int
    ts: float
    crop: np.ndarray | None = None


@dataclass
class LiveView:
    crop: np.ndarray | None = None
    text: str = ""
    conf: float = 0.0
    status: str = ""          # reading | locked
    track_id: int = -1
    frame: int = -10**9


@dataclass
class VehicleState:
    votes: TrackVotes
    last_seen: int = 0
    last_ocr: int = -10**9
    status: str = "pending"   # pending | locked | failed
    result: Consensus | None = None
    best_crop: np.ndarray | None = None
    best_score: float = 0.0


@dataclass
class PlateInfo:
    xyxy: tuple
    conf: float
    owner: object = None
    status: str = ""
    label: str = ""


class ANPRPipeline:
    def __init__(self, cfg, zone, detector, ocr, recorder=None):
        self.cfg, self.zone, self.detector, self.ocr, self.recorder = cfg, zone, detector, ocr, recorder
        self.voter = PlateVoter(cfg.min_votes, cfg.max_votes, cfg.lock_ratio, cfg.min_lock_conf)
        self.states: dict[int, VehicleState] = {}
        self.recent: deque[Record] = deque(maxlen=20)
        self.live = LiveView()
        self._last_text_time: dict[str, float] = {}

    # ------------------------------------------------------------------ helpers
    def _state(self, tid, idx) -> VehicleState:
        st = self.states.get(tid)
        if st is None:
            st = self.states[tid] = VehicleState(TrackVotes(self.cfg.valid_bonus))
        st.last_seen = idx
        return st

    @staticmethod
    def _owner(plate_box, vehicles):
        """Smallest vehicle box that contains the plate centre."""
        cx, cy = (plate_box[0] + plate_box[2]) / 2, (plate_box[1] + plate_box[3]) / 2
        best, best_area = None, 1e18
        for v in vehicles:
            x1, y1, x2, y2 = v.xyxy
            px, py = 0.03 * (x2 - x1), 0.03 * (y2 - y1)
            if x1 - px <= cx <= x2 + px and y1 - py <= cy <= y2 + py:
                area = (x2 - x1) * (y2 - y1)
                if area < best_area:
                    best, best_area = v, area
        return best

    def _fully_in_view(self, box, shape):
        c = self.cfg
        h, w = shape[:2]
        x1, y1, x2, y2 = box
        m = c.edge_margin
        if x1 < m or y1 < m or x2 > w - m or y2 > h - m:
            return False, "touching edge"
        bw, bh = x2 - x1, y2 - y1
        if bw < c.min_plate_w or bh < c.min_plate_h:
            return False, "too small"
        if not c.min_aspect <= bw / bh <= c.max_aspect:
            return False, "bad aspect"
        if c.require_full_plate_in_zone and not self.zone.contains_box(box, w, h):
            return False, "not fully in zone"
        return True, ""

    def _crop(self, frame, box):
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = box
        px, py = (x2 - x1) * self.cfg.crop_pad, (y2 - y1) * self.cfg.crop_pad
        x1, y1 = max(0, int(x1 - px)), max(0, int(y1 - py))
        x2, y2 = min(w, int(x2 + px)), min(h, int(y2 + py))
        return frame[y1:y2, x1:x2].copy()

    def _set_live(self, idx, crop, text, conf, status, tid):
        self.live = LiveView(crop, text, conf, status, tid, idx)

    def _lock(self, tid, st, cons, idx):
        st.status, st.result = "locked", cons
        now = time.time()
        if now - self._last_text_time.get(cons.text, 0) < self.cfg.dedupe_seconds:
            return
        self._last_text_time[cons.text] = now
        rec = Record(cons.text, cons.confidence, cons.agreement, cons.votes, tid, now, st.best_crop)
        self.recent.appendleft(rec)
        if self.recorder:
            self.recorder.save(rec)

    def display_text(self, text):
        return format_plate(text, self.cfg.plate_format)

    # --------------------------------------------------------------------- main
    def process(self, frame, idx):
        cfg = self.cfg
        h, w = frame.shape[:2]
        vehicles = self.detector.vehicles(frame)
        plates = self.detector.plates(frame)
        for v in vehicles:
            if v.track_id >= 0:
                self._state(v.track_id, idx)

        infos, candidates = [], {}
        for p in plates:
            info = PlateInfo(p.xyxy, p.conf)
            infos.append(info)
            owner = self._owner(p.xyxy, vehicles)
            info.owner = owner
            if owner is None or owner.track_id < 0:
                info.status = "no_vehicle"
            elif owner.cls in cfg.skip_classes:
                info.status = "bike"
            elif not self.zone.contains(((p.xyxy[0] + p.xyxy[2]) / 2, (p.xyxy[1] + p.xyxy[3]) / 2), w, h):
                info.status = "outside"
            else:
                prev = candidates.get(owner.track_id)
                if prev is None or p.conf > prev.conf:
                    if prev is not None:
                        prev.status = "duplicate"
                    candidates[owner.track_id] = info
                else:
                    info.status = "duplicate"

        for tid, info in candidates.items():
            st = self.states[tid]
            if st.status == "locked":
                info.status, info.label = "locked", self.display_text(st.result.text)
                self._set_live(idx, st.best_crop, st.result.text, st.result.confidence, "locked", tid)
                continue
            if st.status == "failed":
                info.status = "failed"
                continue
            ok, reason = self._fully_in_view(info.xyxy, frame.shape)
            if not ok:
                info.status, info.label = "waiting", reason
                continue
            info.status = "reading"
            if idx - st.last_ocr < cfg.ocr_interval:
                continue
            crop = self._crop(frame, info.xyxy)
            if crop.size == 0:
                continue
            sharp = cv2.Laplacian(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()
            if sharp < cfg.min_sharpness:
                info.label = "blurry"
                continue
            st.last_ocr = idx
            raw, conf = self.ocr.read(crop)
            text = clean(raw)
            valid = False
            if cfg.plate_format == "indian":
                text = fix_indian(text)
                valid = is_valid_indian(text)
            if not cfg.min_text_len <= len(text) <= cfg.max_text_len or conf < cfg.min_read_conf:
                continue
            st.votes.add(text, conf, valid)
            if sharp * conf > st.best_score:
                st.best_score, st.best_crop = sharp * conf, crop
            status, cons = self.voter.evaluate(st.votes)
            if cons is None:
                continue
            if status == "locked":
                self._lock(tid, st, cons, idx)
                info.status, info.label = "locked", self.display_text(cons.text)
                self._set_live(idx, st.best_crop, cons.text, cons.confidence, "locked", tid)
            elif status == "failed":
                st.status = "failed"
                info.status = "failed"
            else:
                info.label = f"{self.display_text(cons.text)}  {cons.total_reads}/{cfg.min_votes}"
                self._set_live(idx, crop, cons.text, cons.confidence, "reading", tid)

        if idx % 60 == 0:
            for tid in [t for t, s in self.states.items() if idx - s.last_seen > cfg.state_ttl]:
                del self.states[tid]

        return self._annotate(frame, vehicles, infos)

    # ------------------------------------------------------------------ drawing
    def _annotate(self, frame, vehicles, infos):
        out = frame.copy()
        h, w = out.shape[:2]
        poly = self.zone.pixels(w, h)
        overlay = out.copy()
        cv2.fillPoly(overlay, [poly], C_ZONE)
        out = cv2.addWeighted(overlay, 0.12, out, 0.88, 0)
        cv2.polylines(out, [poly], True, C_ZONE, 2)

        for v in vehicles:
            x1, y1, x2, y2 = map(int, v.xyxy)
            skip = v.cls in self.cfg.skip_classes
            col = C_BIKE if skip else C_CAR
            cv2.rectangle(out, (x1, y1), (x2, y2), col, 1)
            tag = f"{CLASS_NAMES.get(v.cls, v.cls)} #{v.track_id}" + (" (skipped)" if skip else "")
            st = self.states.get(v.track_id)
            if st and st.status == "locked":
                tag = self.display_text(st.result.text)
            self._label(out, tag, (x1, y1 - 6), col)

        colors = {"locked": C_LOCK, "reading": C_READ, "waiting": C_WAIT, "failed": (60, 60, 220)}
        for i in infos:
            col = colors.get(i.status)
            if col is None:     # bike / outside / no_vehicle / duplicate -> thin grey box
                cv2.rectangle(out, tuple(map(int, i.xyxy[:2])), tuple(map(int, i.xyxy[2:])), C_OUT, 1)
                continue
            x1, y1, x2, y2 = map(int, i.xyxy)
            cv2.rectangle(out, (x1, y1), (x2, y2), col, 2)
            text = i.label or i.status
            self._label(out, text, (x1, y2 + 18), col)
        return out

    @staticmethod
    def _label(img, text, org, col):
        x, y = max(0, org[0]), max(14, org[1])
        cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1, cv2.LINE_AA)
