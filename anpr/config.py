from dataclasses import dataclass, fields
from pathlib import Path
import yaml


@dataclass
class Config:
    source: str = "0"
    display_height: int = 720
    frame_skip: int = 0
    vehicle_model: str = "yolov8n.pt"
    plate_model: str = "weights/license_plate.pt"
    tracker: str = "bytetrack.yaml"
    device: str = ""
    imgsz: int = 960
    vehicle_conf: float = 0.35
    plate_conf: float = 0.40
    vehicle_classes: tuple = (1, 2, 3, 5, 7)
    skip_classes: tuple = (1, 3)
    zone_file: str = "zone.json"
    edge_margin: int = 6
    min_plate_w: int = 70
    min_plate_h: int = 20
    min_aspect: float = 1.2
    max_aspect: float = 6.5
    require_full_plate_in_zone: bool = True
    min_sharpness: float = 30.0
    ocr_interval: int = 3
    crop_pad: float = 0.06
    min_read_conf: float = 0.45
    min_text_len: int = 6
    max_text_len: int = 11
    plate_format: str = "indian"
    min_votes: int = 4
    max_votes: int = 12
    lock_ratio: float = 0.80
    min_lock_conf: float = 0.60
    valid_bonus: float = 1.5
    state_ttl: int = 150
    live_hold: int = 45
    dedupe_seconds: int = 30
    output_dir: str = "output"
    save_crops: bool = True


def load_config(path: str | None = None) -> Config:
    cfg = Config()
    if path and Path(path).exists():
        data = yaml.safe_load(Path(path).read_text()) or {}
        valid = {f.name for f in fields(Config)}
        for k, v in data.items():
            if k not in valid:
                print(f"[config] ignoring unknown key: {k}")
                continue
            setattr(cfg, k, v)
    cfg.source = str(cfg.source)
    return cfg
