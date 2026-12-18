import csv
from datetime import datetime
from pathlib import Path
import cv2


class Recorder:
    """Appends locked plates to a CSV and (optionally) saves the best crop."""

    def __init__(self, out_dir, save_crops=True):
        self.dir = Path(out_dir)
        self.crops = self.dir / "plates"
        self.dir.mkdir(parents=True, exist_ok=True)
        if save_crops:
            self.crops.mkdir(exist_ok=True)
        self.save_crops = save_crops
        self.csv_path = self.dir / "plates.csv"
        if not self.csv_path.exists():
            with open(self.csv_path, "w", newline="") as f:
                csv.writer(f).writerow(["timestamp", "track_id", "plate", "confidence", "agreement", "votes"])

    def save(self, rec):
        ts = datetime.fromtimestamp(rec.ts)
        with open(self.csv_path, "a", newline="") as f:
            csv.writer(f).writerow([ts.isoformat(timespec="seconds"), rec.track_id, rec.text,
                                    f"{rec.conf:.3f}", f"{rec.agreement:.3f}", rec.votes])
        if self.save_crops and rec.crop is not None:
            cv2.imwrite(str(self.crops / f"{ts:%Y%m%d_%H%M%S}_{rec.text}.jpg"), rec.crop)
