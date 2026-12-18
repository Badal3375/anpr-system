#!/usr/bin/env python3
"""ANPR - live number-plate recognition.

  python main.py --source 0                 # webcam
  python main.py --source traffic.mp4       # video file
  python main.py --source rtsp://...        # IP camera
  python main.py --select-zone              # (re)draw the 4-point monitoring zone
"""
import argparse
import time
from pathlib import Path

import cv2

from anpr.config import load_config
from anpr.zone import Zone, select_zone


def open_source(src: str):
    return cv2.VideoCapture(int(src) if src.isdigit() else src)


def main():
    ap = argparse.ArgumentParser(description="Live ANPR")
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--source", help="override config source")
    ap.add_argument("--plate-model", help="override plate weights path")
    ap.add_argument("--select-zone", action="store_true", help="draw a new monitoring zone first")
    ap.add_argument("--save-video", metavar="OUT.mp4", help="write the dashboard to a video file")
    ap.add_argument("--no-display", action="store_true", help="headless (no window)")
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.source:
        cfg.source = args.source
    if args.plate_model:
        cfg.plate_model = args.plate_model

    cap = open_source(cfg.source)
    ok, frame = cap.read()
    if not ok:
        raise SystemExit(f"Cannot read from source: {cfg.source}")

    zone = None if args.select_zone else Zone.load(cfg.zone_file)
    if zone is None:
        if args.no_display:
            zone = Zone()
        else:
            print("Draw the monitoring zone (4 clicks, ENTER to save)...")
            zone = select_zone(frame) or Zone()
            zone.save(cfg.zone_file)
            print(f"Zone saved to {cfg.zone_file}")

    # heavy imports after the cheap checks so errors show up fast
    from anpr.dashboard import Dashboard
    from anpr.detector import Detector
    from anpr.ocr import PlateOCR
    from anpr.pipeline import ANPRPipeline
    from anpr.recorder import Recorder

    print("Loading models...")
    pipe = ANPRPipeline(cfg, zone, Detector(cfg), PlateOCR(), Recorder(cfg.output_dir, cfg.save_crops))
    dash = Dashboard(cfg)

    writer, idx, fps, t_prev = None, 0, 0.0, time.time()
    print("Running. Keys: Q/ESC quit | Z redraw zone | S screenshot")
    while True:
        if idx > 0:
            ok, frame = cap.read()
            if not ok:
                break
        idx += 1
        if cfg.frame_skip and idx % (cfg.frame_skip + 1):
            continue

        annotated = pipe.process(frame, idx)
        now = time.time()
        fps = 0.9 * fps + 0.1 / max(1e-6, now - t_prev) if fps else 1 / max(1e-6, now - t_prev)
        t_prev = now
        out = dash.render(annotated, pipe.live, pipe.recent, fps, idx, pipe.display_text)

        if args.save_video:
            if writer is None:
                writer = cv2.VideoWriter(args.save_video, cv2.VideoWriter_fourcc(*"mp4v"),
                                         max(1.0, cap.get(cv2.CAP_PROP_FPS) or 25), (out.shape[1], out.shape[0]))
            writer.write(out)
        if args.no_display:
            continue

        cv2.imshow("ANPR", out)
        k = cv2.waitKey(1) & 0xFF
        if k in (ord("q"), 27):
            break
        if k in (ord("z"), ord("Z")):
            new = select_zone(frame)
            if new:
                zone.norm, zone._cache = new.norm, {}
                zone.save(cfg.zone_file)
        if k in (ord("s"), ord("S")):
            p = Path(cfg.output_dir) / f"screenshot_{int(now)}.jpg"
            cv2.imwrite(str(p), out)
            print("saved", p)

    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()
    print(f"Done. Locked plates are in {cfg.output_dir}/plates.csv")


if __name__ == "__main__":
    main()
