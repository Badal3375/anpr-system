#!/usr/bin/env python3
"""Standalone zone selector:  python tools/select_zone.py --source 0"""
import argparse
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from anpr.config import load_config
from anpr.zone import select_zone

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="config.yaml")
ap.add_argument("--source")
a = ap.parse_args()
cfg = load_config(a.config)
src = a.source or cfg.source
cap = cv2.VideoCapture(int(src) if src.isdigit() else src)
ok, frame = cap.read()
if not ok:
    raise SystemExit(f"Cannot read from {src}")
zone = select_zone(frame)
if zone:
    zone.save(cfg.zone_file)
    print("Saved", cfg.zone_file)
else:
    print("Cancelled")
