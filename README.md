# ANPR - Live Number Plate Recognition

Python · OpenCV · Ultralytics YOLO · PaddleOCR

## What it does
- Detects vehicles (tracked with ByteTrack) and number plates across the **whole frame** (YOLO)
- Reads plates **only inside a custom 4-point monitoring zone**
- **Skips bikes** (motorcycle/bicycle) automatically
- Waits until the plate is **fully in view** (not touching the frame edge, big enough, sane aspect ratio, fully inside the zone, not blurry)
- Reads each plate over **multiple frames** and uses per-character weighted **voting** to lock the final number
- **Live dashboard**: plate zoom, confidence bar, recent plates list
- Logs locked plates to `output/plates.csv` and saves crops to `output/plates/`

## Setup
```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### Plate detection weights (required)
The vehicle model (`yolov8n.pt`) downloads automatically. The **plate detector is a
custom YOLO model that is not bundled**. Get one and save it as
`weights/license_plate.pt` (or pass `--plate-model path.pt`):
- Search "license plate detection" on Roboflow Universe / Hugging Face for a pretrained
  YOLOv8/YOLO11 model, **or**
- Train your own with `yolo detect train data=plates.yaml model=yolov8n.pt epochs=100`
  on a plate dataset (Indian-plate datasets work best for Indian plates).

Check the licence of whatever model/dataset you use.

## Run
```bash
python main.py --source 0                    # webcam
python main.py --source traffic.mp4          # video file
python main.py --source rtsp://user:pw@ip/stream
python main.py --select-zone                 # redraw zone
python main.py --source traffic.mp4 --save-video demo.mp4
```
First run asks you to click 4 corners of the zone (ENTER saves to `zone.json`).
Keys: `Q`/`ESC` quit · `Z` redraw zone · `S` screenshot.

## How a plate flows through the pipeline
1. Vehicle model tracks cars/buses/trucks/bikes; plate model finds plates.
2. Each plate is assigned to the smallest vehicle box containing it. Bike -> skipped.
3. Plate centre must be inside the zone, and the whole plate must pass the "fully in view" gate.
4. Every `ocr_interval` frames the crop is preprocessed and read by PaddleOCR.
5. Text is cleaned; with `plate_format: indian` look-alike characters (O/0, I/1, S/5, B/8...)
   are fixed by position and format-valid reads get a vote bonus.
6. Reads accumulate per vehicle. Once there are `min_votes` reads with enough
   per-character agreement and confidence, the plate **locks** and OCR stops for that vehicle.

## Tuning (config.yaml)
| Problem | Try |
|---|---|
| Never locks | lower `lock_ratio` / `min_lock_conf`, raise `max_votes`, lower `min_sharpness` |
| Wrong plates locked | raise `min_votes`, `lock_ratio`; make the zone smaller/closer to the camera |
| "waiting: too small" | lower `min_plate_w/h` or move the zone nearer the camera |
| Slow | smaller `imgsz`, higher `ocr_interval`, `frame_skip: 1`, use a GPU (`device: "0"`) |
| Non-Indian plates | set `plate_format: none` |

## Notes
- A plate must be linked to a tracked vehicle; plates with no vehicle box are ignored.
- Only use this on footage/locations where you are legally permitted to capture plates.

## Tests
```bash
python tests/test_core.py          # voting, plate text, zone
python tests/smoke_pipeline.py     # full pipeline with fake detector + OCR
```
