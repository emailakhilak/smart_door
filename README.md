# Smart Door Accessibility Assistant

A voice assistant that tells a visually impaired person who is at the door, what they
have with them and what they are doing. It runs on a laptop with a webcam.

> "Asha is at the door. I can see a box with them. They are waving."

## Features
- **Face recognition:** YuNet detection, aligned SFace embeddings, low-light correction,
  and voting across frames. Results are *confirmed*, *possibly* or *unknown*.
- **Objects:** YOLO11 (COCO) plus YOLOv8 (Open Images) for parcels, envelopes, bags,
  helmets and more. Only objects on or near the visitor are announced.
- **Actions:** rules on YOLO pose keypoints (waving, phone call, raised hand,
  approaching, leaving, walking past).
- **Speech:** offline text-to-speech on a background thread.
- **History:** visit count and last visit, stored in SQLite.

## How it works
```text
Webcam -> face detection + recognition ---+
       -> pose -> action rules -----------+-> announcer -> speech
       -> object detection (background) --+
```

## Setup (Python 3.10 or newer)
```bash
python -m venv smart_door_env
smart_door_env\Scripts\activate        # Linux/macOS: source smart_door_env/bin/activate
pip install -r requirements.txt
python download_models.py              # once, needs internet
```

## Use
```bash
python register_visitor.py             # register a person
python register_visitor.py --list
python register_visitor.py --delete "Name"
python main.py                         # start; press Q to quit
python main.py --source clip.mp4       # run on a video file
```
Everything runs offline after the models are downloaded.

## Testing
```bash
pip install -r requirements-dev.txt
python -m pytest
```

## Accuracy
Put photos that were not used for registration in `test_data/<name>/`, and strangers in
`test_data/unknown/`, then run `python evaluate.py`. Tune the thresholds in `config.py`.

*Results: not yet measured.*

## Limitations
- Poor light, masks, strong side angles and distance still reduce accuracy.
- There is no anti-spoofing: a photo of a registered person can be recognised.
  Do not use this to unlock a door.
- Action recognition uses hand-written rules, not a trained action model.
- Object detection can miss items or name them wrongly.

## Privacy
Only face embeddings are stored, locally. Register people only with their consent.

## Licensing
This project uses [Ultralytics YOLO](https://github.com/ultralytics/ultralytics), which is
licensed under AGPL-3.0.
