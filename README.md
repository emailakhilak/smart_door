# Smart Door Accessibility Assistant

[![tests](https://github.com/emailakhilak/smart_door/actions/workflows/tests.yml/badge.svg)](https://github.com/emailakhilak/smart_door/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/python-3.10%20--%203.12-blue)

A voice assistant that tells a visually impaired person who is at the door, what they
have with them and what they are doing. It runs on a laptop with a webcam.

> "Akhila is at the door. I can see a box with them. They are waving."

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
```mermaid
flowchart LR
    W[Webcam] --> F[Face detection<br>YuNet]
    W --> P[Pose<br>YOLO11]
    W --> O[Objects<br>YOLO11 + Open Images]
    F --> R[Recognition<br>SFace + voting]
    P --> A[Action rules]
    R --> N[Announcer]
    A --> N
    O --> N
    N --> S[Speech]
    N <--> D[(Visit history<br>SQLite)]
```

## Design decisions
| Decision | Reason |
|---|---|
| Vote across several frames | One blurred or turned frame should not change the name |
| Three results: confirmed, possibly, unknown | A blind user should know when the system is unsure |
| Object detection on a background thread | It is the slowest model, so the video does not wait for it |
| Speech on its own thread | Talking does not freeze the camera |
| Announcement logic separate from the camera | It can be tested without a webcam or models |

## Project structure
```text
main.py               live assistant
register_visitor.py   add, list or delete visitors
evaluate.py           measure recognition accuracy
download_models.py    fetch model files
config.py             paths and thresholds
utils/                faces, objects, actions, announcements, speech
database/             SQLite storage
tests/                automated tests
```

## Setup (Python 3.10 or newer)
```bash
git clone https://github.com/emailakhilak/smart_door.git
cd smart_door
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
