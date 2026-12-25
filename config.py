"""All paths and tunable settings live here."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODELS_DIR = ROOT / "models"
DB_PATH = ROOT / "database" / "smart_door.db"

FACE_DETECTOR = MODELS_DIR / "face_detection_yunet_2023mar.onnx"
FACE_RECOGNIZER = MODELS_DIR / "face_recognition_sface_2021dec.onnx"
OBJECT_MODEL = MODELS_DIR / "yolo11s.pt"             # 80 COCO classes
EXTRA_OBJECT_MODEL = MODELS_DIR / "yolov8s-oiv7.pt"  # 600 Open Images classes
POSE_MODEL = MODELS_DIR / "yolo11n-pose.pt"

# Face recognition (cosine similarity of SFace embeddings)
FACE_DETECT_SCORE = 0.8
MIN_FACE_SIZE = 60             # pixels
POSSIBLE_THRESHOLD = 0.363     # OpenCV's recommended SFace threshold
CONFIRMED_THRESHOLD = 0.45     # raise this if strangers get accepted
CONFIRM_MARGIN = 0.05          # lead needed over the second-best person
TOP_K = 3
REGISTRATION_PHOTOS = 20

# Objects
OBJECT_CONFIDENCE = 0.45
EXTRA_OBJECT_CONFIDENCE = 0.30
RISKY_OBJECT_CONFIDENCE = 0.60
OBJECT_INTERVAL = 0.7          # seconds between object scans

# Announcements
SETTLE_SECONDS = 1.5           # watch a new visitor this long before speaking
ABSENCE_RESET_SECONDS = 5.0    # after this, the next person is a new visit
ACTION_REPEAT_SECONDS = 15.0
