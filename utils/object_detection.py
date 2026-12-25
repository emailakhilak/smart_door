"""Finds things the visitor has with them, using two YOLO models."""
import config

# model class name (lower case) -> spoken name
COMMON = {
    "backpack": "backpack", "handbag": "handbag", "suitcase": "suitcase",
    "umbrella": "umbrella", "cell phone": "phone", "laptop": "laptop",
    "book": "book", "bottle": "bottle", "cup": "cup", "bicycle": "bicycle",
    "motorcycle": "motorcycle", "dog": "dog", "cat": "cat", "vase": "vase",
    "tie": "tie", "knife": "knife", "scissors": "pair of scissors",
    "baseball bat": "bat",
}
EXTRA = {
    "box": "box", "envelope": "envelope", "plastic bag": "plastic bag",
    "luggage and bags": "bag", "briefcase": "briefcase", "flower": "flower",
    "helmet": "helmet", "bicycle helmet": "helmet", "hat": "hat",
    "glasses": "pair of glasses", "sunglasses": "pair of sunglasses",
    "crutch": "crutch", "wheelchair": "wheelchair", "camera": "camera",
    "pizza": "pizza", "cake": "cake", "tool": "tool", "ladder": "ladder",
    "hammer": "hammer", "toy": "toy", "balloon": "balloon",
    "tablet computer": "tablet", "handgun": "gun", "knife": "knife",
}
RISKY = {"knife", "gun"}


def near(box, person, margin=0.25):
    """Is the object's centre on or close to the person? Boxes are x1,y1,x2,y2."""
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    mx = (person[2] - person[0]) * margin
    my = (person[3] - person[1]) * margin
    return person[0] - mx <= cx <= person[2] + mx and person[1] - my <= cy <= person[3] + my


class ObjectDetector:
    def __init__(self):
        from ultralytics import YOLO
        self.models = []
        for path, names, confidence in (
                (config.OBJECT_MODEL, COMMON, config.OBJECT_CONFIDENCE),
                (config.EXTRA_OBJECT_MODEL, EXTRA, config.EXTRA_OBJECT_CONFIDENCE)):
            if not path.exists():
                raise FileNotFoundError(f"{path.name} is missing. Run: python download_models.py")
            self.models.append((YOLO(str(path)), names, confidence))

    def detect(self, frame):
        """Return a list of (spoken_name, box)."""
        found = []
        for model, names, threshold in self.models:
            result = model(frame, conf=threshold, verbose=False)[0]
            for box in result.boxes:
                name = names.get(model.names[int(box.cls)].lower())
                if name is None:
                    continue
                if name in RISKY and float(box.conf) < config.RISKY_OBJECT_CONFIDENCE:
                    continue
                found.append((name, box.xyxy[0].tolist()))
        return found
