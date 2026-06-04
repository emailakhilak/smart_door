from ultralytics import YOLO

model = YOLO("yolov8n.pt")

RELEVANT_OBJECTS = {
    "backpack", "handbag", "suitcase", "umbrella",
    "cell phone", "laptop", "book", "bottle",
    "cup", "bag", "box", "bicycle", "motorcycle",
    "dog", "cat", "flower", "vase", "chair"
}

# Friendly names for speech
OBJECT_SPEECH_NAMES = {
    "cell phone": "cell phone",
    "handbag": "handbag",
    "backpack": "backpack",
    "suitcase": "suitcase",
    "umbrella": "umbrella",
    "laptop": "laptop",
    "bottle": "bottle",
    "cup": "cup",
    "book": "book",
    "bicycle": "bicycle",
    "dog": "dog",
    "cat": "cat",
}

def detect_objects(frame):
    results = model(frame, verbose=False)
    detected = []
    for result in results:
        for box in result.boxes:
            label = model.names[int(box.cls)]
            confidence = float(box.conf)
            if label in RELEVANT_OBJECTS and confidence > 0.5:
                # Use friendly speech name if available
                speech_name = OBJECT_SPEECH_NAMES.get(label, label)
                detected.append(speech_name)
    return list(set(detected))