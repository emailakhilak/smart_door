"""Measure recognition accuracy on your own test photos.

test_data/<registered name>/*.jpg   photos of registered people (not used to register)
test_data/unknown/*.jpg             photos of people who are NOT registered
"""
import time
from pathlib import Path

import cv2

from database.db_manager import init_db, load_gallery
from utils.face_recognition import UNKNOWN, FaceEngine, match


def main(folder="test_data"):
    init_db()
    gallery, engine = load_gallery(), FaceEngine()
    counts = dict(known=0, correct=0, wrong_name=0, false_reject=0,
                  unknown=0, false_accept=0, no_face=0)
    seconds, images = 0.0, 0
    for path in sorted(Path(folder).glob("*/*")):
        image = cv2.imread(str(path))
        if image is None:
            continue
        start = time.perf_counter()
        faces = engine.detect(image)
        if not faces:
            counts["no_face"] += 1
            continue
        largest = max(faces, key=lambda f: f[2] * f[3])
        result = match(engine.embed(image, largest), gallery)
        seconds, images = seconds + time.perf_counter() - start, images + 1
        expected = path.parent.name
        if expected == "unknown":
            counts["unknown"] += 1
            counts["false_accept"] += result.status != UNKNOWN
        else:
            counts["known"] += 1
            if result.status == UNKNOWN:
                counts["false_reject"] += 1
            else:
                counts["correct" if result.name == expected else "wrong_name"] += 1
    if not images:
        print(f"No faces found in {folder}/. See the instructions at the top of evaluate.py.")
        return
    for key, value in counts.items():
        print(f"{key:14}{value}")
    if counts["known"]:
        print(f"Known people correct: {counts['correct'] / counts['known']:.1%}")
    if counts["unknown"]:
        print(f"Strangers accepted:   {counts['false_accept'] / counts['unknown']:.1%}")
    print(f"Average time per face: {1000 * seconds / images:.0f} ms")


if __name__ == "__main__":
    main()
