"""Downloads the model files into models/. Run once, with internet."""
import urllib.request

import config

ZOO = "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models"
ULTRALYTICS = "https://github.com/ultralytics/assets/releases/download/v8.3.0"

MODELS = {
    config.FACE_DETECTOR: f"{ZOO}/face_detection_yunet/{config.FACE_DETECTOR.name}",
    config.FACE_RECOGNIZER: f"{ZOO}/face_recognition_sface/{config.FACE_RECOGNIZER.name}",
    config.OBJECT_MODEL: f"{ULTRALYTICS}/{config.OBJECT_MODEL.name}",
    config.EXTRA_OBJECT_MODEL: f"{ULTRALYTICS}/{config.EXTRA_OBJECT_MODEL.name}",
    config.POSE_MODEL: f"{ULTRALYTICS}/{config.POSE_MODEL.name}",
}


def main():
    config.MODELS_DIR.mkdir(exist_ok=True)
    for path, url in MODELS.items():
        if path.exists():
            print(f"Already there: {path.name}")
            continue
        print(f"Downloading {path.name} ...")
        partial = path.with_suffix(path.suffix + ".part")
        for attempt in range(1, 4):
            try:
                urllib.request.urlretrieve(url, partial)
                break
            except OSError as error:  # includes incomplete downloads
                if attempt == 3:
                    raise SystemExit(f"Download failed: {error}\nRun this script again.")
                print(f"  Interrupted, retrying ({attempt}/3)...")
        partial.replace(path)  # only a complete download gets the real name
    print("All models are ready.")


if __name__ == "__main__":
    main()
