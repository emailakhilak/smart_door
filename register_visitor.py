import cv2
import os
import numpy as np
from deepface import DeepFace
from database.db_manager import init_db, save_multiple_embeddings, name_exists

# ─────────────────────────────────────────────
# CONSTANTS
# ─────────────────────────────────────────────
TARGET_PHOTOS     = 20
MIN_FACE_SIZE     = 60     # lowered so side angles aren't rejected for size
BLUR_THRESHOLD    = 60     # lowered so slightly angled faces aren't rejected
DARK_THRESHOLD    = 40     # lowered slightly for varied lighting
PHOTOS_FOLDER     = "known_faces"

# Paths to DNN model files (in project root folder)
PROTOTXT_PATH  = "deploy.prototxt"
CAFFEMODEL_PATH = "res10_300x300_ssd_iter_140000.caffemodel"

# ─────────────────────────────────────────────
# LOAD DNN FACE DETECTOR
# This detector works at angles, unlike Haar Cascade
# ─────────────────────────────────────────────
def load_detector():
    """
    Load the DNN face detector.
    This detector is much better than Haar Cascade for:
    - Side angles
    - Tilted faces
    - Different lighting conditions
    """
    if not os.path.exists(PROTOTXT_PATH):
        print("ERROR: deploy.prototxt not found!")
        print("Run this command:")
        print('curl -o deploy.prototxt "https://raw.githubusercontent.com/opencv/opencv/master/samples/dnn/face_detector/deploy.prototxt"')
        return None
    if not os.path.exists(CAFFEMODEL_PATH):
        print("ERROR: caffemodel file not found!")
        print("Run this command:")
        print('curl -o res10_300x300_ssd_iter_140000.caffemodel "https://github.com/opencv/opencv_3rdparty/raw/dnn_samples_face_detector_20170830/res10_300x300_ssd_iter_140000.caffemodel"')
        return None

    net = cv2.dnn.readNetFromCaffe(PROTOTXT_PATH, CAFFEMODEL_PATH)
    print("  Face detector loaded successfully!")
    return net

net = load_detector()

# ─────────────────────────────────────────────
# FACE DETECTION using DNN
# ─────────────────────────────────────────────
def detect_faces(frame, confidence_threshold=0.5):
    """
    Detect faces using DNN detector.
    Returns list of (x, y, w, h) boxes.

    confidence_threshold=0.5 means we accept detections
    the model is at least 50% sure about.
    Lowering this finds more faces but may get false positives.
    """
    h, w = frame.shape[:2]

    # Prepare image for DNN
    blob = cv2.dnn.blobFromImage(
        cv2.resize(frame, (300, 300)),
        1.0,
        (300, 300),
        (104.0, 177.0, 123.0)  # mean subtraction values
    )

    net.setInput(blob)
    detections = net.forward()

    faces = []
    for i in range(detections.shape[2]):
        confidence = detections[0, 0, i, 2]

        if confidence > confidence_threshold:
            # Convert from 0-1 coordinates to pixel coordinates
            box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
            x1, y1, x2, y2 = box.astype(int)

            # Convert to (x, y, w, h) format
            bx = max(0, x1)
            by = max(0, y1)
            bw = min(w, x2) - bx
            bh = min(h, y2) - by

            if bw > MIN_FACE_SIZE and bh > MIN_FACE_SIZE:
                faces.append((bx, by, bw, bh))

    return faces


def crop_face(frame, box, padding=20):
    """
    Crop face region with padding.
    Padding keeps forehead and chin for better embeddings.
    """
    x, y, w, h = box
    ih, iw = frame.shape[:2]
    x1 = max(0, x - padding)
    y1 = max(0, y - padding)
    x2 = min(iw, x + w + padding)
    y2 = min(ih, y + h + padding)
    return frame[y1:y2, x1:x2]


# ─────────────────────────────────────────────
# QUALITY CHECKS — relaxed for angled faces
# ─────────────────────────────────────────────
def is_blurry(face_img):
    """
    Check if face is too blurry.
    Angled faces naturally have slightly lower sharpness
    so threshold is lowered to 60 (was 100).
    """
    gray     = cv2.cvtColor(face_img, cv2.COLOR_BGR2GRAY)
    variance = cv2.Laplacian(gray, cv2.CV_64F).var()
    return variance < BLUR_THRESHOLD


def is_too_small(box):
    """Check face is large enough to contain useful features."""
    _, _, w, h = box
    return w < MIN_FACE_SIZE or h < MIN_FACE_SIZE


def is_too_dark(face_img):
    """Check face has enough brightness."""
    gray           = cv2.cvtColor(face_img, cv2.COLOR_BGR2GRAY)
    avg_brightness = np.mean(gray)
    return avg_brightness < DARK_THRESHOLD


def check_quality(face_img, box):
    """
    Run all quality checks.
    Returns (passed, reason_message).
    """
    if is_too_small(box):
        return False, "Too small — move closer to camera"
    if is_blurry(face_img):
        return False, "Too blurry — hold still"
    if is_too_dark(face_img):
        return False, "Too dark — move to brighter area"
    return True, "OK"


# ─────────────────────────────────────────────
# EMBEDDING
# ─────────────────────────────────────────────
def get_embedding(face_img):
    """
    Generate FaceNet embedding from cropped face.
    Returns 128-number numpy array or None.
    """
    try:
        result = DeepFace.represent(
            face_img,
            model_name="Facenet",
            enforce_detection=False
        )
        return np.array(result[0]['embedding'])
    except Exception as e:
        print(f"  Embedding error: {e}")
        return None


# ─────────────────────────────────────────────
# PHOTO SAVING
# ─────────────────────────────────────────────
def save_photo(face_img, name, count):
    """Save cropped face photo to known_faces/name/ folder."""
    folder = os.path.join(PHOTOS_FOLDER, name)
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, f"{name}_{count:02d}.jpg")
    cv2.imwrite(path, face_img)


# ─────────────────────────────────────────────
# DUPLICATE CHECK
# ─────────────────────────────────────────────
def handle_duplicate(name):
    """Ask user what to do if name already registered."""
    print(f"\n  Warning: '{name}' is already registered!")
    print("  1. Update — replace with new photos")
    print("  2. Cancel — keep existing registration")
    while True:
        choice = input("\n  Enter 1 or 2: ").strip()
        if choice == "1":
            return "update"
        elif choice == "2":
            return "cancel"
        else:
            print("  Please enter 1 or 2.")


# ─────────────────────────────────────────────
# DISPLAY HELPER
# ─────────────────────────────────────────────
def draw_status(frame, faces, photos_taken, status_msg, status_color):
    """Draw face boxes, progress, and status on screen."""
    display = frame.copy()

    for (x, y, w, h) in faces:
        cv2.rectangle(display, (x, y), (x+w, y+h), status_color, 2)

    # Black background for text readability
    cv2.rectangle(display, (0, 0), (640, 45), (0,0,0), -1)
    cv2.putText(display,
                f"Photos: {photos_taken}/{TARGET_PHOTOS}  |  {status_msg}",
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                status_color, 1)

    cv2.rectangle(display, (0, display.shape[0]-35), (640, display.shape[0]), (0,0,0), -1)
    cv2.putText(display,
                "ENTER = capture photo    Q = quit",
                (10, display.shape[0]-10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200,200,200), 1)

    return display


# ─────────────────────────────────────────────
# MAIN REGISTRATION LOOP
# ─────────────────────────────────────────────
def register_from_webcam(name):
    """
    Full registration flow:
    1. Check for duplicates
    2. Open webcam
    3. Detect face every frame
    4. On ENTER: check quality and generate embedding
    5. Save all embeddings + photos to disk and database
    """
    if net is None:
        print("Cannot register — face detector not loaded.")
        print("Download the model files first (see instructions above).")
        return

    init_db()

    # Duplicate check
    if name_exists(name):
        choice = handle_duplicate(name)
        if choice == "cancel":
            print(f"\n  Keeping existing registration for '{name}'.")
            return

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("ERROR: Cannot open webcam!")
        return

    print(f"\n  Registering: {name}")
    print(f"  Capture {TARGET_PHOTOS} photos.")
    print(f"  Vary your pose: straight, left, right, up, down, close, far.\n")

    embeddings   = []
    photos_taken = 0
    status_msg   = "Position your face in the frame"
    status_color = (200, 200, 200)

    while photos_taken < TARGET_PHOTOS:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        faces = detect_faces(frame)

        # Live feedback every frame
        if len(faces) == 0:
            status_msg   = "No face detected — move closer or turn more toward camera"
            status_color = (0, 0, 255)
        elif len(faces) > 1:
            status_msg   = "Multiple faces — only one person should be visible"
            status_color = (0, 165, 255)
        else:
            status_msg   = "Face detected — press ENTER to capture"
            status_color = (0, 255, 0)

        display = draw_status(frame, faces, photos_taken, status_msg, status_color)
        cv2.imshow(f"Registering: {name}", display)

        key = cv2.waitKey(30) & 0xFF

        if key == 13:  # ENTER
            if len(faces) == 0:
                print("  Rejected: No face detected")
            elif len(faces) > 1:
                print("  Rejected: Multiple faces in frame")
            else:
                box      = faces[0]
                face_img = crop_face(frame, box)
                passed, reason = check_quality(face_img, box)

                if not passed:
                    print(f"  Rejected: {reason}")
                else:
                    print(f"  Processing photo {photos_taken + 1}...")
                    emb = get_embedding(face_img)
                    if emb is not None:
                        embeddings.append(emb)
                        save_photo(face_img, name, photos_taken + 1)
                        photos_taken += 1
                        print(f"  Accepted! ({photos_taken}/{TARGET_PHOTOS})")
                    else:
                        print("  Rejected: Embedding failed — try again")

        elif key == ord('q') or key == ord('Q'):
            print("\n  Registration cancelled.")
            break

    cap.release()
    cv2.destroyAllWindows()

    if embeddings:
        save_multiple_embeddings(name, embeddings)
        print(f"\n  Registered '{name}' with {len(embeddings)} photos!")
        print(f"  Photos saved to: known_faces/{name}/")
    else:
        print("\n  No valid photos captured. Try again.")


# ─────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 50)
    print("  Smart Door — Visitor Registration")
    print("=" * 50)
    name = input("\n  Enter visitor name: ").strip()
    if name:
        register_from_webcam(name)
    else:
        print("  Name cannot be empty.")