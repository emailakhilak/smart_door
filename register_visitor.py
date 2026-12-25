"""Register, list or delete known visitors."""
import argparse

import cv2

import config
from database.db_manager import delete_person, init_db, load_gallery, save_embeddings
from utils.face_recognition import FaceEngine

POSES = ["Look straight", "Turn slightly left", "Turn slightly right",
         "Tilt up a little", "Tilt down a little"]
MIN_PHOTOS = 10


def quality_problem(frame, face):
    x, y, w, h = (max(int(v), 0) for v in face[:4])
    gray = cv2.cvtColor(frame[y:y + h, x:x + w], cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, (150, 150))
    if cv2.Laplacian(gray, cv2.CV_64F).var() < 40:
        return "Too blurry, hold still"
    if gray.mean() < 40:
        return "Too dark"
    return None


def register(name, camera):
    engine = FaceEngine()
    cap = cv2.VideoCapture(camera)
    if not cap.isOpened():
        print("ERROR: cannot open the camera.")
        return
    embeddings, message = [], ""
    total = config.REGISTRATION_PHOTOS
    print(f"Registering {name}. Press ENTER (or SPACE) to capture, Q to stop.")
    while len(embeddings) < total:
        ok, frame = cap.read()
        if not ok:
            break
        found = engine.detect(frame)
        view = cv2.flip(frame, 1)  # mirror for display only
        pose = POSES[len(embeddings) * len(POSES) // total]
        cv2.putText(view, f"{len(embeddings)}/{total}  {pose}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(view, message, (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 165, 255), 2)
        cv2.imshow("Register visitor", view)
        key = cv2.waitKey(30) & 0xFF
        if key in (13, 32):
            if len(found) != 1:
                message = "Exactly one face must be visible"
            else:
                message = quality_problem(frame, found[0]) or ""
                if not message:
                    embeddings.append(engine.embed(frame, found[0]))
        elif key == ord("q"):
            break
    cap.release()
    cv2.destroyAllWindows()
    if len(embeddings) < MIN_PHOTOS:
        print(f"Only {len(embeddings)} photos; at least {MIN_PHOTOS} are needed. Nothing saved.")
        return
    save_embeddings(name, embeddings)
    print(f"Registered {name} with {len(embeddings)} samples. No photos were stored.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--delete", metavar="NAME")
    parser.add_argument("--camera", type=int, default=0)
    args = parser.parse_args()
    init_db()
    if args.list:
        for name, samples in load_gallery().items():
            print(f"{name}: {len(samples)} samples")
    elif args.delete:
        print("Deleted." if delete_person(args.delete) else "No such person.")
    else:
        name = input("Visitor name: ").strip()
        if not name:
            print("Name cannot be empty.")
        elif input("Has this person agreed to be registered? (y/n): ").lower() == "y":
            if name in load_gallery() and input("Already registered. Replace? (y/n): ").lower() != "y":
                return
            register(name, args.camera)


if __name__ == "__main__":
    main()
