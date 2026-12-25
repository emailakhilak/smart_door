"""Smart Door Assistant. Press Q in the video window to quit."""
import argparse
import time
from concurrent.futures import ThreadPoolExecutor

import cv2

from database.db_manager import init_db, load_gallery
import config
from utils.action_recognition import STANDING, ActionRecognizer, PoseDetector
from utils.announcer import Announcer
from utils.face_recognition import CONFIRMED, POSSIBLE, FaceEngine, FaceTracker, match
from utils.object_detection import ObjectDetector, near
from utils.visitor_history import record_and_describe_visit
from utils.voice_output import Speaker

COLOURS = {CONFIRMED: (0, 255, 0), POSSIBLE: (0, 165, 255)}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default="0", help="camera number or video file")
    parser.add_argument("--no-voice", action="store_true")
    parser.add_argument("--no-window", action="store_true")
    return parser.parse_args()


def run():
    args = parse_args()
    init_db()
    gallery = load_gallery()
    if not gallery:
        print("No one is registered yet. Everyone will be 'unknown'.")
        print("Register people with: python register_visitor.py")

    print("Loading models...")
    faces, tracker = FaceEngine(), FaceTracker()
    poses, actions = PoseDetector(), ActionRecognizer()
    objects = ObjectDetector()
    announcer = Announcer(history=record_and_describe_visit)

    is_camera = args.source.isdigit()
    cap = cv2.VideoCapture(int(args.source) if is_camera else args.source)
    if not cap.isOpened():
        print("ERROR: cannot open the camera or video.")
        return
    fps = cap.get(cv2.CAP_PROP_FPS) or 30

    speaker = Speaker(enabled=not args.no_voice)
    speaker.say("Smart door assistant is now active.")
    worker = ThreadPoolExecutor(max_workers=1)  # object detection is the slow part
    job, job_box, last_scan, last_seen, frame_number = None, None, -1e9, -1e9, 0

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame_number += 1
            now = time.monotonic() if is_camera else frame_number / fps

            found = faces.detect(frame)
            observations = [(f[:4].tolist(), match(faces.embed(frame, f), gallery)) for f in found]
            identities = tracker.update(now, observations)

            person = poses.detect(frame)
            action = STANDING
            if person:
                action = actions.update(now, person[1], person[0], frame.shape[1])
            elif now - last_seen > 1.0:
                actions.reset()
            present = bool(person or found)
            if present:
                last_seen = now

            if job and job.done():
                nearby = [n for n, box in job.result() if job_box and near(box, job_box)]
                announcer.add_object_scan(nearby)
                job = None
            if person and job is None and now - last_scan >= config.OBJECT_INTERVAL:
                job_box, last_scan = person[0], now
                job = worker.submit(objects.detect, frame.copy())
                if not is_camera:
                    job.result()  # video files run faster or slower than real time

            message = announcer.update(now, present, identities, action)
            if message:
                speaker.say(message)

            if not args.no_window:
                draw(frame, found, observations, action if person else "")
                cv2.imshow("Smart Door Assistant", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    except KeyboardInterrupt:
        pass
    finally:
        speaker.say("Smart door assistant shutting down.")
        speaker.close()
        worker.shutdown()
        cap.release()
        if not args.no_window:
            cv2.destroyAllWindows()


def draw(frame, found, observations, action):
    for face, (_, identity) in zip(found, observations):
        x, y, w, h = (int(v) for v in face[:4])
        colour = COLOURS.get(identity.status, (0, 0, 255))
        cv2.rectangle(frame, (x, y), (x + w, y + h), colour, 2)
        cv2.putText(frame, f"{identity.name or 'unknown'} {identity.score:.2f}",
                    (x, max(y - 8, 15)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, colour, 2)
    if action:
        cv2.putText(frame, f"Action: {action}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 100, 255), 2)


if __name__ == "__main__":
    run()
