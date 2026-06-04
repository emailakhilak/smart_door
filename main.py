import cv2
from database.db_manager import init_db
from utils.face_recognition import identify_face
from utils.object_detection import detect_objects
from utils.action_recognition import detect_action
from utils.voice_output import speak
from utils.visitor_history import record_and_describe_visit

# Run detection every 15 frames
DETECTION_EVERY_N_FRAMES = 15

# Action must appear 5 times in a row to confirm
ACTION_CONFIRM_COUNT = 5

session_recorded = {}

def clean_name(name):
    """Remove 'Possible match: ' prefix from name."""
    return name.replace("Possible match: ", "").strip()

def build_announcement(name, confidence, objects, action, history_msg):
    """Build a clean natural voice announcement."""
    person = clean_name(name)

    # Who is at the door
    if confidence >= 88:
        who = f"{person} is at the door."
    elif confidence >= 72:
        who = f"Possible match, {person}, is at the door."
    else:
        who = "An unknown visitor is at the door."

    # What they are carrying
    carrying = ""
    if objects:
        if len(objects) == 1:
            carrying = f"They are carrying a {objects[0]}."
        else:
            items = ", a ".join(objects[:-1]) + f" and a {objects[-1]}"
            carrying = f"They are carrying a {items}."

    # What they are doing
    if action == "walking away":
        doing = "The visitor appears to be leaving."
    elif action == "waving":
        doing = "They are waving."
    elif action == "knocking or pressing doorbell":
        doing = "They appear to be knocking or pressing the doorbell."
    elif action == "talking on phone":
        doing = "They appear to be talking on the phone."
    elif action == "holding something":
        doing = "They appear to be holding something."
    elif action == "walking":
        doing = "They appear to be walking."
    elif action == "moving":
        doing = "They are moving."
    else:
        doing = "They are standing and waiting."

    full = f"{who} {carrying} {doing} {history_msg}".strip()
    return " ".join(full.split())

def run():
    global session_recorded
    init_db()

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("ERROR: Cannot open webcam!")
        return

    print("Smart Door Assistant is running. Press Q to quit.")
    speak("Smart door assistant is now active.")

    last_label   = None
    last_objects = []
    last_action  = None

    action_buffer = []
    frame_count   = 0

    name       = "Unknown"
    confidence = 0
    objects    = []
    action     = "standing and waiting"

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_count += 1

        if frame_count % DETECTION_EVERY_N_FRAMES == 0:

            # Run all detections
            name, confidence = identify_face(frame)
            objects          = detect_objects(frame)
            action           = detect_action(frame)

            # Clean label
            if confidence >= 72:
                label = clean_name(name)
            else:
                label = "Unknown_Visitor"

            # Action confirmation buffer
            action_buffer.append(action)
            if len(action_buffer) > ACTION_CONFIRM_COUNT:
                action_buffer.pop(0)

            confirmed_action = max(
                set(action_buffer), key=action_buffer.count
            ) if action_buffer else "standing and waiting"

            # What changed
            visitor_changed = label != last_label

            action_changed = (
                confirmed_action != last_action and
                action_buffer.count(confirmed_action) >= ACTION_CONFIRM_COUNT
            )

            objects_changed = set(objects) != set(last_objects)

            should_announce = visitor_changed or action_changed or objects_changed

            if should_announce and confidence > 30:
                history_msg = ""
                if label != "Unknown_Visitor" and label not in session_recorded:
                    history_msg = record_and_describe_visit(label)
                    session_recorded[label] = True

                # Always speak whether known or unknown visitor
                announcement = build_announcement(
                    name, confidence,
                    objects,
                    confirmed_action,
                    history_msg
                )
                speak(announcement)
                print(f"[ANNOUNCING] {announcement}")

                last_label   = label
                last_action  = confirmed_action
                last_objects = objects.copy()

        # Display on screen
        color = (0, 255, 0)   if confidence >= 88 else \
                (0, 165, 255) if confidence >= 72 else \
                (0, 0, 255)

        cv2.putText(frame,
                    f"Visitor: {clean_name(name)} ({confidence}%)",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, color, 2)

        if objects:
            cv2.putText(frame,
                        f"Objects: {', '.join(objects)}",
                        (10, 60), cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, (255, 255, 0), 2)

        cv2.putText(frame,
                    f"Action: {action}",
                    (10, 90), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (255, 100, 255), 2)

        cv2.imshow("Smart Door Assistant", frame)

        if cv2.waitKey(1) == ord('q'):
            speak("Smart door assistant shutting down.")
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    run()