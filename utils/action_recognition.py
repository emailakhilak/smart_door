"""Rule-based action recognition on body keypoints from YOLO pose."""
from collections import Counter, deque

import numpy as np

import config

# COCO keypoint numbers
L_EAR, R_EAR, L_SHOULDER, R_SHOULDER, L_ELBOW, R_ELBOW, L_WRIST, R_WRIST = 3, 4, 5, 6, 7, 8, 9, 10
ARMS = ((L_EAR, L_SHOULDER, L_ELBOW, L_WRIST), (R_EAR, R_SHOULDER, R_ELBOW, R_WRIST))

STANDING = "standing"
WAVING = "waving"
PHONE = "talking on phone"
HAND_RAISED = "raising a hand"
APPROACHING = "approaching"
LEAVING = "leaving"
WALKING = "walking past"


def _direction_changes(values, minimum_swing):
    """Count left-right reversals that are larger than minimum_swing."""
    changes, direction, extreme = 0, 0, values[0]
    for value in values[1:]:
        if direction >= 0 and value < extreme - minimum_swing:
            changes += direction == 1
            direction, extreme = -1, value
        elif direction <= 0 and value > extreme + minimum_swing:
            changes += direction == -1
            direction, extreme = 1, value
        elif (direction == 1 and value > extreme) or (direction == -1 and value < extreme):
            extreme = value
    return changes


class ActionRecognizer:
    """Judges movement over real seconds, so it works at any frame rate."""

    def __init__(self, seconds=2.5, min_point_confidence=0.5):
        self.seconds, self.min_conf = seconds, min_point_confidence
        self.history = deque()
        self.recent = deque()

    def reset(self):
        self.history.clear()
        self.recent.clear()

    def update(self, now, keypoints, box, frame_width):
        """keypoints: (17, 3) x, y, confidence. box: x1, y1, x2, y2."""
        self.history.append((now, np.asarray(keypoints, dtype=float), box))
        while now - self.history[0][0] > self.seconds:
            self.history.popleft()
        self.recent.append((now, self._classify(frame_width)))
        while now - self.recent[0][0] > 1.0:
            self.recent.popleft()
        return Counter(action for _, action in self.recent).most_common(1)[0][0]

    def _classify(self, frame_width):
        if len(self.history) < 4 or self.history[-1][0] - self.history[0][0] < 0.8:
            return STANDING
        for arm in ARMS:
            gesture = self._arm_gesture(*arm)
            if gesture:
                return gesture
        return self._body_movement(frame_width)

    def _arm_gesture(self, ear, shoulder, elbow, wrist):
        samples, at_ear, raised, above, xs = 0, 0, 0, 0, []
        for _, points, _ in self.history:
            visible = points[:, 2] >= self.min_conf
            if not (visible[L_SHOULDER] and visible[R_SHOULDER]):
                continue
            samples += 1
            if not visible[wrist]:
                continue
            width = max(np.linalg.norm(points[L_SHOULDER, :2] - points[R_SHOULDER, :2]), 1.0)
            hand = points[wrist, :2]
            if hand[1] < points[shoulder, 1]:
                above += 1
                xs.append((hand[0] - points[shoulder, 0]) / width)
            if visible[ear] and np.linalg.norm(hand - points[ear, :2]) < 0.55 * width:
                at_ear += 1
                continue
            forearm_up = visible[elbow] and hand[1] < points[elbow, 1]
            if forearm_up and hand[1] < points[shoulder, 1] + 0.6 * width:
                raised += 1
        if samples < 4:
            return None
        if len(xs) >= 4 and above / samples > 0.5 and _direction_changes(xs, 0.2) >= 2:
            return WAVING
        if at_ear / samples > 0.6:
            return PHONE
        if raised / samples > 0.6:
            return HAND_RAISED
        return None

    def _body_movement(self, frame_width):
        third = max(len(self.history) // 3, 1)
        boxes = np.array([h[2] for h in self.history], dtype=float)
        start, end = np.median(boxes[:third], axis=0), np.median(boxes[-third:], axis=0)
        growth = (end[2] - end[0]) / max(start[2] - start[0], 1.0)
        if abs((end[0] + end[2]) - (start[0] + start[2])) / 2 > 0.25 * frame_width:
            return WALKING
        if growth > 1.2:
            return APPROACHING
        if growth < 0.8:
            return LEAVING
        return STANDING


class PoseDetector:
    """Returns the closest (largest) person's box and keypoints."""

    def __init__(self):
        from ultralytics import YOLO
        if not config.POSE_MODEL.exists():
            raise FileNotFoundError(f"{config.POSE_MODEL.name} is missing. Run: python download_models.py")
        self.model = YOLO(str(config.POSE_MODEL))

    def detect(self, frame):
        result = self.model(frame, conf=0.5, verbose=False)[0]
        if result.keypoints is None or len(result.boxes) == 0:
            return None
        boxes = result.boxes.xyxy.cpu().numpy()
        largest = int(np.argmax((boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])))
        return boxes[largest].tolist(), result.keypoints.data[largest].cpu().numpy()
