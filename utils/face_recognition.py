"""Face detection (YuNet), alignment and recognition (SFace).

Registration, live recognition and evaluation all use this one class,
so faces are always prepared the same way.
"""
from collections import Counter, deque
from dataclasses import dataclass

import cv2
import numpy as np

import config

UNKNOWN, POSSIBLE, CONFIRMED = "unknown", "possible", "confirmed"


@dataclass
class Identity:
    status: str
    name: str = ""
    score: float = 0.0   # similarity, not a probability


def normalise_lighting(image):
    """Brighten and even out dark images. Well-lit images are left unchanged."""
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    light, a, b = cv2.split(lab)
    if light.mean() >= 90:
        return image
    light = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(light)
    return cv2.cvtColor(cv2.merge((light, a, b)), cv2.COLOR_LAB2BGR)


def match(embedding, gallery):
    """Compare one embedding against every registered person."""
    probe = embedding / (np.linalg.norm(embedding) or 1.0)
    scores = []
    for name, samples in gallery.items():
        norms = np.linalg.norm(samples, axis=1, keepdims=True)
        similarity = (samples / np.where(norms == 0, 1, norms)) @ probe
        scores.append((float(np.sort(similarity)[-config.TOP_K:].mean()), name))
    if not scores:
        return Identity(UNKNOWN)
    scores.sort(reverse=True)
    best, name = scores[0]
    runner_up = scores[1][0] if len(scores) > 1 else -1.0
    if best < config.POSSIBLE_THRESHOLD:
        return Identity(UNKNOWN, score=best)
    clear = best - runner_up >= config.CONFIRM_MARGIN
    status = CONFIRMED if best >= config.CONFIRMED_THRESHOLD and clear else POSSIBLE
    return Identity(status, name, best)


class FaceEngine:
    def __init__(self):
        for path in (config.FACE_DETECTOR, config.FACE_RECOGNIZER):
            if not path.exists():
                raise FileNotFoundError(f"{path.name} is missing. Run: python download_models.py")
        self.detector = cv2.FaceDetectorYN.create(
            str(config.FACE_DETECTOR), "", (320, 320), config.FACE_DETECT_SCORE)
        self.recognizer = cv2.FaceRecognizerSF.create(str(config.FACE_RECOGNIZER), "")

    def detect(self, frame):
        """Return face rows: x, y, w, h, five landmarks, score."""
        height, width = frame.shape[:2]
        self.detector.setInputSize((width, height))
        _, faces = self.detector.detect(frame)
        if faces is None:
            return []
        return [f for f in faces if min(f[2], f[3]) >= config.MIN_FACE_SIZE]

    def embed(self, frame, face):
        aligned = self.recognizer.alignCrop(frame, face)  # straightens tilted heads
        return self.recognizer.feature(normalise_lighting(aligned)).flatten().copy()


def _overlap(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[0] + a[2], b[0] + b[2]), min(a[1] + a[3], b[1] + b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0


class FaceTracker:
    """Follows each face over time, so one bad frame cannot change the answer."""

    def __init__(self, window=10, min_votes=3, forget_after=2.0):
        self.window, self.min_votes, self.forget_after = window, min_votes, forget_after
        self.tracks = []

    def update(self, now, observations):
        """observations: list of (box, Identity). Returns settled identities."""
        self.tracks = [t for t in self.tracks if now - t["seen"] <= self.forget_after]
        free = list(self.tracks)
        current = []
        for box, identity in observations:
            track = max(free, key=lambda t: _overlap(t["box"], box), default=None)
            if track is None or _overlap(track["box"], box) < 0.2:
                track = {"votes": deque(maxlen=self.window)}
                self.tracks.append(track)
            else:
                free.remove(track)
            track.update(box=box, seen=now)
            track["votes"].append(identity)
            current.append(track)
        settled = (self._settle(t["votes"]) for t in current)
        return [s for s in settled if s is not None]

    def _settle(self, votes):
        if len(votes) < self.min_votes:
            return None
        names = Counter(v.name for v in votes if v.status != UNKNOWN)
        if names:
            name, count = names.most_common(1)[0]
            if count >= max(self.min_votes, len(votes) * 0.4):
                matching = [v for v in votes if v.name == name]
                sure = sum(v.status == CONFIRMED for v in matching)
                status = CONFIRMED if sure >= self.min_votes else POSSIBLE
                return Identity(status, name, max(v.score for v in matching))
        return Identity(UNKNOWN)
