import cv2
import numpy as np
from collections import deque

frame_history    = deque(maxlen=20)
position_history = deque(maxlen=30)
motion_history   = deque(maxlen=10)

def detect_action(frame):
    global frame_history, position_history, motion_history

    try:
        h, w = frame.shape[:2]

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (21, 21), 0)
        frame_history.append(gray)

        if len(frame_history) < 5:
            return "standing and waiting"

        # Compare with 5 frames ago for stable motion
        diff = cv2.absdiff(frame_history[-1], frame_history[-5])
        _, motion_mask = cv2.threshold(diff, 20, 255, cv2.THRESH_BINARY)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        motion_mask = cv2.dilate(motion_mask, kernel, iterations=2)

        contours, _ = cv2.findContours(
            motion_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        if not contours:
            motion_history.append(0)
            position_history.clear()
            return "standing and waiting"

        total_motion = sum(cv2.contourArea(c) for c in contours)
        motion_history.append(total_motion)

        # Ignore tiny background noise
        if total_motion < 800:
            return "standing and waiting"

        # ── ZONES recalibrated for face+shoulders+half body ──
        # Since camera sees half body:
        # Top 40%    = head and arms when raised (waving/knocking/phone)
        # 40% - 70%  = torso and arms at rest
        # 70% - 100% = lower body
        top_zone    = h * 0.40
        middle_zone = h * 0.70

        top_motion    = 0
        middle_motion = 0
        bottom_motion = 0
        left_motion   = 0
        right_motion  = 0

        # Track largest contour separately
        largest_contour = max(contours, key=cv2.contourArea)
        lx, ly, lw, lh  = cv2.boundingRect(largest_contour)
        largest_area     = cv2.contourArea(largest_contour)
        largest_center_y = ly + lh // 2
        largest_center_x = lx + lw // 2

        for c in contours:
            area = cv2.contourArea(c)
            if area < 150:
                continue
            x, y, cw, ch = cv2.boundingRect(c)
            cy = y + ch // 2
            cx = x + cw // 2

            if cy < top_zone:
                top_motion += area
                if cx < w * 0.5:
                    left_motion += area
                else:
                    right_motion += area
            elif cy < middle_zone:
                middle_motion += area
            else:
                bottom_motion += area

            position_history.append(cx)

        # ── WALKING ──
        # Person's body moves horizontally across frame
        # Need sustained horizontal movement over many frames
        if len(position_history) >= 20:
            recent = list(position_history)[-20:]
            spread = max(recent) - min(recent)
            avg_motion = np.mean(list(motion_history)) if motion_history else 0
            if spread > w * 0.35 and avg_motion > 2000:
                position_history.clear()
                return "walking"

        # ── WAVING ──
        # Large motion in TOP zone (arms raised above shoulders)
        # Waving: broad arm movement, high in frame
        if top_motion > 4000:
            return "waving"

        # ── KNOCKING ──
        # Medium motion in TOP zone (arm raised but not as high as waving)
        # More concentrated, rhythmic
        if 1500 < top_motion <= 4000:
            # Check rhythmic pattern
            if len(motion_history) >= 5:
                recent_motion = list(motion_history)[-5:]
                motion_std = np.std(recent_motion)
                if motion_std > 500:  # rhythmic = varied motion levels
                    return "knocking or pressing doorbell"
            return "knocking or pressing doorbell"

        # ── TALKING ON PHONE ──
        # Small motion on ONE side near top zone
        # Hand held steady at ear level
        if 500 < top_motion <= 1500:
            one_side = (
                left_motion  > right_motion * 3 or
                right_motion > left_motion  * 3
            )
            if one_side:
                return "talking on phone"

        # ── HOLDING SOMETHING ──
        # Motion concentrated in middle zone
        # Arms extended holding an object at waist/chest level
        if middle_motion > 3000 and top_motion < 800:
            return "holding something"

        # ── WALKING AWAY ──
        # Large motion in bottom zone
        if bottom_motion > 3000 and total_motion > 4000:
            return "walking away"

        # ── DEFAULT ──
        return "standing and waiting"

    except Exception as e:
        print(f"Action detection error: {e}")
        return "standing and waiting"