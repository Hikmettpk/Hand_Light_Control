import math
import os
import time

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# AI-generated: Standalone circle gesture controller (right-hand pinch zoom, left-hand rotate)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "assets", "hand_landmarker.task")
CIRCLE_DIR = os.path.dirname(os.path.abspath(__file__))
EARTH_IMAGE_PATH = os.path.join(CIRCLE_DIR, "earth.jpg")

# AI-generated: Because webcam frame is mirrored, handedness labels can feel swapped for users.
MIRROR_HANDEDNESS_LABELS = True


def _distance(a, b):
    return math.hypot(a.x - b.x, a.y - b.y)


def _normalize_angle(angle):
    while angle > math.pi:
        angle -= 2 * math.pi
    while angle < -math.pi:
        angle += 2 * math.pi
    return angle


def _lerp(current, target, alpha=0.2):
    return (1.0 - alpha) * current + alpha * target


def _alpha_blend_roi(base_roi, overlay_roi, mask):
    if base_roi.size == 0 or overlay_roi.size == 0:
        return base_roi
    out = base_roi.copy()
    out[mask] = overlay_roi[mask]
    return out


class HandTracker:
    def __init__(self, model_path: str):
        self.mp = mp

        base_options = python.BaseOptions(model_asset_path=model_path)
        options = vision.HandLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.VIDEO,
            num_hands=2,
            min_hand_detection_confidence=0.5,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self.landmarker = vision.HandLandmarker.create_from_options(options)

        self.hand_connections = [
            (0, 1), (1, 2), (2, 3), (3, 4),
            (0, 5), (5, 6), (6, 7), (7, 8),
            (0, 9), (9, 10), (10, 11), (11, 12),
            (0, 13), (13, 14), (14, 15), (15, 16),
            (0, 17), (17, 18), (18, 19), (19, 20),
        ]

    def detect(self, frame_bgr, timestamp_ms: int):
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=frame_rgb)
        return self.landmarker.detect_for_video(mp_image, timestamp_ms)

    def get_all_hands(self, result):
        hands = []
        if not result.hand_landmarks or not result.handedness:
            return hands

        for idx, handedness_list in enumerate(result.handedness):
            if not handedness_list:
                continue

            category = handedness_list[0]
            label = getattr(category, "category_name", "")
            score = getattr(category, "score", 0.0)
            landmarks = result.hand_landmarks[idx]
            hands.append({"label": label, "score": score, "landmarks": landmarks})

        return hands

    def draw_landmarks_on_frame(self, frame_bgr, landmarks, hand_label="HAND"):
        if landmarks is None:
            return frame_bgr

        h, w = frame_bgr.shape[:2]
        for start_idx, end_idx in self.hand_connections:
            x1 = int(landmarks[start_idx].x * w)
            y1 = int(landmarks[start_idx].y * h)
            x2 = int(landmarks[end_idx].x * w)
            y2 = int(landmarks[end_idx].y * h)
            cv2.line(frame_bgr, (x1, y1), (x2, y2), (0, 255, 0), 2)

        for lm in landmarks:
            x = int(lm.x * w)
            y = int(lm.y * h)
            cv2.circle(frame_bgr, (x, y), 4, (0, 200, 255), -1)

        wrist_x = int(landmarks[0].x * w)
        wrist_y = int(landmarks[0].y * h)
        cv2.putText(
            frame_bgr,
            hand_label,
            (wrist_x + 8, wrist_y - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2,
        )
        return frame_bgr

    def close(self):
        self.landmarker.close()


def pinch_value(landmarks):
    if landmarks is None or len(landmarks) < 21:
        return None
    palm_scale = _distance(landmarks[0], landmarks[5]) + 1e-6
    return _distance(landmarks[4], landmarks[8]) / palm_scale


def index_direction_angle(landmarks):
    if landmarks is None or len(landmarks) < 21:
        return None
    index_mcp = landmarks[5]
    index_tip = landmarks[8]
    return math.atan2(index_tip.y - index_mcp.y, index_tip.x - index_mcp.x)


def load_earth_texture(path):
    if not os.path.exists(path):
        return None
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    return img


def draw_circle_ui(frame, radius, angle, earth_texture=None):
    h, w = frame.shape[:2]
    center = (w // 2, h // 2)
    radius_i = max(10, int(radius))

    if earth_texture is not None:
        globe = earth_texture
        texture_h, texture_w = globe.shape[:2]
        shift_x = int((angle / (2.0 * math.pi)) * texture_w)
        shifted = np.roll(globe, shift_x, axis=1)
        sphere = cv2.resize(shifted, (radius_i * 2, radius_i * 2), interpolation=cv2.INTER_LINEAR)

        yy, xx = np.ogrid[: radius_i * 2, : radius_i * 2]
        cx = radius_i
        cy = radius_i
        norm_x = (xx - cx) / (radius_i + 1e-6)
        norm_y = (yy - cy) / (radius_i + 1e-6)
        dist_sq = norm_x * norm_x + norm_y * norm_y
        mask = dist_sq <= 1.0

        nz = np.sqrt(np.clip(1.0 - dist_sq, 0.0, 1.0))
        light = 0.45 + 0.55 * nz
        light = light[..., None]
        lit_sphere = np.clip(sphere.astype(np.float32) * light, 0.0, 255.0).astype(np.uint8)

        top = center[1] - radius_i
        left = center[0] - radius_i
        bottom = top + radius_i * 2
        right = left + radius_i * 2

        if top >= 0 and left >= 0 and bottom <= h and right <= w:
            roi = frame[top:bottom, left:right]
            frame[top:bottom, left:right] = _alpha_blend_roi(roi, lit_sphere, mask)
            cv2.circle(frame, center, radius_i, (200, 230, 255), 2)
        else:
            cv2.circle(frame, center, radius_i, (80, 210, 255), 3)
    else:
        cv2.circle(frame, center, radius_i, (80, 210, 255), 3)
        line_end = (
            int(center[0] + radius_i * math.cos(angle)),
            int(center[1] + radius_i * math.sin(angle)),
        )
        cv2.line(frame, center, line_end, (255, 255, 255), 3)

    cv2.circle(frame, center, 4, (255, 255, 255), -1)

    info_1 = "Right hand pinch (thumb-index): resize"
    info_2 = "Left hand index direction: rotate globe"
    info_3 = f"Radius: {radius_i} | Angle: {int(math.degrees(angle))} deg"
    info_4 = "Texture: circle/earth.jpg (optional)"

    cv2.putText(frame, info_1, (20, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (240, 240, 240), 2)
    cv2.putText(frame, info_2, (20, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (240, 240, 240), 2)
    cv2.putText(frame, info_3, (20, 92), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (240, 240, 240), 2)
    cv2.putText(frame, info_4, (20, 122), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (240, 240, 240), 2)

    return frame


def main():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

    tracker = HandTracker(MODEL_PATH)
    earth_texture = load_earth_texture(EARTH_IMAGE_PATH)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Webcam could not be opened.")

    min_radius = 40.0
    max_radius = 260.0

    target_radius = 120.0
    current_radius = 120.0

    target_angle = 0.0
    current_angle = 0.0

    prev_right_pinch = None
    prev_left_angle = None

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]
        frame_max_radius = min(max_radius, min(h, w) * 0.42)
        timestamp_ms = int(time.time() * 1000)
        result = tracker.detect(frame, timestamp_ms)

        hands = tracker.get_all_hands(result)

        right_landmarks = None
        left_landmarks = None

        for hand in hands:
            label = hand["label"].lower()
            if MIRROR_HANDEDNESS_LABELS:
                if label == "right":
                    left_landmarks = hand["landmarks"]
                elif label == "left":
                    right_landmarks = hand["landmarks"]
            else:
                if label == "right":
                    right_landmarks = hand["landmarks"]
                elif label == "left":
                    left_landmarks = hand["landmarks"]

        # Right hand: pinch delta -> radius delta
        right_pinch = pinch_value(right_landmarks)
        if right_pinch is not None:
            if prev_right_pinch is not None:
                pinch_delta = right_pinch - prev_right_pinch
                target_radius += pinch_delta * 450.0
            prev_right_pinch = right_pinch
        else:
            prev_right_pinch = None

        target_radius = max(min_radius, min(frame_max_radius, target_radius))

        # Left hand: index direction -> angle
        left_angle = index_direction_angle(left_landmarks)
        if left_angle is not None:
            if prev_left_angle is not None:
                delta = _normalize_angle(left_angle - prev_left_angle)
                if abs(delta) > 0.01:
                    target_angle += delta * 2.2
            prev_left_angle = left_angle
        else:
            prev_left_angle = None

        current_radius = _lerp(current_radius, target_radius, alpha=0.24)
        current_angle = _lerp(current_angle, target_angle, alpha=0.35)

        if left_landmarks is not None:
            frame = tracker.draw_landmarks_on_frame(frame, left_landmarks, "LEFT")
        if right_landmarks is not None:
            frame = tracker.draw_landmarks_on_frame(frame, right_landmarks, "RIGHT")

        frame = draw_circle_ui(
            frame,
            radius=current_radius,
            angle=current_angle,
            earth_texture=earth_texture,
        )

        cv2.imshow("Circle Gesture Control", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == 27 or key == ord("q"):
            break

    cap.release()
    tracker.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
