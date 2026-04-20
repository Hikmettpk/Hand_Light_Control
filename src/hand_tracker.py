import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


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

        # Manuel hand connections
        self.HAND_CONNECTIONS = [
            (0, 1), (1, 2), (2, 3), (3, 4),          # thumb
            (0, 5), (5, 6), (6, 7), (7, 8),          # index
            (0, 9), (9, 10), (10, 11), (11, 12),     # middle
            (0, 13), (13, 14), (14, 15), (15, 16),   # ring
            (0, 17), (17, 18), (18, 19), (19, 20)    # pinky
        ]

    def detect(self, frame_bgr, timestamp_ms: int):
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = self.mp.Image(
            image_format=self.mp.ImageFormat.SRGB,
            data=frame_rgb
        )
        result = self.landmarker.detect_for_video(mp_image, timestamp_ms)
        return result

    def get_all_hands(self, result):
        """
        Dönen format:
        [
          {
            "label": "Left" / "Right",
            "score": 0.98,
            "landmarks": [...]
          },
          ...
        ]
        """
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

            hands.append({
                "label": label,
                "score": score,
                "landmarks": landmarks
            })

        return hands

    def draw_landmarks_on_frame(self, frame_bgr, landmarks, hand_label="HAND"):
        if landmarks is None:
            return frame_bgr

        h, w = frame_bgr.shape[:2]

        for connection in self.HAND_CONNECTIONS:
            start_idx, end_idx = connection
            x1 = int(landmarks[start_idx].x * w)
            y1 = int(landmarks[start_idx].y * h)
            x2 = int(landmarks[end_idx].x * w)
            y2 = int(landmarks[end_idx].y * h)

            cv2.line(frame_bgr, (x1, y1), (x2, y2), (0, 255, 0), 2)

        for lm in landmarks:
            x = int(lm.x * w)
            y = int(lm.y * h)
            cv2.circle(frame_bgr, (x, y), 5, (0, 200, 255), -1)
            cv2.circle(frame_bgr, (x, y), 7, (0, 0, 0), 1)

        wrist_x = int(landmarks[0].x * w)
        wrist_y = int(landmarks[0].y * h)
        cv2.putText(
            frame_bgr,
            hand_label,
            (wrist_x + 10, wrist_y - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

        return frame_bgr

    def close(self):
        self.landmarker.close()