import os
import time
import cv2

from hand_tracker import HandTracker
from gesture_logic import count_open_fingers, finger_count_to_intensity, IntensitySmoother
from image_effects import apply_dual_light_effect, draw_info_panel, combine_side_by_side


BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "assets", "hand_landmarker.task")
IMAGE_PATH = os.path.join(BASE_DIR, "assets", "image.jpeg")


def main():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

    if not os.path.exists(IMAGE_PATH):
        raise FileNotFoundError(f"Image not found: {IMAGE_PATH}")

    tracker = HandTracker(MODEL_PATH)

    left_smoother = IntensitySmoother(alpha=0.18)
    right_smoother = IntensitySmoother(alpha=0.18)

    image = cv2.imread(IMAGE_PATH)
    if image is None:
        raise RuntimeError("Could not load image.jpeg")

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Webcam could not be opened.")

    target_width = 700
    aspect = image.shape[0] / image.shape[1]
    target_height = int(target_width * aspect)
    image = cv2.resize(image, (target_width, target_height))

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        frame = cv2.flip(frame, 1)

        timestamp_ms = int(time.time() * 1000)
        result = tracker.detect(frame, timestamp_ms)

        hands = tracker.get_all_hands(result)

        left_open_count = 0
        right_open_count = 0

        left_landmarks = None
        right_landmarks = None

        for hand in hands:
            label = hand["label"].lower()
            landmarks = hand["landmarks"]

            open_count = count_open_fingers(landmarks)

            if label == "left":
                left_open_count = open_count
                left_landmarks = landmarks
            elif label == "right":
                right_open_count = open_count
                right_landmarks = landmarks

        left_target_intensity = finger_count_to_intensity(left_open_count)
        right_target_intensity = finger_count_to_intensity(right_open_count)

        left_intensity = left_smoother.update(left_target_intensity)
        right_intensity = right_smoother.update(right_target_intensity)

        # Sol panel: efektli resim
        image_panel = apply_dual_light_effect(
            image,
            left_intensity=left_intensity,
            right_intensity=right_intensity
        )
        image_panel = draw_info_panel(
            image_panel,
            left_open=left_open_count,
            left_intensity=left_intensity,
            right_open=right_open_count,
            right_intensity=right_intensity
        )

        # Sağ panel: webcam
        webcam_panel = frame.copy()

        if left_landmarks is not None:
            webcam_panel = tracker.draw_landmarks_on_frame(webcam_panel, left_landmarks, "LEFT")

        if right_landmarks is not None:
            webcam_panel = tracker.draw_landmarks_on_frame(webcam_panel, right_landmarks, "RIGHT")

        webcam_panel = draw_info_panel(
            webcam_panel,
            left_open=left_open_count,
            left_intensity=left_intensity,
            right_open=right_open_count,
            right_intensity=right_intensity
        )

        webcam_panel = cv2.resize(
            webcam_panel,
            (700, int(webcam_panel.shape[0] * 700 / webcam_panel.shape[1]))
        )

        combined = combine_side_by_side(image_panel, webcam_panel)

        cv2.imshow("Hand Light Control", combined)

        key = cv2.waitKey(1) & 0xFF
        if key == 27 or key == ord("q"):
            break

    cap.release()
    tracker.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()