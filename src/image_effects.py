import cv2
import numpy as np


def create_left_side_light_mask(width, height):
    x = np.linspace(1.0, 0.0, width, dtype=np.float32)
    mask = np.tile(x, (height, 1))
    mask = np.power(mask, 1.8)
    return np.dstack([mask, mask, mask])


def create_right_side_light_mask(width, height):
    x = np.linspace(0.0, 1.0, width, dtype=np.float32)
    mask = np.tile(x, (height, 1))
    mask = np.power(mask, 1.8)
    return np.dstack([mask, mask, mask])


def apply_dual_light_effect(image_bgr, left_intensity: float, right_intensity: float):
    """
    Sol ve sağ taraftan ayrı ışık bindirir.
    """
    h, w = image_bgr.shape[:2]
    base = image_bgr.astype(np.float32) / 255.0

    left_mask = create_left_side_light_mask(w, h)
    right_mask = create_right_side_light_mask(w, h)

    left_glow = np.ones_like(base, dtype=np.float32) * (0.75 * left_intensity)
    right_glow = np.ones_like(base, dtype=np.float32) * (0.75 * right_intensity)

    lit = base + left_glow * left_mask + right_glow * right_mask
    lit = np.clip(lit, 0.0, 1.0)

    return (lit * 255).astype(np.uint8)


def draw_info_panel(frame, left_open, left_intensity, right_open, right_intensity):
    text1 = f"Left hand fingers: {left_open}  ->  Left light: {int(left_intensity * 100)}%"
    text2 = f"Right hand fingers: {right_open} -> Right light: {int(right_intensity * 100)}%"

    cv2.putText(frame, text1, (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2)
    cv2.putText(frame, text2, (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2)
    return frame


def combine_side_by_side(left_img, right_img):
    left_h, left_w = left_img.shape[:2]
    right_h, right_w = right_img.shape[:2]

    target_h = max(left_h, right_h)

    left_scale = target_h / left_h
    right_scale = target_h / right_h

    new_left_w = int(left_w * left_scale)
    new_right_w = int(right_w * right_scale)

    left_resized = cv2.resize(left_img, (new_left_w, target_h))
    right_resized = cv2.resize(right_img, (new_right_w, target_h))

    return np.hstack([left_resized, right_resized])