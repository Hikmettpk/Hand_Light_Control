import math


def _distance(a, b):
    return math.hypot(a.x - b.x, a.y - b.y)


def count_open_fingers(landmarks):
    """
    Basit heuristik:
    - İşaret, orta, yüzük, serçe için:
      tip.y < pip.y ise parmak açık kabul edilir.
    - Başparmak için:
      tip ile işaret MCP arasındaki uzaklık belirli eşikten büyükse açık kabul edilir.
    """
    if landmarks is None or len(landmarks) < 21:
        return 0

    open_count = 0

    # Index, middle, ring, pinky
    finger_tips = [8, 12, 16, 20]
    finger_pips = [6, 10, 14, 18]

    for tip, pip in zip(finger_tips, finger_pips):
        if landmarks[tip].y < landmarks[pip].y:
            open_count += 1

    # Thumb (kabaca)
    thumb_tip = landmarks[4]
    index_mcp = landmarks[5]
    thumb_ip = landmarks[3]
    wrist = landmarks[0]

    palm_scale = _distance(wrist, index_mcp) + 1e-6
    thumb_extension = _distance(thumb_tip, index_mcp) / palm_scale
    thumb_bent = _distance(thumb_tip, thumb_ip) / palm_scale

    if thumb_extension > 0.55 and thumb_bent > 0.18:
        open_count += 1

    return open_count


def finger_count_to_intensity(open_count: int) -> float:
    """
    Mapping:
    0-1 -> 0.0
    2-3 -> 0.5
    4-5 -> 1.0
    """
    if open_count <= 1:
        return 0.0
    elif open_count <= 3:
        return 0.5
    else:
        return 1.0


class IntensitySmoother:
    def __init__(self, alpha=0.2):
        self.alpha = alpha
        self.value = 0.0

    def update(self, target: float) -> float:
        self.value = (1 - self.alpha) * self.value + self.alpha * target
        return self.value