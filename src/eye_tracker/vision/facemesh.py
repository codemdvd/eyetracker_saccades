from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np
import mediapipe as mp


# MediaPipe FaceMesh landmark indices commonly used for EAR
LEFT_EYE = (33, 160, 158, 133, 153, 144)
RIGHT_EYE = (362, 385, 387, 263, 373, 380)


@dataclass(frozen=True)
class EarResult:
    ear: float
    ear_left: float
    ear_right: float


def _ear_from_points(p1, p2, p3, p4, p5, p6) -> float:
    # EAR = (||p2-p6|| + ||p3-p5||) / (2*||p1-p4||)
    a = np.linalg.norm(p2 - p6)
    b = np.linalg.norm(p3 - p5)
    c = np.linalg.norm(p1 - p4)
    if c <= 1e-6:
        return float("nan")
    return float((a + b) / (2.0 * c))


class FaceMeshEar:
    """
    Wrapper around MediaPipe FaceMesh to compute EAR per frame.
    """

    def __init__(self) -> None:
        self._mp_face_mesh = mp.solutions.face_mesh
        self._fm = self._mp_face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )

    def close(self) -> None:
        self._fm.close()

    def compute_ear(self, bgr_frame: np.ndarray) -> Optional[EarResult]:
        """
        Returns EAR averaged across both eyes (and also left/right),
        or None if no face landmarks were detected.
        """
        h, w = bgr_frame.shape[:2]
        rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        res = self._fm.process(rgb)

        if not res.multi_face_landmarks:
            return None

        lm = res.multi_face_landmarks[0].landmark

        def to_xy(idx: int) -> np.ndarray:
            return np.array([lm[idx].x * w, lm[idx].y * h], dtype=np.float32)

        # left eye points: p1..p6
        l = [to_xy(i) for i in LEFT_EYE]
        r = [to_xy(i) for i in RIGHT_EYE]

        ear_l = _ear_from_points(l[0], l[1], l[2], l[3], l[4], l[5])
        ear_r = _ear_from_points(r[0], r[1], r[2], r[3], r[4], r[5])

        # If one side is NaN, fallback to the other
        vals = [v for v in [ear_l, ear_r] if np.isfinite(v)]
        if not vals:
            return None

        ear = float(np.mean(vals))
        return EarResult(ear=ear, ear_left=float(ear_l), ear_right=float(ear_r))