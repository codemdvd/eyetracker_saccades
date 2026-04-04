from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np
import mediapipe as mp


# Landmarks for rough eye boxes (corners + eyelids area)
# Left eye around: 33..133; Right eye around: 362..263
LEFT_EYE_BOX = [33, 133, 159, 145, 160, 144, 158, 153]
RIGHT_EYE_BOX = [362, 263, 386, 374, 385, 380, 387, 373]


@dataclass(frozen=True)
class EyeROI:
    eye: str              # "left" or "right"
    x0: int
    y0: int
    x1: int
    y1: int
    roi_bgr: np.ndarray   # cropped image


class FaceMeshEyeROI:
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

    def _bbox_from_landmarks(
        self,
        lm,
        indices: list[int],
        w: int,
        h: int,
        margin: float,
    ) -> Tuple[int, int, int, int]:
        pts = np.array([[lm[i].x * w, lm[i].y * h] for i in indices], dtype=np.float32)
        x_min, y_min = pts.min(axis=0)
        x_max, y_max = pts.max(axis=0)

        bw = x_max - x_min
        bh = y_max - y_min

        x0 = int(max(0, x_min - margin * bw))
        y0 = int(max(0, y_min - margin * bh))
        x1 = int(min(w - 1, x_max + margin * bw))
        y1 = int(min(h - 1, y_max + margin * bh))
        if x1 <= x0 or y1 <= y0:
            return 0, 0, 0, 0
        return x0, y0, x1, y1

    def extract_eyes(self, bgr_frame: np.ndarray, margin: float = 0.35) -> Tuple[Optional[EyeROI], Optional[EyeROI]]:
        h, w = bgr_frame.shape[:2]
        rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        res = self._fm.process(rgb)

        if not res.multi_face_landmarks:
            return None, None

        lm = res.multi_face_landmarks[0].landmark

        lx0, ly0, lx1, ly1 = self._bbox_from_landmarks(lm, LEFT_EYE_BOX, w, h, margin)
        rx0, ry0, rx1, ry1 = self._bbox_from_landmarks(lm, RIGHT_EYE_BOX, w, h, margin)

        left = None
        right = None

        if lx1 > lx0 and ly1 > ly0:
            left = EyeROI("left", lx0, ly0, lx1, ly1, bgr_frame[ly0:ly1, lx0:lx1].copy())
        if rx1 > rx0 and ry1 > ry0:
            right = EyeROI("right", rx0, ry0, rx1, ry1, bgr_frame[ry0:ry1, rx0:rx1].copy())

        return left, right