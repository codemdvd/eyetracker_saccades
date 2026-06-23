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
LEFT_EYE_CORNERS = [33, 133]
RIGHT_EYE_CORNERS = [362, 263]
LEFT_EYE_UPPER = [159, 160, 158]
LEFT_EYE_LOWER = [145, 144, 153]
RIGHT_EYE_UPPER = [386, 385, 387]
RIGHT_EYE_LOWER = [374, 380, 373]
LEFT_IRIS = [468, 469, 470, 471, 472]
RIGHT_IRIS = [473, 474, 475, 476, 477]


@dataclass(frozen=True)
class EyeROI:
    eye: str              # "left" or "right"
    x0: int
    y0: int
    x1: int
    y1: int
    roi_bgr: np.ndarray   # cropped image
    corner_min_x_norm: Optional[float] = None
    corner_min_y_norm: Optional[float] = None
    corner_max_x_norm: Optional[float] = None
    corner_max_y_norm: Optional[float] = None
    iris_center_x_norm: Optional[float] = None
    iris_center_y_norm: Optional[float] = None
    iris_rel_x: Optional[float] = None
    iris_rel_y: Optional[float] = None
    eye_width_norm: Optional[float] = None
    eye_height_norm: Optional[float] = None
    eye_open_ratio: Optional[float] = None
    eye_angle_rad: Optional[float] = None


# Landmark indices for head pose estimation
_NOSE_TIP_IDX  = 4
_CHIN_IDX      = 152
_R_EYE_INNER   = 133   # right eye, inner corner (near nose)
_L_EYE_INNER   = 362   # left eye,  inner corner (near nose)

# Outer face landmarks for face bounding box
_FACE_OUTER_LM = [10, 152, 234, 454, 67, 297, 109, 338]


class FaceMeshEyeROI:
    def __init__(self) -> None:
        self._mp_face_mesh = mp.solutions.face_mesh
        self._fm = self._mp_face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.2,
            min_tracking_confidence=0.3,
        )
        self._last_lm = None
        self._last_wh: Tuple[int, int] = (0, 0)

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

    def _to_xy(self, lm, idx: int, w: int, h: int) -> np.ndarray:
        return np.array([lm[idx].x * w, lm[idx].y * h], dtype=np.float32)

    def _build_eye_roi(
        self,
        *,
        eye: str,
        lm,
        bbox_indices: list[int],
        corner_indices: list[int],
        upper_indices: list[int],
        lower_indices: list[int],
        iris_indices: list[int],
        bgr_frame: np.ndarray,
        frame_w: int,
        frame_h: int,
        margin: float,
    ) -> Optional[EyeROI]:
        x0, y0, x1, y1 = self._bbox_from_landmarks(lm, bbox_indices, frame_w, frame_h, margin)
        if x1 <= x0 or y1 <= y0:
            return None

        corners = np.array([self._to_xy(lm, idx, frame_w, frame_h) for idx in corner_indices], dtype=np.float32)
        sort_order = np.argsort(corners[:, 0])
        corners = corners[sort_order]
        corner_min = corners[0]
        corner_max = corners[-1]

        upper_mid = np.mean(
            np.array([self._to_xy(lm, idx, frame_w, frame_h) for idx in upper_indices], dtype=np.float32),
            axis=0,
        )
        lower_mid = np.mean(
            np.array([self._to_xy(lm, idx, frame_w, frame_h) for idx in lower_indices], dtype=np.float32),
            axis=0,
        )
        iris_center = np.mean(
            np.array([self._to_xy(lm, idx, frame_w, frame_h) for idx in iris_indices], dtype=np.float32),
            axis=0,
        )

        eye_vec = corner_max - corner_min
        eye_width_px = float(np.linalg.norm(eye_vec))
        eye_height_px = float(np.linalg.norm(lower_mid - upper_mid))
        if eye_width_px > 1e-6:
            axis_h = eye_vec / eye_width_px
            axis_v = np.array([-axis_h[1], axis_h[0]], dtype=np.float32)
            iris_rel_x = float(np.dot(iris_center - corner_min, axis_h) / eye_width_px)
            iris_rel_y = float(np.dot(iris_center - (0.5 * (upper_mid + lower_mid)), axis_v) / max(eye_height_px, 1e-6))
            eye_angle_rad = float(np.arctan2(axis_h[1], axis_h[0]))
        else:
            iris_rel_x = None
            iris_rel_y = None
            eye_angle_rad = None

        return EyeROI(
            eye=eye,
            x0=x0,
            y0=y0,
            x1=x1,
            y1=y1,
            roi_bgr=bgr_frame[y0:y1, x0:x1].copy(),
            corner_min_x_norm=float(corner_min[0] / frame_w),
            corner_min_y_norm=float(corner_min[1] / frame_h),
            corner_max_x_norm=float(corner_max[0] / frame_w),
            corner_max_y_norm=float(corner_max[1] / frame_h),
            iris_center_x_norm=float(iris_center[0] / frame_w),
            iris_center_y_norm=float(iris_center[1] / frame_h),
            iris_rel_x=iris_rel_x,
            iris_rel_y=iris_rel_y,
            eye_width_norm=float(eye_width_px / frame_w),
            eye_height_norm=float(eye_height_px / frame_h),
            eye_open_ratio=float(eye_height_px / eye_width_px) if eye_width_px > 1e-6 else None,
            eye_angle_rad=eye_angle_rad,
        )

    def get_face_crop(self, bgr_frame: np.ndarray, margin: float = 0.15) -> Optional[np.ndarray]:
        """Return a face crop (BGR) using stored landmarks, or None if no face."""
        lm = self._last_lm
        if lm is None:
            return None
        w, h = self._last_wh
        if w <= 0 or h <= 0:
            return None
        pts = np.array([[lm[i].x * w, lm[i].y * h] for i in _FACE_OUTER_LM], dtype=np.float32)
        x_min, y_min = pts.min(axis=0)
        x_max, y_max = pts.max(axis=0)
        bw, bh = x_max - x_min, y_max - y_min
        x0 = int(max(0, x_min - margin * bw))
        y0 = int(max(0, y_min - margin * bh))
        x1 = int(min(w - 1, x_max + margin * bw))
        y1 = int(min(h - 1, y_max + margin * bh))
        if x1 <= x0 or y1 <= y0:
            return None
        return bgr_frame[y0:y1, x0:x1].copy()

    def get_head_pose_features(self) -> Optional[dict]:
        """Approximate head yaw and pitch from nose tip vs inner eye corners.

        Must be called immediately after extract_eyes().  Returns None if no
        face was detected in the last frame.

        head_yaw_norm  > 0 → head rotated right (nose drifted right of nasion)
        head_pitch_norm > 0 → head pitched down  (nose drifted below eye level)
        Both are normalised by the inter-inner-canthus distance so they are
        scale-invariant with respect to face size / camera distance.
        """
        lm = self._last_lm
        if lm is None:
            return None
        w, h = self._last_wh
        if w <= 0 or h <= 0:
            return None

        nose   = self._to_xy(lm, _NOSE_TIP_IDX, w, h)
        r_inner = self._to_xy(lm, _R_EYE_INNER, w, h)
        l_inner = self._to_xy(lm, _L_EYE_INNER, w, h)

        nasion = 0.5 * (r_inner + l_inner)
        canthus_dist = float(np.linalg.norm(l_inner - r_inner))
        if canthus_dist < 1e-6:
            return None

        delta = nose - nasion
        return {
            "head_yaw_norm":   float(delta[0] / canthus_dist),
            "head_pitch_norm": float(delta[1] / canthus_dist),
        }

    def extract_eyes(self, bgr_frame: np.ndarray, margin: float = 0.35) -> Tuple[Optional[EyeROI], Optional[EyeROI]]:
        h, w = bgr_frame.shape[:2]
        rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        res = self._fm.process(rgb)

        if not res.multi_face_landmarks:
            self._last_lm = None
            return None, None

        lm = res.multi_face_landmarks[0].landmark
        self._last_lm = lm
        self._last_wh = (w, h)

        left = self._build_eye_roi(
            eye="left",
            lm=lm,
            bbox_indices=LEFT_EYE_BOX,
            corner_indices=LEFT_EYE_CORNERS,
            upper_indices=LEFT_EYE_UPPER,
            lower_indices=LEFT_EYE_LOWER,
            iris_indices=LEFT_IRIS,
            bgr_frame=bgr_frame,
            frame_w=w,
            frame_h=h,
            margin=margin,
        )
        right = self._build_eye_roi(
            eye="right",
            lm=lm,
            bbox_indices=RIGHT_EYE_BOX,
            corner_indices=RIGHT_EYE_CORNERS,
            upper_indices=RIGHT_EYE_UPPER,
            lower_indices=RIGHT_EYE_LOWER,
            iris_indices=RIGHT_IRIS,
            bgr_frame=bgr_frame,
            frame_w=w,
            frame_h=h,
            margin=margin,
        )

        return left, right
