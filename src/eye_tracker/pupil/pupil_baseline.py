from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np


@dataclass(frozen=True)
class PupilResult:
    cx: float            # center x in ROI pixels
    cy: float            # center y in ROI pixels
    conf: float          # 0..1
    method: str          # for debugging


def _circularity(cnt: np.ndarray) -> float:
    area = cv2.contourArea(cnt)
    per = cv2.arcLength(cnt, True)
    if per <= 1e-6:
        return 0.0
    return float(4.0 * np.pi * area / (per * per))


def _remove_glints(gray: np.ndarray) -> np.ndarray:
    """Inpaint corneal glints using contour size to distinguish them from sclera.

    A glint is a *small* bright spot (< 1.5 % of ROI area).
    The sclera is a *large* bright region and must not be touched.
    Threshold 200 handles mp4v-compressed frames where raw 255 glints
    end up at 200-220 after codec round-trip.
    """
    roi_area = float(gray.shape[0] * gray.shape[1])
    max_glint_area = max(8.0, 0.015 * roi_area)  # glint < 1.5 % of ROI

    bright = (gray >= 200).astype(np.uint8) * 255
    cnts, _ = cv2.findContours(bright, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    glint_mask = np.zeros(gray.shape, dtype=np.uint8)
    found = False
    for cnt in cnts:
        area = cv2.contourArea(cnt)
        if 4.0 <= area <= max_glint_area:
            cv2.drawContours(glint_mask, [cnt], -1, 255, -1)
            found = True

    if not found:
        return gray

    glint_mask = cv2.dilate(glint_mask, np.ones((5, 5), np.uint8))
    return cv2.inpaint(gray, glint_mask, inpaintRadius=5, flags=cv2.INPAINT_TELEA)


def find_glint_center(roi_bgr: np.ndarray) -> Optional[Tuple[float, float]]:
    """Return (cx, cy) in ROI pixels of the largest corneal glint, or None.

    Uses the same bright-spot criterion as _remove_glints: pixels ≥200,
    area between 4 and 1.5% of ROI area.  Returns the centroid of the
    largest qualifying contour so the caller gets a single stable position.
    """
    if roi_bgr.size == 0:
        return None
    gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
    roi_area = float(gray.shape[0] * gray.shape[1])
    max_glint_area = max(8.0, 0.015 * roi_area)

    bright = (gray >= 200).astype(np.uint8) * 255
    cnts, _ = cv2.findContours(bright, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    best_cx, best_cy, best_area = None, None, 0.0
    for cnt in cnts:
        area = cv2.contourArea(cnt)
        if 4.0 <= area <= max_glint_area and area > best_area:
            M = cv2.moments(cnt)
            if M["m00"] > 0:
                best_cx = float(M["m10"] / M["m00"])
                best_cy = float(M["m01"] / M["m00"])
                best_area = area

    if best_cx is None:
        return None
    return (best_cx, best_cy)


def detect_pupil_center(roi_bgr: np.ndarray) -> Optional[PupilResult]:
    """
    Baseline pupil detector:
    - assumes pupil is a relatively dark blob inside eye ROI
    - returns center + confidence
    """
    if roi_bgr.size == 0:
        return None

    gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
    gray = _remove_glints(gray)
    gray = cv2.GaussianBlur(gray, (7, 7), 0)

    # Robust threshold: use percentile to adapt to lighting
    # Lower values = darker
    thr = np.percentile(gray, 25)
    _, bw = cv2.threshold(gray, thr, 255, cv2.THRESH_BINARY_INV)

    # Remove small noise
    bw = cv2.morphologyEx(bw, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8), iterations=1)

    cnts, _ = cv2.findContours(bw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None

    h, w = gray.shape[:2]
    roi_area = float(h * w)

    best = None
    best_score = -1.0

    for c in cnts:
        area = cv2.contourArea(c)
        if area < 0.002 * roi_area:
            continue
        if area > 0.5 * roi_area:
            continue

        circ = _circularity(c)
        if circ < 0.15:
            continue

        M = cv2.moments(c)
        if M["m00"] <= 1e-6:
            continue
        cx = float(M["m10"] / M["m00"])
        cy = float(M["m01"] / M["m00"])

        # prefer blobs near ROI center (pupil tends to be central in eye crop)
        dx = (cx - w / 2) / (w / 2)
        dy = (cy - h / 2) / (h / 2)
        center_penalty = dx * dx + dy * dy

        area_norm = area / roi_area
        score = (circ * 0.6) + (min(area_norm / 0.05, 1.0) * 0.4) - 0.35 * center_penalty

        if score > best_score:
            best_score = score
            best = (cx, cy, circ, area_norm)

    if best is None:
        return None

    cx, cy, circ, area_norm = best
    # confidence: combine circularity + area sanity (clipped)
    conf = 0.5 * min(max(circ, 0.0), 1.0) + 0.5 * min(area_norm / 0.05, 1.0)
    conf = float(min(max(conf, 0.0), 1.0))
    return PupilResult(cx=cx, cy=cy, conf=conf, method="threshold+contour")