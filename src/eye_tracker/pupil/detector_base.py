from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Optional, Protocol

import numpy as np

from eye_tracker.pupil.pupil_baseline import detect_pupil_center


DetectorName = Literal["baseline", "yolo"]


@dataclass(frozen=True)
class PupilDetection:
    cx: float
    cy: float
    conf: float
    method: str
    area_px: Optional[float] = None


class PupilDetector(Protocol):
    def detect(self, roi_bgr: np.ndarray) -> Optional[PupilDetection]:
        ...


class BaselinePupilDetector:
    def detect(self, roi_bgr: np.ndarray) -> Optional[PupilDetection]:
        res = detect_pupil_center(roi_bgr)
        if res is None:
            return None
        return PupilDetection(
            cx=float(res.cx),
            cy=float(res.cy),
            conf=float(res.conf),
            method=str(res.method),
            area_px=None,
        )


class YoloSegPupilDetector:
    def __init__(
        self,
        weights_path: str,
        train_imgsz: int = 640,
        conf: float = 0.25,
        iou: float = 0.5,
        device: str = "cpu",
        half: bool = False,
    ) -> None:
        from eye_tracker.pupil.detector_yolo import PupilDetectorYoloSeg

        self._detector = PupilDetectorYoloSeg(
            weights_path=weights_path,
            train_imgsz=train_imgsz,
            conf=conf,
            iou=iou,
            device=device,
            half=half,
        )

    def detect(self, roi_bgr: np.ndarray) -> Optional[PupilDetection]:
        res = self._detector.detect(roi_bgr)
        if res is None:
            return None
        return PupilDetection(
            cx=float(res.cx),
            cy=float(res.cy),
            conf=float(res.conf),
            method="yolo-seg",
            area_px=float(res.area),
        )


def create_pupil_detector(
    detector_name: DetectorName = "baseline",
    *,
    yolo_weights_path: Optional[str] = None,
    yolo_train_imgsz: int = 640,
    yolo_conf: float = 0.25,
    yolo_iou: float = 0.5,
    yolo_device: str = "cpu",
    yolo_half: bool = False,
) -> PupilDetector:
    if detector_name == "baseline":
        return BaselinePupilDetector()
    if detector_name == "yolo":
        if not yolo_weights_path:
            raise ValueError("YOLO detector requires yolo_weights_path.")
        return YoloSegPupilDetector(
            weights_path=yolo_weights_path,
            train_imgsz=yolo_train_imgsz,
            conf=yolo_conf,
            iou=yolo_iou,
            device=yolo_device,
            half=yolo_half,
        )
    raise ValueError(f"Unsupported detector_name={detector_name!r}")
