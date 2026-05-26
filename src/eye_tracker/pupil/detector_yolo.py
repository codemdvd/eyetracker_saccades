from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np
from ultralytics import YOLO


@dataclass(frozen=True)
class YoloPupilOut:
    cx: float        # center x in ROI pixels
    cy: float        # center y in ROI pixels
    conf: float      # 0..1
    area: float      # mask area in ROI pixels^2


class PupilDetectorYoloSeg:
    """
    YOLOv8-seg pupil detector on eye ROI.

    Expected model:
      - segmentation model trained to detect one class: 'pupil'
      - trained on images resized to train_imgsz x train_imgsz (default 640, Roboflow default)
    """

    def __init__(
        self,
        weights_path: str,
        train_imgsz: int = 640,  # size Roboflow used during training
        conf: float = 0.25,
        iou: float = 0.5,
        device: str = "cpu",
        half: bool = False,
    ) -> None:
        self.model = YOLO(weights_path)
        self.train_imgsz = train_imgsz
        self.conf = conf
        self.iou = iou
        self.device = device
        self.half = half

    def detect(self, roi_bgr: np.ndarray) -> Optional[YoloPupilOut]:
        if roi_bgr is None or roi_bgr.size == 0:
            return None

        orig_h, orig_w = roi_bgr.shape[:2]

        # Resize to train_imgsz x train_imgsz — matches how Roboflow prepared training images.
        # Using INTER_CUBIC for upsampling tiny ROI crops.
        roi_resized = cv2.resize(
            roi_bgr, (self.train_imgsz, self.train_imgsz), interpolation=cv2.INTER_CUBIC
        )
        roi_rgb = cv2.cvtColor(roi_resized, cv2.COLOR_BGR2RGB)

        results = self.model.predict(
            roi_rgb,
            imgsz=self.train_imgsz,
            conf=self.conf,
            iou=self.iou,
            device=self.device,
            half=self.half,
            verbose=False,
        )

        if not results or results[0] is None:
            return None

        r = results[0]

        if r.masks is None or r.boxes is None or len(r.boxes) == 0:
            return None

        # Best detection by confidence
        confs = r.boxes.conf.detach().cpu().numpy()
        best_i = int(np.argmax(confs))
        best_conf = float(confs[best_i])

        # r.masks.xy: polygon points in the resized input image space (train_imgsz x train_imgsz).
        # Map back to original ROI pixel coords.
        pts = r.masks.xy[best_i]  # shape [M, 2], in train_imgsz space
        if len(pts) < 3:
            return None

        cx_scaled = float(pts[:, 0].mean())
        cy_scaled = float(pts[:, 1].mean())
        cx = cx_scaled / self.train_imgsz * orig_w
        cy = cy_scaled / self.train_imgsz * orig_h

        # Approximate mask area in original ROI pixels
        scale = (orig_w * orig_h) / (self.train_imgsz ** 2)
        area_scaled = float(cv2.contourArea(pts.astype(np.float32)))
        area = area_scaled * scale

        return YoloPupilOut(cx=cx, cy=cy, conf=best_conf, area=area)
