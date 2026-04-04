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
    area: float      # mask area in pixels


class PupilDetectorYoloSeg:
    """
    YOLOv8-seg pupil detector on eye ROI.

    Expected model:
      - segmentation model trained to output one class: 'pupil'
      - inference on small ROI images (e.g., 200x120..320x320)
    """

    def __init__(
        self,
        weights_path: str,
        imgsz: int = 256,
        conf: float = 0.25,
        iou: float = 0.5,
        device: str = "0",   # GPU 0
        half: bool = True,
    ) -> None:
        self.model = YOLO(weights_path)
        self.imgsz = imgsz
        self.conf = conf
        self.iou = iou
        self.device = device
        self.half = half

    @staticmethod
    def _mask_to_center(mask: np.ndarray) -> Optional[Tuple[float, float, float]]:
        """
        mask: HxW uint8 (0/1) or 0..255
        Returns (cx, cy, area) in ROI pixel coords.
        """
        if mask.dtype != np.uint8:
            mask = mask.astype(np.uint8)
        if mask.max() > 1:
            mask = (mask > 0).astype(np.uint8)

        area = float(mask.sum())
        if area < 10:  # too small -> unreliable
            return None

        ys, xs = np.nonzero(mask)
        cx = float(xs.mean())
        cy = float(ys.mean())
        return cx, cy, area

    def detect(self, roi_bgr: np.ndarray) -> Optional[YoloPupilOut]:
        if roi_bgr is None or roi_bgr.size == 0:
            return None

        # YOLO expects RGB (it can handle BGR too, but keep consistent)
        roi_rgb = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2RGB)

        results = self.model.predict(
            roi_rgb,
            imgsz=self.imgsz,
            conf=self.conf,
            iou=self.iou,
            device=self.device,
            half=self.half,
            verbose=False,
        )

        if not results or results[0] is None:
            return None

        r = results[0]

        # Need masks for seg
        if r.masks is None or r.boxes is None or len(r.boxes) == 0:
            return None

        # Choose best detection by confidence
        confs = r.boxes.conf.detach().cpu().numpy()
        best_i = int(np.argmax(confs))
        best_conf = float(confs[best_i])

        # masks.data: [N, H, W] float tensor (0/1)
        masks = r.masks.data.detach().cpu().numpy()
        best_mask = masks[best_i]  # HxW, float

        center = self._mask_to_center(best_mask)
        if center is None:
            return None
        cx, cy, area = center

        return YoloPupilOut(cx=cx, cy=cy, conf=best_conf, area=area)