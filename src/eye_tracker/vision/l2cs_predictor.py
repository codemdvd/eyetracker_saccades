from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple

import numpy as np


_FACE_OUTER_LM = [10, 152, 234, 454, 67, 297, 109, 338]  # forehead, chin, cheeks


class L2CSPredictor:
    """Thin wrapper around L2CS-Net for per-frame gaze estimation.

    Loads a pretrained ResNet50 L2CS-Net checkpoint and predicts
    gaze yaw/pitch from a face crop (BGR or RGB, any size).
    """

    def __init__(self, weights_path: str | Path, device: str = "cpu") -> None:
        import torch
        import torch.nn as nn
        from l2cs import getArch
        from l2cs.utils import transformations

        self._device = torch.device(device)
        self._transforms = transformations

        model = getArch("ResNet50", 90)
        state = torch.load(str(weights_path), map_location=self._device)
        model.load_state_dict(state)
        model.to(self._device)
        model.eval()
        self._model = model

        self._softmax = nn.Softmax(dim=1)
        self._idx_tensor = torch.FloatTensor(list(range(90))).to(self._device)

    def predict(self, face_bgr: np.ndarray) -> Optional[Tuple[float, float]]:
        """Return (gaze_yaw_rad, gaze_pitch_rad) or None on failure."""
        result = self.predict_batch([face_bgr])
        return result[0]

    def predict_batch(
        self, faces_bgr: list, batch_size: int = 64
    ) -> list:
        """Process a list of face crops in GPU batches.

        Returns a list of the same length: each element is
        (gaze_yaw_rad, gaze_pitch_rad) or None for failed/missing crops.
        """
        import cv2, torch

        n = len(faces_bgr)
        results: list = [None] * n

        valid_idx: list[int] = []
        valid_tensors: list = []
        for i, face in enumerate(faces_bgr):
            if face is None or face.size == 0:
                continue
            try:
                sq = cv2.resize(face, (448, 448))
                rgb = cv2.cvtColor(sq, cv2.COLOR_BGR2RGB)
                valid_idx.append(i)
                valid_tensors.append(self._transforms(rgb))
            except Exception:
                pass

        if not valid_tensors:
            return results

        for start in range(0, len(valid_tensors), batch_size):
            chunk_t = valid_tensors[start : start + batch_size]
            chunk_idx = valid_idx[start : start + batch_size]
            batch = torch.stack(chunk_t).to(self._device)
            with torch.no_grad():
                gaze_pitch_t, gaze_yaw_t = self._model(batch)
            pitch_p = self._softmax(gaze_pitch_t)
            yaw_p = self._softmax(gaze_yaw_t)
            pitch_deg = (torch.sum(pitch_p * self._idx_tensor, dim=1) * 4 - 180).cpu().numpy()
            yaw_deg = (torch.sum(yaw_p * self._idx_tensor, dim=1) * 4 - 180).cpu().numpy()
            for j, orig_i in enumerate(chunk_idx):
                results[orig_i] = (
                    float(yaw_deg[j] * np.pi / 180.0),
                    float(pitch_deg[j] * np.pi / 180.0),
                )

        return results
