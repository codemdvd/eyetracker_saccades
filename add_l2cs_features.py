"""Add l2cs_gaze_yaw / l2cs_gaze_pitch columns to an existing pupil.csv.

Usage:
    python add_l2cs_features.py <session_dir> [--weights models/L2CSNet_gaze360.pkl]

Re-runs L2CS-Net inference on each video frame using MediaPipe face detection
(already used during extraction) and appends two new columns to pupil.csv.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent / "src"))

from eye_tracker.vision.eye_roi import FaceMeshEyeROI
from eye_tracker.vision.l2cs_predictor import L2CSPredictor


def add_l2cs_features(session_dir: Path, weights_path: Path) -> None:
    pupil_csv = session_dir / "pupil.csv"
    video_path = session_dir / "video.mp4"

    if not pupil_csv.exists():
        raise FileNotFoundError(pupil_csv)
    if not video_path.exists():
        raise FileNotFoundError(video_path)

    df = pd.read_csv(pupil_csv)
    n = len(df)

    print(f"Loading L2CS-Net from {weights_path}...")
    pred = L2CSPredictor(str(weights_path))
    fm = FaceMeshEyeROI()

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open {video_path}")

    yaw_list: list[float | None] = []
    pitch_list: list[float | None] = []

    for i in range(n):
        ret, frame = cap.read()
        if not ret or frame is None:
            yaw_list.append(None)
            pitch_list.append(None)
            continue

        fm.extract_eyes(frame)
        face_crop = fm.get_face_crop(frame)
        result = pred.predict(face_crop) if face_crop is not None else None
        if result is not None:
            yaw_list.append(result[0])
            pitch_list.append(result[1])
        else:
            yaw_list.append(None)
            pitch_list.append(None)

        if (i + 1) % 500 == 0:
            n_ok = sum(1 for v in yaw_list if v is not None)
            print(f"  {i+1}/{n} frames | l2cs ok={n_ok}")

    cap.release()
    fm.close()

    df["l2cs_gaze_yaw"] = yaw_list
    df["l2cs_gaze_pitch"] = pitch_list
    df.to_csv(pupil_csv, index=False)

    n_ok = sum(1 for v in yaw_list if v is not None)
    print(f"Done. l2cs detected in {n_ok}/{n} frames ({100*n_ok/max(n,1):.1f}%)")
    print(f"Saved to: {pupil_csv}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("session_dir")
    parser.add_argument("--weights", default="models/L2CSNet_gaze360.pkl")
    args = parser.parse_args()
    add_l2cs_features(Path(args.session_dir), Path(args.weights))
