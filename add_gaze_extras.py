"""Add head_yaw_norm, head_pitch_norm, l2cs_gaze_yaw, l2cs_gaze_pitch to pupil.csv.

Runs MediaPipe + L2CS-Net on each video frame and patches the CSV in place.
Skips columns that already exist (safe to re-run).

Architecture: producer (video decode + MediaPipe, main thread) feeds face crops
into a bounded queue; consumer (GPU inference, daemon thread) drains it in batches.
Both threads overlap so GPU is never idle waiting for MediaPipe.

Usage:
    python add_gaze_extras.py <session_dir> [--weights models/L2CSNet_gaze360.pkl]
                                            [--device cuda] [--batch-size 256]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from queue import Queue
from threading import Thread

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent / "src"))

from eye_tracker.vision.eye_roi import FaceMeshEyeROI
from eye_tracker.vision.l2cs_predictor import L2CSPredictor

_BATCH_SIZE = 256
_QUEUE_MAXSIZE = 1024  # caps memory: ~1024 face crops in flight at once


def add_gaze_extras(
    session_dir: Path,
    weights_path: Path,
    device: str = "cpu",
    batch_size: int = _BATCH_SIZE,
) -> None:
    pupil_csv = session_dir / "pupil.csv"
    video_path = session_dir / "video.mp4"

    if not pupil_csv.exists():
        raise FileNotFoundError(pupil_csv)
    if not video_path.exists():
        raise FileNotFoundError(video_path)

    df = pd.read_csv(pupil_csv)
    n = len(df)

    need_head_pose = "head_yaw_norm" not in df.columns
    need_l2cs = "l2cs_gaze_yaw" not in df.columns

    if not need_head_pose and not need_l2cs:
        print("All columns already present — nothing to do.")
        return

    print(f"Session: {session_dir.name}  |  frames={n}")
    print(f"  head_yaw/pitch : {'ADD' if need_head_pose else 'skip (exists)'}")
    print(f"  l2cs_gaze_*    : {'ADD' if need_l2cs else 'skip (exists)'}")

    pred: L2CSPredictor | None = None
    if need_l2cs:
        print(f"  Loading L2CS-Net from {weights_path} (device={device}, batch={batch_size})...")
        pred = L2CSPredictor(str(weights_path), device=device)

    # Pre-allocated result arrays (index writes are GIL-safe)
    yaw_list: list = [None] * n if need_head_pose else None
    pitch_list: list = [None] * n if need_head_pose else None
    l2cs_yaw_list: list = [None] * n if need_l2cs else None
    l2cs_pitch_list: list = [None] * n if need_l2cs else None

    # ------------------------------------------------------------------ #
    # Consumer thread: drain queue → GPU batches                          #
    # ------------------------------------------------------------------ #
    q: Queue = Queue(maxsize=_QUEUE_MAXSIZE)

    def _consumer() -> None:
        buf_idx: list[int] = []
        buf_crops: list = []

        def _flush() -> None:
            if not buf_crops:
                return
            results = pred.predict_batch(buf_crops, batch_size=batch_size)
            for idx, res in zip(buf_idx, results):
                l2cs_yaw_list[idx] = res[0] if res else None
                l2cs_pitch_list[idx] = res[1] if res else None
            buf_idx.clear()
            buf_crops.clear()

        while True:
            item = q.get()
            if item is None:          # sentinel — producer finished
                _flush()
                break
            buf_idx.append(item[0])
            buf_crops.append(item[1])
            if len(buf_crops) >= batch_size:
                _flush()

    if need_l2cs:
        t = Thread(target=_consumer, daemon=True)
        t.start()

    # ------------------------------------------------------------------ #
    # Producer: video decode + MediaPipe (main thread)                    #
    # ------------------------------------------------------------------ #
    fm = FaceMeshEyeROI()
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open {video_path}")

    for i in range(n):
        ret, frame = cap.read()
        if not ret or frame is None:
            if need_l2cs:
                q.put((i, None))
            continue

        fm.extract_eyes(frame)

        if need_head_pose:
            hp = fm.get_head_pose_features()
            yaw_list[i] = hp["head_yaw_norm"] if hp else None
            pitch_list[i] = hp["head_pitch_norm"] if hp else None

        if need_l2cs:
            q.put((i, fm.get_face_crop(frame)))

        if (i + 1) % 2000 == 0:
            print(f"  {i+1}/{n} frames...")

    cap.release()
    fm.close()

    if need_l2cs:
        q.put(None)   # signal consumer to finish
        t.join()

    # ------------------------------------------------------------------ #
    # Write results                                                        #
    # ------------------------------------------------------------------ #
    if need_head_pose:
        df["head_yaw_norm"] = yaw_list
        df["head_pitch_norm"] = pitch_list
        n_ok = sum(1 for v in yaw_list if v is not None)
        print(f"  head_pose detected: {n_ok}/{n} ({100*n_ok/max(n,1):.1f}%)")

    if need_l2cs:
        df["l2cs_gaze_yaw"] = l2cs_yaw_list
        df["l2cs_gaze_pitch"] = l2cs_pitch_list
        n_ok = sum(1 for v in l2cs_yaw_list if v is not None)
        print(f"  l2cs detected    : {n_ok}/{n} ({100*n_ok/max(n,1):.1f}%)")

    df.to_csv(pupil_csv, index=False)
    print(f"Saved -> {pupil_csv}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("session_dir")
    parser.add_argument("--weights", default="models/L2CSNet_gaze360.pkl")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=_BATCH_SIZE)
    args = parser.parse_args()
    add_gaze_extras(
        Path(args.session_dir),
        Path(args.weights),
        device=args.device,
        batch_size=args.batch_size,
    )
