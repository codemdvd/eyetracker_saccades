from __future__ import annotations

from pathlib import Path
from typing import Callable, Optional

import cv2
import pandas as pd

from eye_tracker.vision.facemesh import FaceMeshEar
from eye_tracker.vision.blink import detect_blinks_from_ear


def extract_blinks(
    session_dir: str | Path,
    ear_threshold: float = 0.20,
    min_frames: int = 6,
    merge_gap_s: float = 0.05,
    save_ear: bool = False,
    log: Optional[Callable[[str], None]] = None,
) -> Path:
    session_dir = Path(session_dir)
    video_path = session_dir / "video.mp4"
    frames_csv = session_dir / "frames.csv"

    if not video_path.exists():
        raise FileNotFoundError(f"Missing {video_path}")
    if not frames_csv.exists():
        raise FileNotFoundError(f"Missing {frames_csv}")

    def _log(s: str) -> None:
        if log:
            log(s)

    df_frames = pd.read_csv(frames_csv)
    t_list = df_frames["t_capture_s"].astype(float).tolist()

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    n_video_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    n = min(len(t_list), n_video_frames if n_video_frames > 0 else len(t_list))

    fm = FaceMeshEar()

    ear_series: list[Optional[float]] = []
    ear_l_series: list[Optional[float]] = []
    ear_r_series: list[Optional[float]] = []
    face_ok: list[int] = []

    _log(f"[Blinks] Processing frames={n} (video={n_video_frames}, frames_csv={len(t_list)})")

    for i in range(n):
        ret, frame = cap.read()
        if not ret or frame is None:
            ear_series.append(None)
            ear_l_series.append(None)
            ear_r_series.append(None)
            face_ok.append(0)
            continue

        res = fm.compute_ear(frame)
        if res is None:
            ear_series.append(None)
            ear_l_series.append(None)
            ear_r_series.append(None)
            face_ok.append(0)
        else:
            ear_series.append(res.ear)
            ear_l_series.append(res.ear_left)
            ear_r_series.append(res.ear_right)
            face_ok.append(1)

        if (i + 1) % 300 == 0:
            _log(f"[Blinks] {i+1}/{n} frames...")

    cap.release()
    fm.close()

    t_used = t_list[:n]
    blinks = detect_blinks_from_ear(
        t=t_used,
        ear=ear_series,
        ear_threshold=ear_threshold,
        min_frames=min_frames,
        merge_gap_s=merge_gap_s,
    )

    out_events = session_dir / "events_blinks.csv"
    pd.DataFrame(
        [
            {"type": "blink", "t_start_s": b.t_start, "t_end_s": b.t_end, "duration_ms": b.duration_ms}
            for b in blinks
        ]
    ).to_csv(out_events, index=False)

    if save_ear:
        out_ear = session_dir / "ear_timeseries.csv"
        pd.DataFrame(
            {
                "frame_id": df_frames["frame_id"].iloc[:n].astype(int).tolist(),
                "t_capture_s": t_used,
                "ear": ear_series,
                "ear_left": ear_l_series,
                "ear_right": ear_r_series,
                "face_ok": face_ok,
            }
        ).to_csv(out_ear, index=False)
        _log(f"[Blinks] Wrote {out_ear.name}")

    _log(f"[Blinks] Wrote {out_events.name} | blinks={len(blinks)} | face_ok={sum(face_ok)}/{n}")
    return out_events