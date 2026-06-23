from __future__ import annotations

from pathlib import Path
from typing import Callable, Optional

import cv2
import pandas as pd

from eye_tracker.vision.facemesh import FaceMeshEar
from eye_tracker.vision.blink import detect_blinks_from_ear


# ---------------------------------------------------------------------------
# Module-level worker — must be top-level for Windows multiprocessing spawn.
# ---------------------------------------------------------------------------

def _blink_chunk_worker(args: dict) -> list[dict]:
    """Process one contiguous video chunk and return per-frame EAR rows."""
    import cv2 as _cv2
    from eye_tracker.vision.facemesh import FaceMeshEar as _FaceMeshEar

    video_path = str(args["video_path"])
    start_frame = int(args["start_frame"])
    frame_ids_list: list = args["frame_ids"]
    timestamps_list: list = args["timestamps"]
    stride = int(args["stride"])

    cap = _cv2.VideoCapture(video_path)
    if start_frame > 0:
        cap.set(_cv2.CAP_PROP_POS_FRAMES, float(start_frame))
    fm = _FaceMeshEar()

    rows: list[dict] = []
    for local_i in range(len(frame_ids_list)):
        global_i = start_frame + local_i
        ret, frame = cap.read()
        row: dict = {
            "frame_id": frame_ids_list[local_i],
            "t_capture_s": timestamps_list[local_i],
            "ear": None,
            "ear_left": None,
            "ear_right": None,
            "face_ok": 0,
        }
        if ret and frame is not None and global_i % stride == 0:
            res = fm.compute_ear(frame)
            if res is not None:
                row["ear"] = res.ear
                row["ear_left"] = res.ear_left
                row["ear_right"] = res.ear_right
                row["face_ok"] = 1
        rows.append(row)

    cap.release()
    fm.close()
    return rows


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def extract_blinks(
    session_dir: str | Path,
    ear_threshold: float = 0.20,
    min_frames: int = 6,
    merge_gap_s: float = 0.05,
    min_duration_ms: float = 80.0,
    max_duration_ms: float = 800.0,
    save_ear: bool = False,
    stride: int = 1,
    n_workers: int = 1,
    log: Optional[Callable[[str], None]] = None,
) -> Path:
    """
    stride > 1  — skip FaceMesh on non-stride frames (EAR=None), then
                  forward-fill before blink detection so blink boundaries
                  remain correct within ±(stride-1) frames.
    n_workers > 1 — split video into N consecutive chunks processed by N
                  subprocesses in parallel (each with its own FaceMesh).
                  Requires that the worker function is importable (top-level).
    """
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
    frame_ids_all = df_frames["frame_id"].astype(int).tolist()

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    n_video_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    cap.release()

    n = min(len(t_list), n_video_frames if n_video_frames > 0 else len(t_list))
    _log(
        f"[Blinks] Processing frames={n} stride={stride} workers={n_workers} "
        f"(video={n_video_frames}, frames_csv={len(t_list)})"
    )

    # ------------------------------------------------------------------
    # Build per-frame EAR series
    # ------------------------------------------------------------------
    if n_workers > 1:
        ear_series, ear_l_series, ear_r_series, face_ok = _run_blinks_parallel(
            video_path=video_path,
            n=n,
            frame_ids_all=frame_ids_all,
            t_list=t_list,
            stride=stride,
            n_workers=n_workers,
            log=_log,
        )
    else:
        ear_series, ear_l_series, ear_r_series, face_ok = _run_blinks_sequential(
            video_path=video_path,
            n=n,
            frame_ids_all=frame_ids_all,
            t_list=t_list,
            stride=stride,
            log=_log,
        )

    t_used = t_list[:n]

    # Forward-fill sparse EAR values so blink detection sees a continuous
    # signal across stride-skipped frames.
    ear_filled: list[Optional[float]] = []
    last_known: Optional[float] = None
    for v in ear_series:
        if v is not None:
            last_known = v
        ear_filled.append(last_known)

    blinks = detect_blinks_from_ear(
        t=t_used,
        ear=ear_filled,
        ear_threshold=ear_threshold,
        min_frames=min_frames,
        merge_gap_s=merge_gap_s,
        min_duration_ms=min_duration_ms,
        max_duration_ms=max_duration_ms,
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

    _log(
        f"[Blinks] Wrote {out_events.name} | blinks={len(blinks)} | "
        f"face_ok={sum(face_ok)}/{n} | stride={stride} | workers={n_workers}"
    )
    return out_events


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _run_blinks_sequential(
    *, video_path, n, frame_ids_all, t_list, stride, log,
) -> tuple[list, list, list, list]:
    cap = cv2.VideoCapture(str(video_path))
    fm = FaceMeshEar()

    ear_series: list[Optional[float]] = []
    ear_l_series: list[Optional[float]] = []
    ear_r_series: list[Optional[float]] = []
    face_ok: list[int] = []

    for i in range(n):
        ret, frame = cap.read()
        if not ret or frame is None or i % stride != 0:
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
            log(f"[Blinks] {i+1}/{n} frames...")

    cap.release()
    fm.close()
    return ear_series, ear_l_series, ear_r_series, face_ok


def _run_blinks_parallel(
    *, video_path, n, frame_ids_all, t_list, stride, n_workers, log,
) -> tuple[list, list, list, list]:
    from concurrent.futures import ProcessPoolExecutor
    import math

    chunk_size = max(1, math.ceil(n / n_workers))
    worker_args = []
    for w in range(n_workers):
        start = w * chunk_size
        if start >= n:
            break
        end = min(start + chunk_size, n)
        worker_args.append({
            "video_path": str(video_path),
            "start_frame": start,
            "frame_ids": frame_ids_all[start:end],
            "timestamps": t_list[start:end],
            "stride": stride,
        })

    log(f"[Blinks] Launching {len(worker_args)} workers (chunk≈{chunk_size} frames each)...")

    try:
        with ProcessPoolExecutor(max_workers=len(worker_args)) as ex:
            chunk_results = list(ex.map(_blink_chunk_worker, worker_args))
    except Exception as exc:
        log(f"[Blinks] Parallel launch failed ({exc}), falling back to sequential per-chunk...")
        chunk_results = [_blink_chunk_worker(a) for a in worker_args]

    all_rows = [row for chunk in chunk_results for row in chunk]
    ear_series = [r["ear"] for r in all_rows]
    ear_l_series = [r["ear_left"] for r in all_rows]
    ear_r_series = [r["ear_right"] for r in all_rows]
    face_ok = [r["face_ok"] for r in all_rows]
    return ear_series, ear_l_series, ear_r_series, face_ok
