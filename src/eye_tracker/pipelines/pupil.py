from __future__ import annotations

from pathlib import Path
from typing import Callable, Optional, Literal

import cv2
import pandas as pd

from eye_tracker.vision.eye_roi import FaceMeshEyeROI
from eye_tracker.pupil.pupil_baseline import detect_pupil_center


EyeMode = Literal["fixed", "best"]


def extract_pupil(
    session_dir: str | Path,
    min_conf: float = 0.25,
    eye_mode: EyeMode = "fixed",
    pick_window_frames: int = 60,  # ~0.5s at 120fps
    log: Optional[Callable[[str], None]] = None,
) -> Path:
    session_dir = Path(session_dir)
    video_path = session_dir / "video.mp4"
    frames_path = session_dir / "frames.csv"

    if not video_path.exists():
        raise FileNotFoundError(video_path)
    if not frames_path.exists():
        raise FileNotFoundError(frames_path)

    def _log(s: str) -> None:
        if log:
            log(s)

    df_frames = pd.read_csv(frames_path)
    t = df_frames["t_capture_s"].astype(float).tolist()
    frame_ids = df_frames["frame_id"].astype(int).tolist()

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open {video_path}")

    n_video = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    n = min(len(t), n_video if n_video > 0 else len(t))

    fm = FaceMeshEyeROI()

    w_frame = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 1)
    h_frame = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 1)

    _log(f"[Pupil] Processing frames={n} (video={n_video}, frames_csv={len(t)}) | eye_mode={eye_mode}")

    out_rows = []

    # --- fixed eye selection ---
    fixed_eye: Optional[str] = None  # "left" or "right"
    sum_conf = {"left": 0.0, "right": 0.0}
    cnt_conf = {"left": 0, "right": 0}

    def choose_fixed_eye() -> Optional[str]:
        # pick the eye with higher average conf (needs at least a few samples)
        l = sum_conf["left"] / max(cnt_conf["left"], 1)
        r = sum_conf["right"] / max(cnt_conf["right"], 1)
        if cnt_conf["left"] < 5 and cnt_conf["right"] < 5:
            return None
        return "left" if l >= r else "right"

    for i in range(n):
        ret, frame = cap.read()
        if not ret or frame is None:
            out_rows.append(
                dict(
                    frame_id=frame_ids[i],
                    t_capture_s=t[i],
                    eye=None,
                    # full-frame pupil
                    pupil_x=None, pupil_y=None, pupil_x_norm=None, pupil_y_norm=None,
                    # ROI info
                    eye_x0=None, eye_y0=None, eye_w=None, eye_h=None,
                    # pupil in ROI coords (0..1)
                    pupil_u=None, pupil_v=None,
                    conf=0.0,
                    ok=0,
                )
            )
            continue

        left, right = fm.extract_eyes(frame)

        # helper: run detector on an eye roi
        def eval_eye(eye_roi):
            if eye_roi is None:
                return None, None
            res = detect_pupil_center(eye_roi.roi_bgr)
            if res is None:
                return None, None
            # pupil in full frame
            pupil_x = eye_roi.x0 + res.cx
            pupil_y = eye_roi.y0 + res.cy
            eye_w = max(1, eye_roi.x1 - eye_roi.x0)
            eye_h = max(1, eye_roi.y1 - eye_roi.y0)
            # pupil normalized within ROI
            u = (pupil_x - eye_roi.x0) / eye_w
            v = (pupil_y - eye_roi.y0) / eye_h
            return res, (pupil_x, pupil_y, u, v, eye_roi.x0, eye_roi.y0, eye_w, eye_h)

        # During initial window, estimate which eye is more stable (for fixed mode)
        if eye_mode == "fixed" and fixed_eye is None and i < pick_window_frames:
            for eye_roi in (left, right):
                if eye_roi is None:
                    continue
                res = detect_pupil_center(eye_roi.roi_bgr)
                if res is None:
                    continue
                if res.conf >= min_conf:
                    sum_conf[eye_roi.eye] += float(res.conf)
                    cnt_conf[eye_roi.eye] += 1

            if i == pick_window_frames - 1:
                fixed_eye = choose_fixed_eye()
                _log(f"[Pupil] fixed_eye selected: {fixed_eye} (left_avg={sum_conf['left']/max(cnt_conf['left'],1):.2f}, right_avg={sum_conf['right']/max(cnt_conf['right'],1):.2f})")

        chosen_eye_roi = None
        chosen_res = None
        chosen_pack = None

        if eye_mode == "fixed" and fixed_eye in ("left", "right"):
            chosen_eye_roi = left if fixed_eye == "left" else right
            chosen_res, chosen_pack = eval_eye(chosen_eye_roi)
        else:
            # best eye per frame
            best_res = None
            best_pack = None
            best_eye = None
            for eye_roi in (left, right):
                res, pack = eval_eye(eye_roi)
                if res is None:
                    continue
                if best_res is None or res.conf > best_res.conf:
                    best_res = res
                    best_pack = pack
                    best_eye = eye_roi
            chosen_eye_roi = best_eye
            chosen_res = best_res
            chosen_pack = best_pack

        if chosen_res is None or chosen_pack is None or chosen_res.conf < min_conf or chosen_eye_roi is None:
            out_rows.append(
                dict(
                    frame_id=frame_ids[i],
                    t_capture_s=t[i],
                    eye=None,
                    pupil_x=None, pupil_y=None,
                    pupil_x_norm=None, pupil_y_norm=None,
                    eye_x0=None, eye_y0=None, eye_w=None, eye_h=None,
                    pupil_u=None, pupil_v=None,
                    conf=float(chosen_res.conf) if chosen_res else 0.0,
                    ok=0,
                )
            )
        else:
            pupil_x, pupil_y, u, v, ex0, ey0, ew, eh = chosen_pack
            out_rows.append(
                dict(
                    frame_id=frame_ids[i],
                    t_capture_s=t[i],
                    eye=chosen_eye_roi.eye,
                    pupil_x=float(pupil_x),
                    pupil_y=float(pupil_y),
                    pupil_x_norm=float(pupil_x / w_frame),
                    pupil_y_norm=float(pupil_y / h_frame),
                    eye_x0=int(ex0),
                    eye_y0=int(ey0),
                    eye_w=int(ew),
                    eye_h=int(eh),
                    pupil_u=float(u),
                    pupil_v=float(v),
                    conf=float(chosen_res.conf),
                    ok=1,
                )
            )

        if (i + 1) % 300 == 0:
            _log(f"[Pupil] {i+1}/{n} frames...")

    cap.release()
    fm.close()

    out_path = session_dir / "pupil.csv"
    pd.DataFrame(out_rows).to_csv(out_path, index=False)
    ok_count = int(pd.DataFrame(out_rows)["ok"].sum())
    _log(f"[Pupil] Wrote {out_path.name} | ok_frames={ok_count}/{n}")
    return out_path