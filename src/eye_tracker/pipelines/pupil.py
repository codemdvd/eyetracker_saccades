from __future__ import annotations

from pathlib import Path
from typing import Callable, Optional, Literal

import cv2
import numpy as np
import pandas as pd

from eye_tracker.analysis import extract_frame_geometry_features
from eye_tracker.pupil import DetectorName, create_pupil_detector
from eye_tracker.pupil.pupil_baseline import find_glint_center
from eye_tracker.vision.eye_roi import FaceMeshEyeROI


EyeMode = Literal["fixed", "best"]


def _iris_expected_pupil(eye_roi, *, frame_w: int, frame_h: int) -> tuple[float, float, float, float] | None:
    if eye_roi is None or frame_w <= 0 or frame_h <= 0:
        return None
    iris_x_norm = float(getattr(eye_roi, "iris_center_x_norm", np.nan))
    iris_y_norm = float(getattr(eye_roi, "iris_center_y_norm", np.nan))
    if not np.isfinite(iris_x_norm) or not np.isfinite(iris_y_norm):
        return None
    eye_w = float(max(1, eye_roi.x1 - eye_roi.x0))
    eye_h = float(max(1, eye_roi.y1 - eye_roi.y0))
    expected_x = iris_x_norm * float(frame_w)
    expected_y = iris_y_norm * float(frame_h)
    expected_u = (expected_x - float(eye_roi.x0)) / eye_w
    expected_v = (expected_y - float(eye_roi.y0)) / eye_h
    return float(expected_x), float(expected_y), float(expected_u), float(expected_v)


def _score_detection_candidate(
    *,
    eye_roi,
    res,
    pack,
    frame_w: int,
    frame_h: int,
    min_conf: float,
    prev_uv: tuple[float, float] | None = None,
) -> dict:
    if eye_roi is None or res is None or pack is None:
        return {
            "raw_conf": 0.0,
            "refined_conf": 0.0,
            "accepted": False,
            "expected_x": None,
            "expected_y": None,
            "expected_u": None,
            "expected_v": None,
            "iris_offset_roi": None,
            "temporal_jump_roi": None,
            "openness_penalty": None,
        }

    pupil_x, pupil_y, u, v, *_ = pack
    raw_conf = float(max(res.conf, 0.0))
    expected = _iris_expected_pupil(eye_roi, frame_w=frame_w, frame_h=frame_h)
    iris_offset_roi = np.nan
    if expected is not None:
        _, _, expected_u, expected_v = expected
        iris_offset_roi = float(np.hypot(float(u) - expected_u, float(v) - expected_v))
    else:
        expected_u = np.nan
        expected_v = np.nan

    temporal_jump_roi = np.nan
    if prev_uv is not None and np.isfinite(prev_uv[0]) and np.isfinite(prev_uv[1]):
        temporal_jump_roi = float(np.hypot(float(u) - float(prev_uv[0]), float(v) - float(prev_uv[1])))

    eye_open_ratio = float(getattr(eye_roi, "eye_open_ratio", np.nan))
    offset_penalty = 0.0 if not np.isfinite(iris_offset_roi) else float(np.clip((iris_offset_roi - 0.03) / 0.18, 0.0, 1.0))
    jump_penalty = 0.0 if not np.isfinite(temporal_jump_roi) else float(np.clip((temporal_jump_roi - 0.04) / 0.25, 0.0, 1.0))
    openness_penalty = 0.0 if not np.isfinite(eye_open_ratio) else float(np.clip((0.18 - eye_open_ratio) / 0.10, 0.0, 1.0))

    refined_conf = raw_conf
    refined_conf *= 1.0 - (0.55 * offset_penalty)
    refined_conf *= 1.0 - (0.35 * jump_penalty)
    refined_conf *= 1.0 - (0.20 * openness_penalty)
    refined_conf = float(np.clip(refined_conf, 0.0, 1.0))

    accepted = refined_conf >= float(min_conf)
    # Pupil at the very edge of the ROI is always an artifact (eyelid / eyelash)
    if np.isfinite(v) and (v < 0.05 or v > 0.95):
        accepted = False
    if np.isfinite(u) and (u < 0.02 or u > 0.98):
        accepted = False
    if np.isfinite(iris_offset_roi) and iris_offset_roi > 0.25 and raw_conf < 0.90:
        accepted = False
    if np.isfinite(temporal_jump_roi) and temporal_jump_roi > 0.35 and raw_conf < 0.90:
        accepted = False

    return {
        "raw_conf": raw_conf,
        "refined_conf": refined_conf,
        "accepted": bool(accepted),
        "expected_x": None if expected is None else float(expected[0]),
        "expected_y": None if expected is None else float(expected[1]),
        "expected_u": None if not np.isfinite(expected_u) else float(expected_u),
        "expected_v": None if not np.isfinite(expected_v) else float(expected_v),
        "iris_offset_roi": None if not np.isfinite(iris_offset_roi) else float(iris_offset_roi),
        "temporal_jump_roi": None if not np.isfinite(temporal_jump_roi) else float(temporal_jump_roi),
        "openness_penalty": None if not np.isfinite(openness_penalty) else float(openness_penalty),
    }


def _select_fixed_eye(
    video_path: Path,
    n_frames: int,
    pick_window_frames: int,
    min_conf: float,
    detector_name: DetectorName = "baseline",
    yolo_weights_path: Optional[str] = None,
    yolo_train_imgsz: int = 640,
    yolo_conf: float = 0.25,
    yolo_iou: float = 0.5,
    yolo_device: str = "cpu",
    yolo_half: bool = False,
    log: Optional[Callable[[str], None]] = None,
) -> str:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open {video_path}")

    fm = FaceMeshEyeROI()
    detector = create_pupil_detector(
        detector_name,
        yolo_weights_path=yolo_weights_path,
        yolo_train_imgsz=yolo_train_imgsz,
        yolo_conf=yolo_conf,
        yolo_iou=yolo_iou,
        yolo_device=yolo_device,
        yolo_half=yolo_half,
    )
    sum_conf = {"left": 0.0, "right": 0.0}
    cnt_det = {"left": 0, "right": 0}
    cnt_accept = {"left": 0, "right": 0}

    def _log(msg: str) -> None:
        if log:
            log(msg)

    n_pick = min(int(n_frames), int(max(1, pick_window_frames)))
    try:
        for _ in range(n_pick):
            ret, frame = cap.read()
            if not ret or frame is None:
                continue

            left, right = fm.extract_eyes(frame)
            for eye_roi in (left, right):
                if eye_roi is None:
                    continue
                res = detector.detect(eye_roi.roi_bgr)
                if res is None:
                    continue
                pupil_x = eye_roi.x0 + res.cx
                pupil_y = eye_roi.y0 + res.cy
                eye_w = max(1, eye_roi.x1 - eye_roi.x0)
                eye_h = max(1, eye_roi.y1 - eye_roi.y0)
                pack = (pupil_x, pupil_y, (pupil_x - eye_roi.x0) / eye_w, (pupil_y - eye_roi.y0) / eye_h, eye_roi.x0, eye_roi.y0, eye_w, eye_h, None, None, None, None)
                candidate = _score_detection_candidate(
                    eye_roi=eye_roi,
                    res=res,
                    pack=pack,
                    frame_w=frame.shape[1],
                    frame_h=frame.shape[0],
                    min_conf=min_conf,
                )
                sum_conf[eye_roi.eye] += float(candidate["refined_conf"])
                cnt_det[eye_roi.eye] += 1
                cnt_accept[eye_roi.eye] += int(candidate["accepted"])
    finally:
        cap.release()
        fm.close()

    score_left = (3.0 * cnt_accept["left"]) + sum_conf["left"]
    score_right = (3.0 * cnt_accept["right"]) + sum_conf["right"]
    fixed_eye = "left" if score_left >= score_right else "right"

    avg_left = sum_conf["left"] / max(cnt_det["left"], 1)
    avg_right = sum_conf["right"] / max(cnt_det["right"], 1)
    _log(
        "[Pupil] fixed_eye selection "
        f"(frames={n_pick}): left_count={cnt_det['left']} left_ok={cnt_accept['left']} left_avg={avg_left:.3f} "
        f"| right_count={cnt_det['right']} right_ok={cnt_accept['right']} right_avg={avg_right:.3f} -> {fixed_eye}"
    )
    return fixed_eye


# ---------------------------------------------------------------------------
# Module-level chunk worker — must be top-level for Windows spawn.
# Handles fixed-eye mode only (default for all GUI / CLI calls).
# ---------------------------------------------------------------------------

def _pupil_chunk_worker(args: dict) -> list[dict]:
    """Process one contiguous video chunk and return per-frame pupil rows."""
    import cv2 as _cv2
    from eye_tracker.vision.eye_roi import FaceMeshEyeROI as _FM
    from eye_tracker.pupil import create_pupil_detector as _cpd
    from eye_tracker.pupil.pupil_baseline import find_glint_center as _fgc
    from eye_tracker.analysis import extract_frame_geometry_features as _efgf

    video_path = str(args["video_path"])
    start_frame = int(args["start_frame"])
    frame_ids_list: list = args["frame_ids"]
    timestamps_list: list = args["timestamps"]
    stride = int(args["stride"])
    fixed_eye: str = str(args["fixed_eye"])
    w_frame = int(args["w_frame"])
    h_frame = int(args["h_frame"])
    min_conf = float(args["min_conf"])

    cap = _cv2.VideoCapture(video_path)
    if start_frame > 0:
        cap.set(_cv2.CAP_PROP_POS_FRAMES, float(start_frame))
    fm = _FM()
    detector = _cpd(
        str(args["detector_name"]),
        yolo_weights_path=args.get("yolo_weights_path"),
        yolo_train_imgsz=int(args.get("yolo_train_imgsz", 640)),
        yolo_conf=float(args.get("yolo_conf", 0.25)),
        yolo_iou=float(args.get("yolo_iou", 0.5)),
        yolo_device=str(args.get("yolo_device", "cpu")),
        yolo_half=bool(args.get("yolo_half", False)),
    )

    rows: list[dict] = []
    last_good_uv: dict = {}

    def _null(base: dict) -> dict:
        return {
            **base,
            "eye": None,
            "pupil_x": None, "pupil_y": None,
            "pupil_x_norm": None, "pupil_y_norm": None,
            "eye_x0": None, "eye_y0": None, "eye_w": None, "eye_h": None,
            "pupil_u": None, "pupil_v": None,
            "default_conf_ok": 0, "conf": 0.0, "ok": 0,
            "frame_w": w_frame, "frame_h": h_frame,
            "left_eye_x0": None, "left_eye_y0": None,
            "left_eye_w": None, "left_eye_h": None,
            "left_eye_center_x_norm": None, "left_eye_center_y_norm": None,
            "left_eye_aspect_ratio": None,
            "right_eye_x0": None, "right_eye_y0": None,
            "right_eye_w": None, "right_eye_h": None,
            "right_eye_center_x_norm": None, "right_eye_center_y_norm": None,
            "right_eye_aspect_ratio": None,
            "selected_eye_center_x_norm": None, "selected_eye_center_y_norm": None,
            "selected_eye_aspect_ratio": None,
            "interocular_dist_norm": None, "eye_line_dy_norm": None,
        }

    for local_i in range(len(frame_ids_list)):
        global_i = start_frame + local_i
        ret, frame = cap.read()
        base_row = {
            "frame_id": frame_ids_list[local_i],
            "t_capture_s": timestamps_list[local_i],
            "selected_eye": fixed_eye,
        }

        if not ret or frame is None or global_i % stride != 0:
            rows.append(_null(base_row))
            continue

        left, right = fm.extract_eyes(frame)
        chosen = left if fixed_eye == "left" else right
        geom = _efgf(left_eye=left, right_eye=right,
                     selected_eye=fixed_eye, frame_w=w_frame, frame_h=h_frame)
        head_pose = fm.get_head_pose_features() or {}
        bwg = {**base_row, **geom, **head_pose}

        if chosen is None:
            rows.append({**bwg, "eye": fixed_eye, "pupil_x": None, "pupil_y": None,
                         "pupil_x_norm": None, "pupil_y_norm": None,
                         "eye_x0": None, "eye_y0": None, "eye_w": None, "eye_h": None,
                         "pupil_u": None, "pupil_v": None,
                         "default_conf_ok": 0, "conf": 0.0, "ok": 0})
            continue

        res = detector.detect(chosen.roi_bgr)
        if res is None:
            ew = int(max(0, chosen.x1 - chosen.x0))
            eh = int(max(0, chosen.y1 - chosen.y0))
            rows.append({**bwg, "eye": chosen.eye, "selected_eye": fixed_eye,
                         "pupil_x": None, "pupil_y": None,
                         "pupil_x_norm": None, "pupil_y_norm": None,
                         "eye_x0": int(chosen.x0), "eye_y0": int(chosen.y0),
                         "eye_w": ew, "eye_h": eh,
                         "pupil_u": None, "pupil_v": None,
                         "default_conf_ok": 0, "refined_conf_ok": 0,
                         "detector_conf_raw": 0.0, "conf": 0.0, "ok": 0,
                         "pupil_expected_x": None, "pupil_expected_y": None,
                         "pupil_expected_u": None, "pupil_expected_v": None,
                         "pupil_iris_offset_roi": None,
                         "pupil_temporal_jump_roi": None, "pupil_openness_penalty": None})
            continue

        px = chosen.x0 + res.cx
        py = chosen.y0 + res.cy
        ew = max(1, chosen.x1 - chosen.x0)
        eh = max(1, chosen.y1 - chosen.y0)
        u = (px - chosen.x0) / ew
        v = (py - chosen.y0) / eh
        glint = _fgc(chosen.roi_bgr)
        gu = float(glint[0] / ew) if glint is not None else None
        gv = float(glint[1] / eh) if glint is not None else None
        pack = (px, py, u, v, chosen.x0, chosen.y0, ew, eh, gu, gv,
                float(u - gu) if gu is not None else None,
                float(v - gv) if gv is not None else None)
        cand = _score_detection_candidate(
            eye_roi=chosen, res=res, pack=pack,
            frame_w=w_frame, frame_h=h_frame, min_conf=min_conf,
            prev_uv=last_good_uv.get(chosen.eye),
        )
        rok = int(bool(cand["accepted"]))
        if rok:
            last_good_uv[chosen.eye] = (float(u), float(v))

        rows.append({
            **bwg,
            "eye": chosen.eye, "selected_eye": fixed_eye,
            "pupil_x": float(px), "pupil_y": float(py),
            "pupil_x_norm": float(px / w_frame), "pupil_y_norm": float(py / h_frame),
            "eye_x0": int(chosen.x0), "eye_y0": int(chosen.y0),
            "eye_w": int(ew), "eye_h": int(eh),
            "pupil_u": float(u), "pupil_v": float(v),
            "glint_u": gu, "glint_v": gv,
            "pg_u": pack[10], "pg_v": pack[11],
            "default_conf_ok": int(float(res.conf) >= min_conf),
            "refined_conf_ok": rok,
            "detector_conf_raw": float(res.conf),
            "conf": float(cand["refined_conf"]), "ok": rok,
            "pupil_expected_x": cand["expected_x"],
            "pupil_expected_y": cand["expected_y"],
            "pupil_expected_u": cand["expected_u"],
            "pupil_expected_v": cand["expected_v"],
            "pupil_iris_offset_roi": cand["iris_offset_roi"],
            "pupil_temporal_jump_roi": cand["temporal_jump_roi"],
            "pupil_openness_penalty": cand["openness_penalty"],
        })

    cap.release()
    fm.close()
    return rows


def extract_pupil(
    session_dir: str | Path,
    min_conf: float = 0.25,
    eye_mode: EyeMode = "fixed",
    pick_window_frames: int = 60,  # ~0.5s at 120fps
    detector_name: DetectorName = "baseline",
    yolo_weights_path: Optional[str] = None,
    yolo_train_imgsz: int = 640,
    yolo_conf: float = 0.25,
    yolo_iou: float = 0.5,
    yolo_device: str = "cpu",
    yolo_half: bool = False,
    stride: int = 1,
    n_workers: int = 1,
    l2cs_weights_path: Optional[str] = None,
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
    detector = create_pupil_detector(
        detector_name,
        yolo_weights_path=yolo_weights_path,
        yolo_train_imgsz=yolo_train_imgsz,
        yolo_conf=yolo_conf,
        yolo_iou=yolo_iou,
        yolo_device=yolo_device,
        yolo_half=yolo_half,
    )

    w_frame = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 1)
    h_frame = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 1)

    _log(
        f"[Pupil] Processing frames={n} stride={stride} "
        f"(video={n_video}, frames_csv={len(t)}) | "
        f"eye_mode={eye_mode} | detector={detector_name}"
    )

    out_rows = []
    last_good_uv: dict[str, tuple[float, float]] = {}
    fixed_eye: Optional[str] = None
    if eye_mode == "fixed":
        cap.release()
        fm.close()
        fixed_eye = _select_fixed_eye(
            video_path=video_path,
            n_frames=n,
            pick_window_frames=pick_window_frames,
            min_conf=min_conf,
            detector_name=detector_name,
            yolo_weights_path=yolo_weights_path,
            yolo_train_imgsz=yolo_train_imgsz,
            yolo_conf=yolo_conf,
            yolo_iou=yolo_iou,
            yolo_device=yolo_device,
            yolo_half=yolo_half,
            log=log,
        )
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise RuntimeError(f"Cannot reopen {video_path}")
        fm = FaceMeshEyeROI()
        detector = create_pupil_detector(
            detector_name,
            yolo_weights_path=yolo_weights_path,
            yolo_train_imgsz=yolo_train_imgsz,
            yolo_conf=yolo_conf,
            yolo_iou=yolo_iou,
            yolo_device=yolo_device,
            yolo_half=yolo_half,
        )

    # Load optional L2CS-Net gaze predictor (sequential path only).
    _l2cs: Optional[object] = None
    if l2cs_weights_path is not None:
        try:
            from eye_tracker.vision.l2cs_predictor import L2CSPredictor
            _l2cs = L2CSPredictor(l2cs_weights_path)
            _log(f"[Pupil] L2CS-Net loaded from {l2cs_weights_path}")
        except Exception as exc:
            _log(f"[Pupil] L2CS-Net load failed: {exc} — skipping")

    # Parallel dispatch: split into chunks, process with N subprocesses.
    # Falls back to sequential when n_workers <= 1 or eye_mode != "fixed".
    # L2CS model is not picklable — always use sequential when L2CS is active.
    _run_sequential = True
    if n_workers > 1 and eye_mode == "fixed" and fixed_eye is not None and _l2cs is None:
        cap.release()
        fm.close()
        out_rows = _run_pupil_parallel(
            video_path=video_path, n=n,
            frame_ids=frame_ids, t=t,
            fixed_eye=fixed_eye, w_frame=w_frame, h_frame=h_frame,
            min_conf=min_conf, stride=stride, n_workers=n_workers,
            detector_name=detector_name,
            yolo_weights_path=yolo_weights_path,
            yolo_train_imgsz=yolo_train_imgsz,
            yolo_conf=yolo_conf, yolo_iou=yolo_iou,
            yolo_device=yolo_device, yolo_half=yolo_half,
            log=_log,
        )
        _run_sequential = False

    for i in range(n if _run_sequential else 0):
        ret, frame = cap.read()
        base_row = {
            "frame_id": frame_ids[i],
            "t_capture_s": t[i],
            "selected_eye": fixed_eye,
        }
        if not ret or frame is None or i % stride != 0:
            out_rows.append(
                {
                    **base_row,
                    "eye": None,
                    "pupil_x": None,
                    "pupil_y": None,
                    "pupil_x_norm": None,
                    "pupil_y_norm": None,
                    "eye_x0": None,
                    "eye_y0": None,
                    "eye_w": None,
                    "eye_h": None,
                    "pupil_u": None,
                    "pupil_v": None,
                    "default_conf_ok": 0,
                    "conf": 0.0,
                    "ok": 0,
                    "frame_w": w_frame,
                    "frame_h": h_frame,
                    "left_eye_x0": None,
                    "left_eye_y0": None,
                    "left_eye_w": None,
                    "left_eye_h": None,
                    "left_eye_center_x_norm": None,
                    "left_eye_center_y_norm": None,
                    "left_eye_aspect_ratio": None,
                    "right_eye_x0": None,
                    "right_eye_y0": None,
                    "right_eye_w": None,
                    "right_eye_h": None,
                    "right_eye_center_x_norm": None,
                    "right_eye_center_y_norm": None,
                    "right_eye_aspect_ratio": None,
                    "selected_eye_center_x_norm": None,
                    "selected_eye_center_y_norm": None,
                    "selected_eye_aspect_ratio": None,
                    "interocular_dist_norm": None,
                    "eye_line_dy_norm": None,
                }
            )
            continue

        left, right = fm.extract_eyes(frame)
        head_pose = fm.get_head_pose_features() or {}
        if _l2cs is not None:
            face_crop = fm.get_face_crop(frame)
            l2cs_result = _l2cs.predict(face_crop) if face_crop is not None else None
            if l2cs_result is not None:
                head_pose["l2cs_gaze_yaw"] = l2cs_result[0]
                head_pose["l2cs_gaze_pitch"] = l2cs_result[1]
        # helper: run detector on an eye roi
        def eval_eye(eye_roi):
            if eye_roi is None:
                return None, None, None
            res = detector.detect(eye_roi.roi_bgr)
            if res is None:
                return None, None, None
            # pupil in full frame
            pupil_x = eye_roi.x0 + res.cx
            pupil_y = eye_roi.y0 + res.cy
            eye_w = max(1, eye_roi.x1 - eye_roi.x0)
            eye_h = max(1, eye_roi.y1 - eye_roi.y0)
            # pupil normalized within ROI
            u = (pupil_x - eye_roi.x0) / eye_w
            v = (pupil_y - eye_roi.y0) / eye_h
            # glint: find corneal reflection in the same ROI
            glint = find_glint_center(eye_roi.roi_bgr)
            glint_u = float(glint[0] / eye_w) if glint is not None else None
            glint_v = float(glint[1] / eye_h) if glint is not None else None
            pg_u = float(u - glint_u) if glint_u is not None else None
            pg_v = float(v - glint_v) if glint_v is not None else None
            pack = (pupil_x, pupil_y, u, v, eye_roi.x0, eye_roi.y0, eye_w, eye_h,
                    glint_u, glint_v, pg_u, pg_v)
            candidate = _score_detection_candidate(
                eye_roi=eye_roi,
                res=res,
                pack=pack,
                frame_w=w_frame,
                frame_h=h_frame,
                min_conf=min_conf,
                prev_uv=last_good_uv.get(eye_roi.eye),
            )
            return res, pack, candidate

        chosen_eye_roi = None
        chosen_res = None
        chosen_pack = None
        chosen_candidate = None

        if eye_mode == "fixed" and fixed_eye in ("left", "right"):
            chosen_eye_roi = left if fixed_eye == "left" else right
            chosen_res, chosen_pack, chosen_candidate = eval_eye(chosen_eye_roi)
        else:
            # best eye per frame
            best_res = None
            best_pack = None
            best_eye = None
            best_candidate = None
            for eye_roi in (left, right):
                res, pack, candidate = eval_eye(eye_roi)
                if res is None:
                    continue
                if (
                    best_candidate is None
                    or float(candidate["refined_conf"]) > float(best_candidate["refined_conf"])
                ):
                    best_res = res
                    best_pack = pack
                    best_eye = eye_roi
                    best_candidate = candidate
            chosen_eye_roi = best_eye
            chosen_res = best_res
            chosen_pack = best_pack
            chosen_candidate = best_candidate

        geometry_features = extract_frame_geometry_features(
            left_eye=left,
            right_eye=right,
            selected_eye=(
                fixed_eye if eye_mode == "fixed" else (chosen_eye_roi.eye if chosen_eye_roi is not None else None)
            ),
            frame_w=w_frame,
            frame_h=h_frame,
        )
        row_base_with_geometry = {
            **base_row,
            **geometry_features,
            **head_pose,
        }

        if chosen_eye_roi is None:
            out_rows.append(
                {
                    **row_base_with_geometry,
                    "eye": fixed_eye if eye_mode == "fixed" else None,
                    "pupil_x": None,
                    "pupil_y": None,
                    "pupil_x_norm": None,
                    "pupil_y_norm": None,
                    "eye_x0": None,
                    "eye_y0": None,
                    "eye_w": None,
                    "eye_h": None,
                    "pupil_u": None,
                    "pupil_v": None,
                    "default_conf_ok": 0,
                    "conf": float(chosen_res.conf) if chosen_res else 0.0,
                    "ok": 0,
                }
            )
        elif chosen_res is None or chosen_pack is None:
            ew = int(max(0, chosen_eye_roi.x1 - chosen_eye_roi.x0))
            eh = int(max(0, chosen_eye_roi.y1 - chosen_eye_roi.y0))
            out_rows.append(
                {
                    **row_base_with_geometry,
                    "eye": chosen_eye_roi.eye,
                    "selected_eye": fixed_eye if fixed_eye is not None else chosen_eye_roi.eye,
                    "pupil_x": None,
                    "pupil_y": None,
                    "pupil_x_norm": None,
                    "pupil_y_norm": None,
                    "eye_x0": int(chosen_eye_roi.x0),
                    "eye_y0": int(chosen_eye_roi.y0),
                    "eye_w": ew,
                    "eye_h": eh,
                    "pupil_u": None,
                    "pupil_v": None,
                    "default_conf_ok": 0,
                    "refined_conf_ok": 0,
                    "detector_conf_raw": 0.0,
                    "conf": 0.0,
                    "ok": 0,
                    "pupil_expected_x": None,
                    "pupil_expected_y": None,
                    "pupil_expected_u": None,
                    "pupil_expected_v": None,
                    "pupil_iris_offset_roi": None,
                    "pupil_temporal_jump_roi": None,
                    "pupil_openness_penalty": None,
                }
            )
        else:
            pupil_x, pupil_y, u, v, ex0, ey0, ew, eh, glint_u, glint_v, pg_u, pg_v = chosen_pack
            refined_conf = float(chosen_candidate["refined_conf"]) if chosen_candidate is not None else float(max(chosen_res.conf, 0.0))
            refined_ok = int(bool(chosen_candidate["accepted"])) if chosen_candidate is not None else int(refined_conf >= float(min_conf))
            if refined_ok:
                last_good_uv[chosen_eye_roi.eye] = (float(u), float(v))
            out_rows.append(
                {
                    **row_base_with_geometry,
                    "eye": chosen_eye_roi.eye,
                    "selected_eye": fixed_eye if fixed_eye is not None else chosen_eye_roi.eye,
                    "pupil_x": float(pupil_x),
                    "pupil_y": float(pupil_y),
                    "pupil_x_norm": float(pupil_x / w_frame),
                    "pupil_y_norm": float(pupil_y / h_frame),
                    "eye_x0": int(ex0),
                    "eye_y0": int(ey0),
                    "eye_w": int(ew),
                    "eye_h": int(eh),
                    "pupil_u": float(u),
                    "pupil_v": float(v),
                    "glint_u": glint_u,
                    "glint_v": glint_v,
                    "pg_u": pg_u,
                    "pg_v": pg_v,
                    "default_conf_ok": int(float(chosen_res.conf) >= float(min_conf)),
                    "refined_conf_ok": refined_ok,
                    "detector_conf_raw": float(chosen_res.conf),
                    "conf": refined_conf,
                    "ok": refined_ok,
                    "pupil_expected_x": None if chosen_candidate is None else chosen_candidate["expected_x"],
                    "pupil_expected_y": None if chosen_candidate is None else chosen_candidate["expected_y"],
                    "pupil_expected_u": None if chosen_candidate is None else chosen_candidate["expected_u"],
                    "pupil_expected_v": None if chosen_candidate is None else chosen_candidate["expected_v"],
                    "pupil_iris_offset_roi": None if chosen_candidate is None else chosen_candidate["iris_offset_roi"],
                    "pupil_temporal_jump_roi": None if chosen_candidate is None else chosen_candidate["temporal_jump_roi"],
                    "pupil_openness_penalty": None if chosen_candidate is None else chosen_candidate["openness_penalty"],
                }
            )

        if (i + 1) % 300 == 0:
            _log(f"[Pupil] {i+1}/{n} frames...")

    if _run_sequential:
        cap.release()
        fm.close()

    out_path = session_dir / "pupil.csv"
    df_out = pd.DataFrame(out_rows)
    df_out.to_csv(out_path, index=False)
    ok_count = int(df_out["ok"].sum())
    conf_ok_count = int(pd.to_numeric(df_out["default_conf_ok"], errors="coerce").fillna(0).sum())
    refined_conf_ok_count = int(pd.to_numeric(df_out["refined_conf_ok"], errors="coerce").fillna(0).sum()) if "refined_conf_ok" in df_out.columns else ok_count
    selected_eye_text = fixed_eye if fixed_eye is not None else "per-frame-best"
    _log(
        f"[Pupil] Wrote {out_path.name} | detected_frames={ok_count}/{n} | "
        f"default_conf_ok={conf_ok_count}/{n} | refined_conf_ok={refined_conf_ok_count}/{n} | "
        f"selected_eye={selected_eye_text} | detector={detector_name} | "
        f"stride={stride} | workers={n_workers}"
    )
    return out_path


# ---------------------------------------------------------------------------
# Parallel helper
# ---------------------------------------------------------------------------

def _run_pupil_parallel(
    *, video_path, n, frame_ids, t, fixed_eye, w_frame, h_frame,
    min_conf, stride, n_workers, detector_name, yolo_weights_path,
    yolo_train_imgsz, yolo_conf, yolo_iou, yolo_device, yolo_half, log,
) -> list[dict]:
    import math
    from concurrent.futures import ProcessPoolExecutor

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
            "frame_ids": frame_ids[start:end],
            "timestamps": t[start:end],
            "stride": stride,
            "fixed_eye": fixed_eye,
            "w_frame": w_frame,
            "h_frame": h_frame,
            "min_conf": min_conf,
            "detector_name": detector_name,
            "yolo_weights_path": yolo_weights_path,
            "yolo_train_imgsz": yolo_train_imgsz,
            "yolo_conf": yolo_conf,
            "yolo_iou": yolo_iou,
            "yolo_device": yolo_device,
            "yolo_half": yolo_half,
        })

    log(f"[Pupil] Launching {len(worker_args)} workers (chunk≈{chunk_size} frames each)...")

    try:
        with ProcessPoolExecutor(max_workers=len(worker_args)) as ex:
            chunk_results = list(ex.map(_pupil_chunk_worker, worker_args))
    except Exception as exc:
        log(f"[Pupil] Parallel launch failed ({exc}), falling back to sequential per-chunk...")
        chunk_results = [_pupil_chunk_worker(a) for a in worker_args]

    return [row for chunk in chunk_results for row in chunk]
