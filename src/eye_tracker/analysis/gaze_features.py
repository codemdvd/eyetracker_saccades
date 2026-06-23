from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd


BASIC_FEATURE_COLUMNS = ["pupil_u_smooth", "pupil_v_smooth"]
RICH_FEATURE_COLUMNS = [
    "pupil_u_smooth",
    "pupil_v_smooth",
    "selected_eye_center_x_norm",
    "selected_eye_center_y_norm",
    "interocular_dist_norm",
    "eye_line_dy_norm",
    "selected_eye_aspect_ratio",
]
LANDMARK_FEATURE_COLUMNS = [
    "selected_iris_rel_x",
    "selected_iris_rel_y",
    "selected_eye_center_x_norm",
    "selected_eye_center_y_norm",
    "selected_eye_open_ratio",
    "selected_eye_angle_sin",
    "selected_eye_angle_cos",
    "selected_eye_width_norm",
    "selected_eye_height_norm",
    "interocular_dist_norm",
    "eye_line_dy_norm",
]
HYBRID_FEATURE_COLUMNS = [
    "pupil_u_smooth",
    "pupil_v_smooth",
    "selected_iris_rel_x",
    "selected_iris_rel_y",
    "selected_eye_center_x_norm",
    "selected_eye_center_y_norm",
    "selected_eye_open_ratio",
    "selected_eye_angle_sin",
    "selected_eye_angle_cos",
    "selected_eye_width_norm",
    "selected_eye_height_norm",
    "interocular_dist_norm",
    "eye_line_dy_norm",
]

# Pupil-glint vector: compensates for head translation.
# pg_u = pupil_u - glint_u stays constant when head moves (both shift equally).
GLINT_FEATURE_COLUMNS = [
    "pg_u_smooth",
    "pg_v_smooth",
]

GLINT_GEOMETRY_FEATURE_COLUMNS = [
    "pg_u_smooth",
    "pg_v_smooth",
    "selected_eye_center_x_norm",
    "selected_eye_center_y_norm",
    "interocular_dist_norm",
    "eye_line_dy_norm",
    "selected_eye_aspect_ratio",
]

# Drift-robust: replaces absolute eye_center_x/y_norm with iris position relative to
# eye corners (iris_rel_x/y). Both are computed in the ROI frame, so head translation
# does not shift them — only the actual gaze direction does.
DRIFT_ROBUST_FEATURE_COLUMNS = [
    "pupil_u_smooth",
    "pupil_v_smooth",
    "selected_iris_rel_x",
    "selected_iris_rel_y",
    "interocular_dist_norm",
    "eye_line_dy_norm",
    "selected_eye_aspect_ratio",
]

# 4-feature compact set: allows degree=2 polynomial (15 terms) with Ridge regularization.
# Combines YOLO pupil (absolute in ROI) with FaceMesh iris (relative to eye anatomy).
PUPIL_IRIS_FEATURE_COLUMNS = [
    "pupil_u_smooth",
    "pupil_v_smooth",
    "selected_iris_rel_x",
    "selected_iris_rel_y",
]

# Head-pose-robust: adds explicit yaw/pitch terms so the linear model can
# correct for residual head-rotation-induced pupil shifts.
HEAD_ROBUST_FEATURE_COLUMNS = [
    "pupil_u_smooth",
    "pupil_v_smooth",
    "selected_iris_rel_x",
    "selected_iris_rel_y",
    "head_yaw_norm",
    "head_pitch_norm",
    "interocular_dist_norm",
    "eye_line_dy_norm",
]

# Hybrid + explicit head yaw/pitch: full hybrid feature set extended with
# head-rotation correction terms. Best of both worlds.
HYBRID_HEAD_FEATURE_COLUMNS = HYBRID_FEATURE_COLUMNS + [
    "head_yaw_norm",
    "head_pitch_norm",
]

# L2CS pretrained gaze angles combined with hybrid landmark features.
# l2cs_gaze_yaw / l2cs_gaze_pitch are absolute gaze direction from a model
# trained on 100K+ images — adds a strong person-independent prior.
L2CS_HYBRID_FEATURE_COLUMNS = HYBRID_FEATURE_COLUMNS + [
    "l2cs_gaze_yaw",
    "l2cs_gaze_pitch",
]

# Everything: hybrid + head pose + L2CS. Uses Ridge to handle the 17-feature,
# 16-target regime (barely over-determined — regularization keeps it stable).
L2CS_HYBRID_HEAD_FEATURE_COLUMNS = HYBRID_FEATURE_COLUMNS + [
    "head_yaw_norm",
    "head_pitch_norm",
    "l2cs_gaze_yaw",
    "l2cs_gaze_pitch",
]

# Standalone L2CS: appearance-based only (2 features, degree=2 allowed).
L2CS_ONLY_FEATURE_COLUMNS = [
    "l2cs_gaze_yaw",
    "l2cs_gaze_pitch",
]

# L2CS + pupil: minimal combination (4 features, degree=2 allowed).
L2CS_BASIC_FEATURE_COLUMNS = [
    "pupil_u_smooth",
    "pupil_v_smooth",
    "l2cs_gaze_yaw",
    "l2cs_gaze_pitch",
]

# Compact 6-feature set for degree=2: pupil + iris-relative + L2CS angles.
# Captures both geometric position and appearance gaze cues with enough
# curvature terms (28 poly terms) to model peripheral non-linearity.
L2CS_COMPACT_FEATURE_COLUMNS = [
    "pupil_u_smooth",
    "pupil_v_smooth",
    "selected_iris_rel_x",
    "selected_iris_rel_y",
    "l2cs_gaze_yaw",
    "l2cs_gaze_pitch",
]


def get_calibration_feature_columns(feature_set: str = "rich") -> list[str]:
    if feature_set == "basic":
        return list(BASIC_FEATURE_COLUMNS)
    if feature_set == "geometry":
        return list(RICH_FEATURE_COLUMNS)
    if feature_set == "rich":
        return list(LANDMARK_FEATURE_COLUMNS)
    if feature_set == "landmark":
        return list(LANDMARK_FEATURE_COLUMNS)
    if feature_set == "hybrid":
        return list(HYBRID_FEATURE_COLUMNS)
    if feature_set == "glint":
        return list(GLINT_FEATURE_COLUMNS)
    if feature_set == "glint_geometry":
        return list(GLINT_GEOMETRY_FEATURE_COLUMNS)
    if feature_set == "drift_robust":
        return list(DRIFT_ROBUST_FEATURE_COLUMNS)
    if feature_set == "pupil_iris":
        return list(PUPIL_IRIS_FEATURE_COLUMNS)
    if feature_set == "head_robust":
        return list(HEAD_ROBUST_FEATURE_COLUMNS)
    if feature_set == "hybrid_head":
        return list(HYBRID_HEAD_FEATURE_COLUMNS)
    if feature_set == "l2cs_hybrid":
        return list(L2CS_HYBRID_FEATURE_COLUMNS)
    if feature_set == "l2cs_hybrid_head":
        return list(L2CS_HYBRID_HEAD_FEATURE_COLUMNS)
    if feature_set == "l2cs_only":
        return list(L2CS_ONLY_FEATURE_COLUMNS)
    if feature_set == "l2cs_basic":
        return list(L2CS_BASIC_FEATURE_COLUMNS)
    if feature_set == "l2cs_compact":
        return list(L2CS_COMPACT_FEATURE_COLUMNS)
    raise ValueError(f"Unsupported feature_set={feature_set!r}")


def resolve_effective_degree(
    feature_columns: list[str],
    requested_degree: int,
    n_calib_targets: int = 25,
) -> int:
    if int(requested_degree) <= 1:
        return 1
    n = len(feature_columns)
    # Number of degree-2 polynomial terms: 1 + n + n*(n+1)/2
    n_terms = 1 + n + n * (n + 1) // 2
    # Allow degree=2 when calibration targets >= 60% of term count.
    # Ridge regularisation handles mild under-determination; threshold of 0.6
    # is empirically chosen as the point where Ridge gives stable solutions.
    if n_calib_targets < n_terms * 0.6:
        return 1
    return int(requested_degree)


def add_geometry_feature_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()

    if "selected_eye_center_x_norm" not in out.columns:
        x0 = pd.to_numeric(out.get("eye_x0"), errors="coerce")
        w = pd.to_numeric(out.get("eye_w"), errors="coerce")
        frame_w = pd.to_numeric(out.get("frame_w"), errors="coerce")
        with np.errstate(divide="ignore", invalid="ignore"):
            out["selected_eye_center_x_norm"] = (x0 + (0.5 * w)) / frame_w

    if "selected_eye_center_y_norm" not in out.columns:
        y0 = pd.to_numeric(out.get("eye_y0"), errors="coerce")
        h = pd.to_numeric(out.get("eye_h"), errors="coerce")
        frame_h = pd.to_numeric(out.get("frame_h"), errors="coerce")
        with np.errstate(divide="ignore", invalid="ignore"):
            out["selected_eye_center_y_norm"] = (y0 + (0.5 * h)) / frame_h

    if "selected_eye_aspect_ratio" not in out.columns:
        w = pd.to_numeric(out.get("eye_w"), errors="coerce")
        h = pd.to_numeric(out.get("eye_h"), errors="coerce")
        with np.errstate(divide="ignore", invalid="ignore"):
            out["selected_eye_aspect_ratio"] = h / w

    required_pair = {
        "left_eye_center_x_norm",
        "left_eye_center_y_norm",
        "right_eye_center_x_norm",
        "right_eye_center_y_norm",
    }
    if required_pair.issubset(out.columns):
        lx = pd.to_numeric(out.get("left_eye_center_x_norm"), errors="coerce")
        ly = pd.to_numeric(out.get("left_eye_center_y_norm"), errors="coerce")
        rx = pd.to_numeric(out.get("right_eye_center_x_norm"), errors="coerce")
        ry = pd.to_numeric(out.get("right_eye_center_y_norm"), errors="coerce")
        if "interocular_dist_norm" not in out.columns:
            out["interocular_dist_norm"] = np.hypot(rx - lx, ry - ly)
        if "eye_line_dy_norm" not in out.columns:
            out["eye_line_dy_norm"] = ry - ly
    else:
        if "interocular_dist_norm" not in out.columns:
            out["interocular_dist_norm"] = np.nan
        if "eye_line_dy_norm" not in out.columns:
            out["eye_line_dy_norm"] = np.nan

    if "selected_eye_angle_sin" not in out.columns or "selected_eye_angle_cos" not in out.columns:
        angle = pd.to_numeric(out.get("selected_eye_angle_rad"), errors="coerce")
        if "selected_eye_angle_sin" not in out.columns:
            out["selected_eye_angle_sin"] = np.sin(angle)
        if "selected_eye_angle_cos" not in out.columns:
            out["selected_eye_angle_cos"] = np.cos(angle)

    for col in [
        "selected_iris_rel_x",
        "selected_iris_rel_y",
        "selected_eye_open_ratio",
        "selected_eye_width_norm",
        "selected_eye_height_norm",
    ]:
        if col not in out.columns:
            out[col] = np.nan

    return out


def build_feature_matrix(df: pd.DataFrame, feature_columns: list[str]) -> np.ndarray:
    df_feat = add_geometry_feature_columns(df)
    return df_feat[feature_columns].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)


def extract_frame_geometry_features(
    *,
    left_eye,
    right_eye,
    selected_eye: Optional[str],
    frame_w: int,
    frame_h: int,
) -> dict:
    def _pack(eye_roi):
        if eye_roi is None or frame_w <= 0 or frame_h <= 0:
            return {
                "x0": np.nan,
                "y0": np.nan,
                "w": np.nan,
                "h": np.nan,
                "center_x_norm": np.nan,
                "center_y_norm": np.nan,
                "aspect_ratio": np.nan,
                "corner_min_x_norm": np.nan,
                "corner_min_y_norm": np.nan,
                "corner_max_x_norm": np.nan,
                "corner_max_y_norm": np.nan,
                "iris_center_x_norm": np.nan,
                "iris_center_y_norm": np.nan,
                "iris_rel_x": np.nan,
                "iris_rel_y": np.nan,
                "eye_width_norm": np.nan,
                "eye_height_norm": np.nan,
                "eye_open_ratio": np.nan,
                "eye_angle_rad": np.nan,
            }
        w = float(max(0, eye_roi.x1 - eye_roi.x0))
        h = float(max(0, eye_roi.y1 - eye_roi.y0))
        return {
            "x0": float(eye_roi.x0),
            "y0": float(eye_roi.y0),
            "w": w,
            "h": h,
            "center_x_norm": float((eye_roi.x0 + 0.5 * w) / frame_w),
            "center_y_norm": float((eye_roi.y0 + 0.5 * h) / frame_h),
            "aspect_ratio": float(h / w) if w > 0 else np.nan,
            "corner_min_x_norm": float(getattr(eye_roi, "corner_min_x_norm", np.nan)),
            "corner_min_y_norm": float(getattr(eye_roi, "corner_min_y_norm", np.nan)),
            "corner_max_x_norm": float(getattr(eye_roi, "corner_max_x_norm", np.nan)),
            "corner_max_y_norm": float(getattr(eye_roi, "corner_max_y_norm", np.nan)),
            "iris_center_x_norm": float(getattr(eye_roi, "iris_center_x_norm", np.nan)),
            "iris_center_y_norm": float(getattr(eye_roi, "iris_center_y_norm", np.nan)),
            "iris_rel_x": float(getattr(eye_roi, "iris_rel_x", np.nan)),
            "iris_rel_y": float(getattr(eye_roi, "iris_rel_y", np.nan)),
            "eye_width_norm": float(getattr(eye_roi, "eye_width_norm", np.nan)),
            "eye_height_norm": float(getattr(eye_roi, "eye_height_norm", np.nan)),
            "eye_open_ratio": float(getattr(eye_roi, "eye_open_ratio", np.nan)),
            "eye_angle_rad": float(getattr(eye_roi, "eye_angle_rad", np.nan)),
        }

    left_pack = _pack(left_eye)
    right_pack = _pack(right_eye)
    chosen = left_pack if selected_eye == "left" else right_pack if selected_eye == "right" else None
    if chosen is None or not np.isfinite(chosen["center_x_norm"]):
        chosen = left_pack if np.isfinite(left_pack["center_x_norm"]) else right_pack

    lx = left_pack["center_x_norm"]
    ly = left_pack["center_y_norm"]
    rx = right_pack["center_x_norm"]
    ry = right_pack["center_y_norm"]
    interocular = np.hypot(rx - lx, ry - ly) if np.isfinite(lx) and np.isfinite(ly) and np.isfinite(rx) and np.isfinite(ry) else np.nan
    eye_line_dy = (ry - ly) if np.isfinite(ly) and np.isfinite(ry) else np.nan

    return {
        "frame_w": int(frame_w),
        "frame_h": int(frame_h),
        "left_eye_x0": None if not np.isfinite(left_pack["x0"]) else int(left_pack["x0"]),
        "left_eye_y0": None if not np.isfinite(left_pack["y0"]) else int(left_pack["y0"]),
        "left_eye_w": None if not np.isfinite(left_pack["w"]) else int(left_pack["w"]),
        "left_eye_h": None if not np.isfinite(left_pack["h"]) else int(left_pack["h"]),
        "left_eye_center_x_norm": None if not np.isfinite(left_pack["center_x_norm"]) else float(left_pack["center_x_norm"]),
        "left_eye_center_y_norm": None if not np.isfinite(left_pack["center_y_norm"]) else float(left_pack["center_y_norm"]),
        "left_eye_aspect_ratio": None if not np.isfinite(left_pack["aspect_ratio"]) else float(left_pack["aspect_ratio"]),
        "right_eye_x0": None if not np.isfinite(right_pack["x0"]) else int(right_pack["x0"]),
        "right_eye_y0": None if not np.isfinite(right_pack["y0"]) else int(right_pack["y0"]),
        "right_eye_w": None if not np.isfinite(right_pack["w"]) else int(right_pack["w"]),
        "right_eye_h": None if not np.isfinite(right_pack["h"]) else int(right_pack["h"]),
        "right_eye_center_x_norm": None if not np.isfinite(right_pack["center_x_norm"]) else float(right_pack["center_x_norm"]),
        "right_eye_center_y_norm": None if not np.isfinite(right_pack["center_y_norm"]) else float(right_pack["center_y_norm"]),
        "right_eye_aspect_ratio": None if not np.isfinite(right_pack["aspect_ratio"]) else float(right_pack["aspect_ratio"]),
        "selected_eye_center_x_norm": None if chosen is None or not np.isfinite(chosen["center_x_norm"]) else float(chosen["center_x_norm"]),
        "selected_eye_center_y_norm": None if chosen is None or not np.isfinite(chosen["center_y_norm"]) else float(chosen["center_y_norm"]),
        "selected_eye_aspect_ratio": None if chosen is None or not np.isfinite(chosen["aspect_ratio"]) else float(chosen["aspect_ratio"]),
        "selected_eye_corner_min_x_norm": None if chosen is None or not np.isfinite(chosen["corner_min_x_norm"]) else float(chosen["corner_min_x_norm"]),
        "selected_eye_corner_min_y_norm": None if chosen is None or not np.isfinite(chosen["corner_min_y_norm"]) else float(chosen["corner_min_y_norm"]),
        "selected_eye_corner_max_x_norm": None if chosen is None or not np.isfinite(chosen["corner_max_x_norm"]) else float(chosen["corner_max_x_norm"]),
        "selected_eye_corner_max_y_norm": None if chosen is None or not np.isfinite(chosen["corner_max_y_norm"]) else float(chosen["corner_max_y_norm"]),
        "selected_iris_center_x_norm": None if chosen is None or not np.isfinite(chosen["iris_center_x_norm"]) else float(chosen["iris_center_x_norm"]),
        "selected_iris_center_y_norm": None if chosen is None or not np.isfinite(chosen["iris_center_y_norm"]) else float(chosen["iris_center_y_norm"]),
        "selected_iris_rel_x": None if chosen is None or not np.isfinite(chosen["iris_rel_x"]) else float(chosen["iris_rel_x"]),
        "selected_iris_rel_y": None if chosen is None or not np.isfinite(chosen["iris_rel_y"]) else float(chosen["iris_rel_y"]),
        "selected_eye_width_norm": None if chosen is None or not np.isfinite(chosen["eye_width_norm"]) else float(chosen["eye_width_norm"]),
        "selected_eye_height_norm": None if chosen is None or not np.isfinite(chosen["eye_height_norm"]) else float(chosen["eye_height_norm"]),
        "selected_eye_open_ratio": None if chosen is None or not np.isfinite(chosen["eye_open_ratio"]) else float(chosen["eye_open_ratio"]),
        "selected_eye_angle_rad": None if chosen is None or not np.isfinite(chosen["eye_angle_rad"]) else float(chosen["eye_angle_rad"]),
        "selected_eye_angle_sin": None if chosen is None or not np.isfinite(chosen["eye_angle_rad"]) else float(np.sin(chosen["eye_angle_rad"])),
        "selected_eye_angle_cos": None if chosen is None or not np.isfinite(chosen["eye_angle_rad"]) else float(np.cos(chosen["eye_angle_rad"])),
        "interocular_dist_norm": None if not np.isfinite(interocular) else float(interocular),
        "eye_line_dy_norm": None if not np.isfinite(eye_line_dy) else float(eye_line_dy),
    }
