from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from pandas.errors import EmptyDataError

from eye_tracker.analysis.gaze_features import add_geometry_feature_columns


CALIB_PHASE = "calib"
VALIDATION_PHASE = "val"
_DEFAULT_CALIB_TARGETS = 9
DEFAULT_MICROSACCADE_MIN_FPS = 90.0
DEFAULT_PUPIL_SMOOTH_WINDOW = 5
DEFAULT_PUPIL_STABILITY_THRESHOLD = 0.025
DEFAULT_PUPIL_STABILITY_Z = 4.0
DEFAULT_PUPIL_VELOCITY_FLOOR = 2.0


def ensure_targets_phase(df_targets: pd.DataFrame) -> pd.DataFrame:
    df = df_targets.copy()
    if "phase" not in df.columns:
        df["phase"] = np.where(np.arange(len(df)) < _DEFAULT_CALIB_TARGETS, CALIB_PHASE, VALIDATION_PHASE)
        return df

    raw_phase = df["phase"].astype("string").fillna("")
    phase = raw_phase.str.strip().str.lower()
    fallback = np.where(np.arange(len(df)) < _DEFAULT_CALIB_TARGETS, CALIB_PHASE, VALIDATION_PHASE)
    df["phase"] = np.where(phase.isin([CALIB_PHASE, VALIDATION_PHASE]), phase, fallback)
    return df


def annotate_samples_with_targets(
    df_samples: pd.DataFrame,
    df_targets: Optional[pd.DataFrame],
    time_col: str = "t_capture_s",
) -> pd.DataFrame:
    if df_targets is None or df_targets.empty:
        out = df_samples.copy()
        out["target_active"] = 0
        out["target_id"] = pd.Series([pd.NA] * len(out), dtype="Int64")
        out["target_phase"] = pd.Series([pd.NA] * len(out), dtype="string")
        out["target_x"] = np.nan
        out["target_y"] = np.nan
        return out

    df_t = ensure_targets_phase(df_targets).sort_values("t_start_s").reset_index(drop=True)
    out = df_samples.copy()

    times = pd.to_numeric(out[time_col], errors="coerce").to_numpy(dtype=np.float64)
    starts = pd.to_numeric(df_t["t_start_s"], errors="coerce").to_numpy(dtype=np.float64)
    ends = pd.to_numeric(df_t["t_end_s"], errors="coerce").to_numpy(dtype=np.float64)

    idx = np.searchsorted(starts, times, side="right") - 1
    valid_idx = (idx >= 0) & (idx < len(df_t))
    idx_safe = np.clip(idx, 0, max(len(df_t) - 1, 0))

    active = np.zeros(len(out), dtype=bool)
    if len(df_t) > 0:
        active[valid_idx] = times[valid_idx] <= ends[idx_safe[valid_idx]]

    target_id = np.full(len(out), np.nan, dtype=np.float64)
    target_x = np.full(len(out), np.nan, dtype=np.float64)
    target_y = np.full(len(out), np.nan, dtype=np.float64)
    target_phase = np.full(len(out), None, dtype=object)

    if len(df_t) > 0:
        ids = pd.to_numeric(df_t["target_id"], errors="coerce").to_numpy(dtype=np.float64)
        xs = pd.to_numeric(df_t["x_px"], errors="coerce").to_numpy(dtype=np.float64)
        ys = pd.to_numeric(df_t["y_px"], errors="coerce").to_numpy(dtype=np.float64)
        phases = df_t["phase"].astype(str).tolist()

        active_pos = np.where(active)[0]
        if len(active_pos) > 0:
            active_idx = idx_safe[active_pos]
            target_id[active_pos] = ids[active_idx]
            target_x[active_pos] = xs[active_idx]
            target_y[active_pos] = ys[active_idx]
            target_phase[active_pos] = [phases[j] for j in active_idx]

    out["target_active"] = active.astype(int)
    out["target_id"] = pd.array(target_id, dtype="Int64")
    out["target_phase"] = pd.Series(target_phase, dtype="string")
    out["target_x"] = target_x
    out["target_y"] = target_y
    return out


def build_target_phase_series(df_targets: Optional[pd.DataFrame]) -> pd.Series:
    if df_targets is None or df_targets.empty:
        return pd.Series(dtype="string")
    df_t = ensure_targets_phase(df_targets)
    return df_t["phase"].astype("string")


def _ensure_roi_features(df_pupil: pd.DataFrame) -> pd.DataFrame:
    df = df_pupil.copy()
    if {"pupil_u", "pupil_v"}.issubset(df.columns):
        return df

    if {"eye_x0", "eye_y0", "eye_w", "eye_h", "pupil_x", "pupil_y"}.issubset(df.columns):
        eye_x0 = pd.to_numeric(df.get("eye_x0"), errors="coerce")
        eye_y0 = pd.to_numeric(df.get("eye_y0"), errors="coerce")
        eye_w = pd.to_numeric(df.get("eye_w"), errors="coerce")
        eye_h = pd.to_numeric(df.get("eye_h"), errors="coerce")
        pupil_x = pd.to_numeric(df.get("pupil_x"), errors="coerce")
        pupil_y = pd.to_numeric(df.get("pupil_y"), errors="coerce")

        with np.errstate(divide="ignore", invalid="ignore"):
            df["pupil_u"] = (pupil_x - eye_x0) / eye_w
            df["pupil_v"] = (pupil_y - eye_y0) / eye_h
        return df

    if {"pupil_x_norm", "pupil_y_norm"}.issubset(df.columns):
        df["pupil_u"] = pd.to_numeric(df.get("pupil_x_norm"), errors="coerce")
        df["pupil_v"] = pd.to_numeric(df.get("pupil_y_norm"), errors="coerce")
    return df


def build_blink_mask(t_capture_s: pd.Series, df_blinks: Optional[pd.DataFrame]) -> np.ndarray:
    times = pd.to_numeric(t_capture_s, errors="coerce").to_numpy(dtype=np.float64)
    mask = np.zeros(len(times), dtype=bool)
    if df_blinks is None or df_blinks.empty:
        return mask
    if "t_start_s" not in df_blinks.columns or "t_end_s" not in df_blinks.columns:
        return mask

    starts = pd.to_numeric(df_blinks["t_start_s"], errors="coerce").to_numpy(dtype=np.float64)
    ends = pd.to_numeric(df_blinks["t_end_s"], errors="coerce").to_numpy(dtype=np.float64)
    valid = np.isfinite(starts) & np.isfinite(ends)
    for t0, t1 in zip(starts[valid], ends[valid]):
        mask |= (times >= t0) & (times <= t1)
    return mask


def _rolling_median(series: pd.Series, window: int) -> pd.Series:
    win = max(int(window), 1)
    min_periods = max(1, min(win, (win // 2) + 1))
    return series.rolling(window=win, center=True, min_periods=min_periods).median()


def _robust_limit(values: np.ndarray, floor: float, z_thresh: float) -> float:
    finite = values[np.isfinite(values)]
    if len(finite) == 0:
        return float(floor)
    med = float(np.median(finite))
    mad = float(1.4826 * np.median(np.abs(finite - med)))
    return float(max(float(floor), med + float(z_thresh) * max(mad, 1e-6)))


def enrich_pupil_stability(
    df_pupil: pd.DataFrame,
    smooth_window: int = DEFAULT_PUPIL_SMOOTH_WINDOW,
    stability_threshold: float = DEFAULT_PUPIL_STABILITY_THRESHOLD,
    stability_z: float = DEFAULT_PUPIL_STABILITY_Z,
    velocity_floor: float = DEFAULT_PUPIL_VELOCITY_FLOOR,
) -> pd.DataFrame:
    df = _ensure_roi_features(df_pupil)
    out = add_geometry_feature_columns(df)

    u = pd.to_numeric(out.get("pupil_u"), errors="coerce")
    v = pd.to_numeric(out.get("pupil_v"), errors="coerce")
    t = pd.to_numeric(out.get("t_capture_s"), errors="coerce")

    u_smooth = _rolling_median(u, smooth_window)
    v_smooth = _rolling_median(v, smooth_window)

    residual = np.hypot(
        pd.to_numeric(u - u_smooth, errors="coerce").to_numpy(dtype=np.float64),
        pd.to_numeric(v - v_smooth, errors="coerce").to_numpy(dtype=np.float64),
    )

    dt = pd.to_numeric(t.diff(), errors="coerce").to_numpy(dtype=np.float64)
    du_smooth = pd.to_numeric(u_smooth.diff(), errors="coerce").to_numpy(dtype=np.float64)
    dv_smooth = pd.to_numeric(v_smooth.diff(), errors="coerce").to_numpy(dtype=np.float64)
    velocity = np.full(len(out), np.nan, dtype=np.float64)
    good_dt = np.isfinite(dt) & (dt > 1e-6)
    velocity[good_dt] = np.hypot(du_smooth[good_dt], dv_smooth[good_dt]) / dt[good_dt]

    residual_limit = _robust_limit(residual, floor=stability_threshold, z_thresh=stability_z)
    velocity_limit = _robust_limit(velocity, floor=velocity_floor, z_thresh=stability_z)

    finite_uv = np.isfinite(u.to_numpy(dtype=np.float64)) & np.isfinite(v.to_numpy(dtype=np.float64))
    residual_ok = np.isfinite(residual) & (residual <= residual_limit)
    velocity_ok = ~np.isfinite(velocity) | (velocity <= velocity_limit)
    stable_ok = finite_uv & residual_ok & velocity_ok

    out["pupil_u_smooth"] = pd.to_numeric(u_smooth, errors="coerce")
    out["pupil_v_smooth"] = pd.to_numeric(v_smooth, errors="coerce")
    out["pupil_residual_roi"] = residual
    out["pupil_velocity_roi_s"] = velocity
    out["pupil_stable_ok"] = stable_ok.astype(int)
    out["pupil_stability_residual_limit"] = float(residual_limit)
    out["pupil_stability_velocity_limit"] = float(velocity_limit)

    # Pupil-glint vector smoothing (only when glint was detected)
    if "pg_u" in out.columns and "pg_v" in out.columns:
        out["pg_u_smooth"] = _rolling_median(pd.to_numeric(out["pg_u"], errors="coerce"), smooth_window)
        out["pg_v_smooth"] = _rolling_median(pd.to_numeric(out["pg_v"], errors="coerce"), smooth_window)

    return out


def _feature_quality_mask(df: pd.DataFrame, feature_columns: Optional[list[str]]) -> np.ndarray:
    if not feature_columns:
        return np.ones(len(df), dtype=bool)
    feature_df = df.reindex(columns=feature_columns).apply(pd.to_numeric, errors="coerce")
    return feature_df.notna().all(axis=1).to_numpy()


def build_quality_table(
    df_pupil: pd.DataFrame,
    df_targets: Optional[pd.DataFrame] = None,
    df_blinks: Optional[pd.DataFrame] = None,
    min_conf: float = 0.30,
    smooth_window: int = DEFAULT_PUPIL_SMOOTH_WINDOW,
    stability_threshold: float = DEFAULT_PUPIL_STABILITY_THRESHOLD,
    stability_z: float = DEFAULT_PUPIL_STABILITY_Z,
    velocity_floor: float = DEFAULT_PUPIL_VELOCITY_FLOOR,
    feature_columns: Optional[list[str]] = None,
) -> pd.DataFrame:
    df = enrich_pupil_stability(
        df_pupil=_ensure_roi_features(df_pupil),
        smooth_window=smooth_window,
        stability_threshold=stability_threshold,
        stability_z=stability_z,
        velocity_floor=velocity_floor,
    )
    out = annotate_samples_with_targets(df, df_targets, time_col="t_capture_s")

    pupil_xy_ok = pd.to_numeric(out.get("pupil_x"), errors="coerce").notna() & pd.to_numeric(
        out.get("pupil_y"), errors="coerce"
    ).notna()
    raw_ok = pd.to_numeric(out.get("ok"), errors="coerce").fillna(0).astype(int) == 1
    pupil_ok = (raw_ok | pupil_xy_ok).to_numpy()
    conf = pd.to_numeric(out.get("conf"), errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)

    eye_w = pd.to_numeric(out.get("eye_w"), errors="coerce")
    eye_h = pd.to_numeric(out.get("eye_h"), errors="coerce")
    pupil_u = pd.to_numeric(out.get("pupil_u"), errors="coerce")
    pupil_v = pd.to_numeric(out.get("pupil_v"), errors="coerce")

    roi_geom_present = {"eye_w", "eye_h"}.issubset(out.columns)
    finite_uv = np.isfinite(pupil_u.to_numpy(dtype=np.float64)) & np.isfinite(pupil_v.to_numpy(dtype=np.float64))
    if roi_geom_present:
        roi_ok = (
            eye_w.fillna(0).to_numpy(dtype=np.float64) > 0
        ) & (
            eye_h.fillna(0).to_numpy(dtype=np.float64) > 0
        ) & finite_uv
    else:
        roi_ok = finite_uv
    conf_ok = conf >= float(min_conf)
    stable_ok = pd.to_numeric(out.get("pupil_stable_ok"), errors="coerce").fillna(0).astype(int).to_numpy() == 1
    feature_ok = _feature_quality_mask(out, feature_columns)
    blink = build_blink_mask(out["t_capture_s"], df_blinks)
    feature_columns = list(feature_columns or [])
    pupil_feature_names = {
        "pupil_x",
        "pupil_y",
        "pupil_x_norm",
        "pupil_y_norm",
        "pupil_u",
        "pupil_v",
        "pupil_u_smooth",
        "pupil_v_smooth",
    }
    uses_pupil_signal = bool(pupil_feature_names.intersection(feature_columns))
    base_quality_ok = feature_ok & ~blink
    if uses_pupil_signal:
        quality_ok = base_quality_ok & pupil_ok & roi_ok & conf_ok & stable_ok
    else:
        quality_ok = base_quality_ok

    reason = np.full(len(out), "ok", dtype=object)
    if uses_pupil_signal:
        reason[~pupil_ok] = "pupil_missing"
        reason[pupil_ok & ~roi_ok] = "roi_missing"
        reason[pupil_ok & roi_ok & ~conf_ok] = "low_conf"
        reason[pupil_ok & roi_ok & conf_ok & ~stable_ok] = "unstable_pupil"
        reason[pupil_ok & roi_ok & conf_ok & stable_ok & ~feature_ok] = "feature_missing"
        reason[pupil_ok & roi_ok & conf_ok & stable_ok & feature_ok & blink] = "blink"
    else:
        reason[~feature_ok] = "feature_missing"
        reason[feature_ok & blink] = "blink"

    out["pupil_ok"] = pupil_ok.astype(int)
    out["roi_ok"] = roi_ok.astype(int)
    out["conf_ok"] = conf_ok.astype(int)
    out["stable_ok"] = stable_ok.astype(int)
    out["feature_ok"] = feature_ok.astype(int)
    out["blink"] = blink.astype(int)
    out["quality_ok"] = quality_ok.astype(int)
    out["quality_reason"] = pd.Series(reason, dtype="string")
    return out


def summarize_quality_table(df_quality: pd.DataFrame) -> dict:
    n = int(len(df_quality))
    quality_ok = int(pd.to_numeric(df_quality.get("quality_ok"), errors="coerce").fillna(0).sum())
    reasons = (
        df_quality.get("quality_reason", pd.Series(dtype="string"))
        .astype("string")
        .fillna("unknown")
        .value_counts(dropna=False)
        .to_dict()
    )
    return {
        "n_frames": n,
        "n_quality_ok": quality_ok,
        "quality_ok_ratio": (quality_ok / n) if n else 0.0,
        "reason_counts": reasons,
    }


def summarize_capture_timing(
    df_frames: pd.DataFrame,
    microsaccade_min_fps: float = DEFAULT_MICROSACCADE_MIN_FPS,
) -> dict:
    n = int(len(df_frames))
    if n == 0:
        return {
            "n_frames": 0,
            "duration_s": 0.0,
            "dropped_est_sum": 0,
            "valid_intervals": 0,
            "measured_fps_mean": None,
            "measured_fps_median": None,
            "inter_frame_ms_mean": None,
            "inter_frame_ms_median": None,
            "inter_frame_ms_std": None,
            "inter_frame_ms_p95": None,
            "inter_frame_ms_p99": None,
            "valid_for_microsaccades": False,
            "microsaccade_min_fps": float(microsaccade_min_fps),
        }

    t = pd.to_numeric(df_frames.get("t_capture_s"), errors="coerce").dropna().to_numpy(dtype=np.float64)
    dropped_est_sum = int(pd.to_numeric(df_frames.get("dropped_est"), errors="coerce").fillna(0).sum())

    duration_s = 0.0
    if len(t) > 1:
        duration_s = float(t[-1] - t[0])

    dt = np.diff(t)
    dt = dt[np.isfinite(dt) & (dt > 1e-6)]

    if len(dt) == 0:
        return {
            "n_frames": n,
            "duration_s": duration_s,
            "dropped_est_sum": dropped_est_sum,
            "valid_intervals": 0,
            "measured_fps_mean": None,
            "measured_fps_median": None,
            "inter_frame_ms_mean": None,
            "inter_frame_ms_median": None,
            "inter_frame_ms_std": None,
            "inter_frame_ms_p95": None,
            "inter_frame_ms_p99": None,
            "valid_for_microsaccades": False,
            "microsaccade_min_fps": float(microsaccade_min_fps),
        }

    inter_frame_ms = dt * 1000.0
    measured_fps_mean = float(1.0 / np.mean(dt))
    measured_fps_median = float(1.0 / np.median(dt))
    return {
        "n_frames": n,
        "duration_s": duration_s,
        "dropped_est_sum": dropped_est_sum,
        "valid_intervals": int(len(dt)),
        "measured_fps_mean": measured_fps_mean,
        "measured_fps_median": measured_fps_median,
        "inter_frame_ms_mean": float(np.mean(inter_frame_ms)),
        "inter_frame_ms_median": float(np.median(inter_frame_ms)),
        "inter_frame_ms_std": float(np.std(inter_frame_ms)),
        "inter_frame_ms_p95": float(np.percentile(inter_frame_ms, 95)),
        "inter_frame_ms_p99": float(np.percentile(inter_frame_ms, 99)),
        "valid_for_microsaccades": bool(measured_fps_median >= float(microsaccade_min_fps)),
        "microsaccade_min_fps": float(microsaccade_min_fps),
    }


def read_optional_csv(path: str | Path) -> Optional[pd.DataFrame]:
    p = Path(path)
    if not p.exists():
        return None
    try:
        return pd.read_csv(p)
    except EmptyDataError:
        return pd.DataFrame()
