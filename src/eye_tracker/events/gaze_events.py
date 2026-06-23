from __future__ import annotations

import json
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

from eye_tracker.analysis import build_quality_table, ensure_targets_phase, read_optional_csv


def _contiguous_runs(mask: np.ndarray) -> list[tuple[int, int]]:
    runs: list[tuple[int, int]] = []
    start = None
    for i, flag in enumerate(mask):
        if flag and start is None:
            start = i
        elif not flag and start is not None:
            runs.append((start, i - 1))
            start = None
    if start is not None:
        runs.append((start, len(mask) - 1))
    return runs


def _rolling_median(arr: np.ndarray, window: int) -> np.ndarray:
    if window <= 1:
        return arr.copy()
    return pd.Series(arr).rolling(window=window, center=True, min_periods=1).median().to_numpy()


def _velocity_series(x: np.ndarray, y: np.ndarray, t: np.ndarray) -> np.ndarray:
    vel = np.full(len(x), np.nan, dtype=np.float64)
    if len(x) < 2:
        return vel
    dx = np.diff(x)
    dy = np.diff(y)
    dt = np.diff(t)
    good = dt > 1e-6
    speed = np.full(len(dt), np.nan, dtype=np.float64)
    speed[good] = np.hypot(dx[good], dy[good]) / dt[good]
    vel[1:] = speed
    return vel


def _safe_nanmax(values: np.ndarray) -> float:
    finite = values[np.isfinite(values)]
    if len(finite) == 0:
        return float("nan")
    return float(np.max(finite))


def _split_by_time_gap(t: np.ndarray, max_gap_s: float = 1.0) -> list[np.ndarray]:
    """Return index arrays splitting t into sub-runs wherever dt > max_gap_s."""
    if len(t) == 0:
        return []
    dt = np.diff(t)
    boundaries = np.where(dt > max_gap_s)[0] + 1
    return np.split(np.arange(len(t)), boundaries)


def _segment_pog_events(
    df_pog: pd.DataFrame,
    velocity_threshold_px_s: float,
    min_fixation_ms: float,
    min_saccade_ms: float,
    smooth_window: int = 5,
    min_saccade_amplitude_px: float = 0.0,
    max_gap_s: float = 1.0,
) -> list[dict]:
    valid = (
        (pd.to_numeric(df_pog.get("ok"), errors="coerce").fillna(0).astype(int) == 1)
        & pd.to_numeric(df_pog.get("pog_x"), errors="coerce").notna()
        & pd.to_numeric(df_pog.get("pog_y"), errors="coerce").notna()
    ).to_numpy()

    x_all = pd.to_numeric(df_pog.get("pog_x"), errors="coerce").to_numpy(dtype=np.float64)
    y_all = pd.to_numeric(df_pog.get("pog_y"), errors="coerce").to_numpy(dtype=np.float64)
    t_all = pd.to_numeric(df_pog.get("t_capture_s"), errors="coerce").to_numpy(dtype=np.float64)

    valid_idx = np.where(valid)[0]
    if len(valid_idx) < 2:
        return []

    x_v = x_all[valid_idx]
    y_v = y_all[valid_idx]
    t_v = t_all[valid_idx]

    events: list[dict] = []
    for sub_idx in _split_by_time_gap(t_v, max_gap_s=max_gap_s):
        if len(sub_idx) < 2:
            continue
        x = x_v[sub_idx]
        y = y_v[sub_idx]
        t = t_v[sub_idx]

        x_sm = _rolling_median(x, smooth_window)
        y_sm = _rolling_median(y, smooth_window)
        vel = _velocity_series(x_sm, y_sm, t)
        is_saccade = np.nan_to_num(vel, nan=0.0) >= float(velocity_threshold_px_s)
        is_saccade[0] = False
        is_fixation = ~is_saccade

        for local_start, local_end in _contiguous_runs(is_fixation):
            duration_ms = (t[local_end] - t[local_start]) * 1000.0
            if duration_ms < float(min_fixation_ms):
                continue
            centroid_x = float(np.median(x[local_start : local_end + 1]))
            centroid_y = float(np.median(y[local_start : local_end + 1]))
            dispersion = np.hypot(
                x[local_start : local_end + 1] - centroid_x,
                y[local_start : local_end + 1] - centroid_y,
            )
            events.append(
                {
                    "type": "fixation",
                    "source": "pog",
                    "t_start_s": float(t[local_start]),
                    "t_end_s": float(t[local_end]),
                    "duration_ms": float(duration_ms),
                    "start_x": float(x[local_start]),
                    "start_y": float(y[local_start]),
                    "end_x": float(x[local_end]),
                    "end_y": float(y[local_end]),
                    "centroid_x": centroid_x,
                    "centroid_y": centroid_y,
                    "amplitude_px": float(np.hypot(x[local_end] - x[local_start], y[local_end] - y[local_start])),
                    "peak_velocity": _safe_nanmax(vel[local_start : local_end + 1]),
                    "dispersion_rms_px": float(np.sqrt(np.mean(dispersion**2))) if len(dispersion) else np.nan,
                    "amplitude_roi": np.nan,
                }
            )

        for local_start, local_end in _contiguous_runs(is_saccade):
            duration_ms = (t[local_end] - t[local_start]) * 1000.0
            if duration_ms < float(min_saccade_ms):
                continue
            amplitude_px = float(np.hypot(x[local_end] - x[local_start], y[local_end] - y[local_start]))
            if min_saccade_amplitude_px > 0 and amplitude_px < float(min_saccade_amplitude_px):
                continue
            events.append(
                {
                    "type": "saccade",
                    "source": "pog",
                    "t_start_s": float(t[local_start]),
                    "t_end_s": float(t[local_end]),
                    "duration_ms": float(duration_ms),
                    "start_x": float(x[local_start]),
                    "start_y": float(y[local_start]),
                    "end_x": float(x[local_end]),
                    "end_y": float(y[local_end]),
                    "centroid_x": np.nan,
                    "centroid_y": np.nan,
                    "amplitude_px": amplitude_px,
                    "peak_velocity": _safe_nanmax(vel[local_start : local_end + 1]),
                    "dispersion_rms_px": np.nan,
                    "amplitude_roi": np.nan,
                }
            )

    return events


def _savgol_velocity(
    u: np.ndarray, v: np.ndarray, t: np.ndarray, smooth_window_ms: float
) -> tuple[np.ndarray, np.ndarray]:
    """Velocity via Savitzky-Golay derivative at full temporal resolution.

    Fits a degree-2 polynomial to a sliding window and returns its first
    derivative (= velocity) at each sample. Preserves the original timestamps
    so microsaccade timing is at the native recording fps, while suppressing
    high-frequency estimation noise.
    """
    n = len(u)
    if n < 5:
        return np.full(n, np.nan, dtype=np.float64), np.full(n, np.nan, dtype=np.float64)

    dt_med = float(np.median(np.diff(t))) if n > 1 else 1.0 / 215.0
    if dt_med <= 0:
        dt_med = 1.0 / 215.0

    win = int(round(smooth_window_ms / 1000.0 / dt_med))
    win = win | 1  # force odd
    win = max(win, 5)
    win = min(win, n if n % 2 == 1 else n - 1)
    polyorder = min(2, win - 1)

    vx = savgol_filter(u, window_length=win, polyorder=polyorder, deriv=1, delta=dt_med)
    vy = savgol_filter(v, window_length=win, polyorder=polyorder, deriv=1, delta=dt_med)
    return vx.astype(np.float64), vy.astype(np.float64)


def _segment_microsaccades(
    df_quality: pd.DataFrame,
    velocity_lambda: float,
    min_duration_ms: float,
    max_amplitude_roi: float,
    max_gap_s: float = 1.0,
    smooth_window_ms: float = 40.0,
    max_duration_ms: float = 100.0,
) -> list[dict]:
    valid = (
        (pd.to_numeric(df_quality.get("quality_ok"), errors="coerce").fillna(0).astype(int) == 1)
        & pd.to_numeric(df_quality.get("pupil_u"), errors="coerce").notna()
        & pd.to_numeric(df_quality.get("pupil_v"), errors="coerce").notna()
    ).to_numpy()
    u_all = pd.to_numeric(df_quality.get("pupil_u"), errors="coerce").to_numpy(dtype=np.float64)
    v_all = pd.to_numeric(df_quality.get("pupil_v"), errors="coerce").to_numpy(dtype=np.float64)
    t_all = pd.to_numeric(df_quality.get("t_capture_s"), errors="coerce").to_numpy(dtype=np.float64)

    valid_idx = np.where(valid)[0]
    if len(valid_idx) < 5:
        return []

    u_v = u_all[valid_idx]
    v_v = v_all[valid_idx]
    t_v = t_all[valid_idx]

    events: list[dict] = []
    for sub_idx in _split_by_time_gap(t_v, max_gap_s=max_gap_s):
        if len(sub_idx) < 5:
            continue
        u = u_v[sub_idx]
        v = v_v[sub_idx]
        t = t_v[sub_idx]

        vx, vy = _savgol_velocity(u, v, t, smooth_window_ms)

        sig_x = 1.4826 * np.nanmedian(np.abs(vx - np.nanmedian(vx)))
        sig_y = 1.4826 * np.nanmedian(np.abs(vy - np.nanmedian(vy)))
        sig_x = float(max(sig_x, 1e-6))
        sig_y = float(max(sig_y, 1e-6))

        criterion = (vx / (velocity_lambda * sig_x)) ** 2 + (vy / (velocity_lambda * sig_y)) ** 2
        supra = np.nan_to_num(criterion, nan=0.0) > 1.0

        roi_speed = np.hypot(vx, vy)

        for local_start, local_end in _contiguous_runs(supra):
            duration_ms = (t[local_end] - t[local_start]) * 1000.0
            if duration_ms < float(min_duration_ms):
                continue
            if duration_ms > float(max_duration_ms):
                continue
            amp_roi = float(np.hypot(u[local_end] - u[local_start], v[local_end] - v[local_start]))
            if amp_roi > float(max_amplitude_roi):
                continue
            peak = _safe_nanmax(roi_speed[local_start : local_end + 1])
            events.append(
                {
                    "type": "microsaccade",
                    "source": "pupil_uv",
                    "t_start_s": float(t[local_start]),
                    "t_end_s": float(t[local_end]),
                    "duration_ms": float(duration_ms),
                    "start_x": float(u[local_start]),
                    "start_y": float(v[local_start]),
                    "end_x": float(u[local_end]),
                    "end_y": float(v[local_end]),
                    "centroid_x": np.nan,
                    "centroid_y": np.nan,
                    "amplitude_px": np.nan,
                    "peak_velocity": peak,
                    "dispersion_rms_px": np.nan,
                    "amplitude_roi": amp_roi,
                }
            )

    return events


def extract_gaze_events(
    session_dir: str | Path,
    velocity_threshold_px_s: float = 5000.0,
    min_fixation_ms: float = 200.0,
    min_saccade_ms: float = 10.0,
    pog_smooth_window: int = 21,
    min_saccade_amplitude_px: float = 150.0,
    microsaccade_lambda: float = 5.0,
    microsaccade_min_duration_ms: float = 8.0,
    microsaccade_max_duration_ms: float = 100.0,
    microsaccade_max_amplitude_roi: float = 0.08,
    microsaccade_smooth_window_ms: float = 40.0,
    min_conf: float = 0.30,
    log: Optional[Callable[[str], None]] = None,
) -> Path:
    session_dir = Path(session_dir)
    pog_path = session_dir / "pog.csv"
    pupil_path = session_dir / "pupil.csv"
    targets_path = session_dir / "targets.csv"
    blinks_path = session_dir / "events_blinks.csv"
    quality_path = session_dir / "quality.csv"

    if not pog_path.exists():
        raise FileNotFoundError(pog_path)
    if not pupil_path.exists():
        raise FileNotFoundError(pupil_path)
    if not targets_path.exists():
        raise FileNotFoundError(targets_path)

    def _log(msg: str) -> None:
        if log:
            log(msg)

    df_pog = pd.read_csv(pog_path)
    df_pupil = pd.read_csv(pupil_path)
    df_targets = ensure_targets_phase(pd.read_csv(targets_path))

    if quality_path.exists():
        df_quality = pd.read_csv(quality_path)
    else:
        df_blinks = read_optional_csv(blinks_path)
        df_quality = build_quality_table(
            df_pupil=df_pupil,
            df_targets=df_targets,
            df_blinks=df_blinks,
            min_conf=min_conf,
        )
        df_quality.to_csv(quality_path, index=False)

    events = _segment_pog_events(
        df_pog=df_pog,
        velocity_threshold_px_s=velocity_threshold_px_s,
        min_fixation_ms=min_fixation_ms,
        min_saccade_ms=min_saccade_ms,
        smooth_window=pog_smooth_window,
        min_saccade_amplitude_px=min_saccade_amplitude_px,
    )
    events.extend(
        _segment_microsaccades(
            df_quality=df_quality,
            velocity_lambda=microsaccade_lambda,
            min_duration_ms=microsaccade_min_duration_ms,
            max_duration_ms=microsaccade_max_duration_ms,
            max_amplitude_roi=microsaccade_max_amplitude_roi,
            smooth_window_ms=microsaccade_smooth_window_ms,
        )
    )

    if events:
        df_events = pd.DataFrame(events).sort_values(["t_start_s", "type"]).reset_index(drop=True)
    else:
        df_events = pd.DataFrame(
            columns=[
                "type",
                "source",
                "t_start_s",
                "t_end_s",
                "duration_ms",
                "start_x",
                "start_y",
                "end_x",
                "end_y",
                "centroid_x",
                "centroid_y",
                "amplitude_px",
                "peak_velocity",
                "dispersion_rms_px",
                "amplitude_roi",
            ]
        )
    out_csv = session_dir / "events_gaze.csv"
    df_events.to_csv(out_csv, index=False)

    summary = {
        "n_fixations": int((df_events["type"] == "fixation").sum()) if not df_events.empty else 0,
        "n_saccades": int((df_events["type"] == "saccade").sum()) if not df_events.empty else 0,
        "n_microsaccades": int((df_events["type"] == "microsaccade").sum()) if not df_events.empty else 0,
        "settings": {
            "velocity_threshold_px_s": float(velocity_threshold_px_s),
            "min_fixation_ms": float(min_fixation_ms),
            "min_saccade_ms": float(min_saccade_ms),
            "pog_smooth_window": int(pog_smooth_window),
            "min_saccade_amplitude_px": float(min_saccade_amplitude_px),
            "microsaccade_lambda": float(microsaccade_lambda),
            "microsaccade_min_duration_ms": float(microsaccade_min_duration_ms),
            "microsaccade_max_amplitude_roi": float(microsaccade_max_amplitude_roi),
            "min_conf": float(min_conf),
        },
    }
    (session_dir / "events_gaze_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    _log(
        "[Events] "
        f"fixations={summary['n_fixations']} | "
        f"saccades={summary['n_saccades']} | "
        f"microsaccades={summary['n_microsaccades']}"
    )
    _log(f"[Events] Wrote {out_csv.name} and events_gaze_summary.json")
    return out_csv
