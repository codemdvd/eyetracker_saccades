from __future__ import annotations

import json
from pathlib import Path
from typing import Callable, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from eye_tracker.analysis import (
    DEFAULT_MICROSACCADE_MIN_FPS,
    VALIDATION_PHASE,
    annotate_samples_with_targets,
    build_quality_table,
    ensure_targets_phase,
    read_optional_csv,
    summarize_capture_timing,
    summarize_quality_table,
)


def _pick_coord_columns(df_pog: pd.DataFrame, prefer_display: bool) -> tuple[str, str]:
    if prefer_display and {"pog_x_display", "pog_y_display"}.issubset(df_pog.columns):
        return "pog_x_display", "pog_y_display"
    return "pog_x", "pog_y"


def _validation_frame_table(df_pog: pd.DataFrame, df_targets: pd.DataFrame, *, x_col: str, y_col: str) -> pd.DataFrame:
    if "target_phase" not in df_pog.columns or "target_x" not in df_pog.columns or "target_y" not in df_pog.columns:
        df = annotate_samples_with_targets(df_pog, df_targets, time_col="t_capture_s")
    else:
        df = df_pog.copy()

    ok = pd.to_numeric(df.get("ok"), errors="coerce").fillna(0).astype(int) == 1
    active = pd.to_numeric(df.get("target_active"), errors="coerce").fillna(0).astype(int) == 1
    phase = df.get("target_phase", pd.Series(dtype="string")).astype("string") == VALIDATION_PHASE
    finite = pd.to_numeric(df.get(x_col), errors="coerce").notna() & pd.to_numeric(
        df.get(y_col), errors="coerce"
    ).notna()
    val = df[ok & active & phase & finite].copy()
    if val.empty:
        val["err_px"] = pd.Series(dtype=np.float64)
        return val

    dx = pd.to_numeric(val[x_col], errors="coerce") - pd.to_numeric(val["target_x"], errors="coerce")
    dy = pd.to_numeric(val[y_col], errors="coerce") - pd.to_numeric(val["target_y"], errors="coerce")
    val["err_px"] = np.hypot(dx.to_numpy(dtype=np.float64), dy.to_numpy(dtype=np.float64))
    return val


def _validation_metrics(df_val: pd.DataFrame) -> dict:
    if df_val.empty:
        return {"n_samples": 0}
    err = pd.to_numeric(df_val["err_px"], errors="coerce").to_numpy(dtype=np.float64)
    return {
        "n_samples": int(len(err)),
        "mean_px": float(np.mean(err)),
        "median_px": float(np.median(err)),
        "p95_px": float(np.percentile(err, 95)),
        "rmse_px": float(np.sqrt(np.mean(err**2))),
    }


def _precision_metrics(df_val: pd.DataFrame, *, x_col: str, y_col: str) -> dict:
    if df_val.empty:
        return {"n_targets": 0}

    per_target = []
    for target_id, seg in df_val.groupby("target_id"):
        if len(seg) < 3:
            continue
        px = pd.to_numeric(seg[x_col], errors="coerce").to_numpy(dtype=np.float64)
        py = pd.to_numeric(seg[y_col], errors="coerce").to_numpy(dtype=np.float64)
        cx = float(np.median(px))
        cy = float(np.median(py))
        dist = np.hypot(px - cx, py - cy)
        per_target.append(
            {
                "target_id": int(target_id),
                "samples": int(len(seg)),
                "precision_rms_px": float(np.sqrt(np.mean(dist**2))),
                "precision_median_px": float(np.median(dist)),
            }
        )

    if not per_target:
        return {"n_targets": 0}

    df_prec = pd.DataFrame(per_target)
    return {
        "n_targets": int(len(df_prec)),
        "mean_rms_px": float(df_prec["precision_rms_px"].mean()),
        "median_rms_px": float(df_prec["precision_rms_px"].median()),
        "per_target": per_target,
    }


def _blink_metrics(df_blinks: Optional[pd.DataFrame], session_duration_s: float) -> dict:
    if df_blinks is None or df_blinks.empty:
        return {
            "count": 0,
            "rate_per_min": 0.0,
            "mean_duration_ms": 0.0,
            "median_duration_ms": 0.0,
        }

    duration_ms = pd.to_numeric(df_blinks.get("duration_ms"), errors="coerce").dropna().to_numpy(dtype=np.float64)
    count = int(len(duration_ms))
    duration_min = max(float(session_duration_s) / 60.0, 1e-6)
    return {
        "count": count,
        "rate_per_min": float(count / duration_min),
        "mean_duration_ms": float(np.mean(duration_ms)) if count else 0.0,
        "median_duration_ms": float(np.median(duration_ms)) if count else 0.0,
    }


def _event_metrics(df_events: Optional[pd.DataFrame]) -> dict:
    if df_events is None or df_events.empty or "type" not in df_events.columns:
        return {"fixations": 0, "saccades": 0, "microsaccades": 0}
    event_type = df_events["type"].astype(str)
    return {
        "fixations": int((event_type == "fixation").sum()),
        "saccades": int((event_type == "saccade").sum()),
        "microsaccades": int((event_type == "microsaccade").sum()),
    }


def _plot_validation_error(df_val: pd.DataFrame, out_path: Path, *, title: str) -> None:
    fig, ax = plt.subplots(figsize=(10, 4))
    if df_val.empty:
        ax.text(0.5, 0.5, "No validation samples", ha="center", va="center", transform=ax.transAxes)
    else:
        t = pd.to_numeric(df_val["t_capture_s"], errors="coerce").to_numpy(dtype=np.float64)
        err = pd.to_numeric(df_val["err_px"], errors="coerce").to_numpy(dtype=np.float64)
        ax.plot(t, err, ".", ms=3, color="#0b7285")
        ax.axhline(np.mean(err), color="#c92a2a", lw=1.5, label=f"mean {np.mean(err):.1f}px")
        ax.axhline(np.median(err), color="#2b8a3e", lw=1.5, label=f"median {np.median(err):.1f}px")
        ax.legend()
    ax.set_title(title)
    ax.set_xlabel("t_capture_s")
    ax.set_ylabel("error_px")
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def _plot_validation_trace(df_val: pd.DataFrame, df_targets: pd.DataFrame, out_path: Path, *, x_col: str, y_col: str, title: str) -> None:
    fig, ax = plt.subplots(figsize=(6, 6))
    if not df_targets.empty:
        calib = df_targets[df_targets["phase"] != VALIDATION_PHASE]
        val = df_targets[df_targets["phase"] == VALIDATION_PHASE]
        if not calib.empty:
            ax.scatter(calib["x_px"], calib["y_px"], s=50, c="#adb5bd", label="calib targets")
        if not val.empty:
            ax.scatter(val["x_px"], val["y_px"], s=70, c="#2b8a3e", marker="x", label="val targets")

    if not df_val.empty:
        ax.scatter(df_val[x_col], df_val[y_col], s=6, c="#c92a2a", alpha=0.55, label="PoG val samples")

    ax.set_title(title)
    ax.set_xlabel("screen_x_px")
    ax.set_ylabel("screen_y_px")
    ax.invert_yaxis()
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def _plot_quality(df_quality: pd.DataFrame, out_path: Path) -> None:
    fig, axes = plt.subplots(3, 1, figsize=(10, 6), sharex=True)
    t = pd.to_numeric(df_quality.get("t_capture_s"), errors="coerce").to_numpy(dtype=np.float64)
    conf = pd.to_numeric(df_quality.get("conf"), errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
    quality_ok = pd.to_numeric(df_quality.get("quality_ok"), errors="coerce").fillna(0).to_numpy(dtype=np.float64)
    blink = pd.to_numeric(df_quality.get("blink"), errors="coerce").fillna(0).to_numpy(dtype=np.float64)

    axes[0].plot(t, conf, color="#1c7ed6", lw=1)
    axes[0].set_ylabel("conf")
    axes[0].set_title("Quality Overview")

    axes[1].step(t, quality_ok, where="post", color="#2b8a3e")
    axes[1].set_ylabel("quality_ok")
    axes[1].set_ylim(-0.1, 1.1)

    axes[2].step(t, blink, where="post", color="#c92a2a")
    axes[2].set_ylabel("blink")
    axes[2].set_ylim(-0.1, 1.1)
    axes[2].set_xlabel("t_capture_s")

    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def _screen_geometry(df_targets: pd.DataFrame) -> tuple[int, int]:
    if df_targets.empty:
        return 1, 1
    screen_w = int(pd.to_numeric(df_targets["screen_w"], errors="coerce").dropna().iloc[0])
    screen_h = int(pd.to_numeric(df_targets["screen_h"], errors="coerce").dropna().iloc[0])
    return max(screen_w, 1), max(screen_h, 1)


def _valid_pog_samples(df_pog: pd.DataFrame, *, x_col: str, y_col: str) -> pd.DataFrame:
    ok = pd.to_numeric(df_pog.get("ok"), errors="coerce").fillna(0).astype(int) == 1
    finite = pd.to_numeric(df_pog.get(x_col), errors="coerce").notna() & pd.to_numeric(
        df_pog.get(y_col), errors="coerce"
    ).notna()
    return df_pog.loc[ok & finite].copy()


def _heatmap_metrics(df_pog: pd.DataFrame, screen_w: int, screen_h: int, *, x_col: str, y_col: str) -> dict:
    valid = _valid_pog_samples(df_pog, x_col=x_col, y_col=y_col)
    if valid.empty:
        return {
            "n_samples": 0,
            "n_in_bounds": 0,
            "in_bounds_ratio": 0.0,
            "x_min": None,
            "x_max": None,
            "y_min": None,
            "y_max": None,
        }

    x = pd.to_numeric(valid[x_col], errors="coerce").to_numpy(dtype=np.float64)
    y = pd.to_numeric(valid[y_col], errors="coerce").to_numpy(dtype=np.float64)
    in_bounds = (x >= 0.0) & (x <= float(screen_w)) & (y >= 0.0) & (y <= float(screen_h))

    return {
        "n_samples": int(len(valid)),
        "n_in_bounds": int(in_bounds.sum()),
        "in_bounds_ratio": float(in_bounds.mean()) if len(in_bounds) else 0.0,
        "x_min": float(np.min(x)),
        "x_max": float(np.max(x)),
        "y_min": float(np.min(y)),
        "y_max": float(np.max(y)),
    }


def _plot_pog_heatmap(df_pog: pd.DataFrame, df_targets: pd.DataFrame, out_path: Path, *, x_col: str, y_col: str, title: str) -> None:
    screen_w, screen_h = _screen_geometry(df_targets)
    valid = _valid_pog_samples(df_pog, x_col=x_col, y_col=y_col)

    fig, ax = plt.subplots(figsize=(8, 5))
    if valid.empty:
        ax.text(0.5, 0.5, "No valid PoG samples", ha="center", va="center", transform=ax.transAxes)
    else:
        x = pd.to_numeric(valid[x_col], errors="coerce").to_numpy(dtype=np.float64)
        y = pd.to_numeric(valid[y_col], errors="coerce").to_numpy(dtype=np.float64)
        in_bounds = (x >= 0.0) & (x <= float(screen_w)) & (y >= 0.0) & (y <= float(screen_h))
        x_plot = x[in_bounds]
        y_plot = y[in_bounds]

        if len(x_plot) == 0:
            ax.text(0.5, 0.5, "No in-bounds PoG samples", ha="center", va="center", transform=ax.transAxes)
        else:
            bins_x = min(96, max(24, screen_w // 32))
            bins_y = min(64, max(18, screen_h // 32))
            hist, _, _ = np.histogram2d(
                x_plot,
                y_plot,
                bins=[bins_x, bins_y],
                range=[[0.0, float(screen_w)], [0.0, float(screen_h)]],
            )
            heat = np.log1p(hist.T)
            img = ax.imshow(
                heat,
                extent=[0.0, float(screen_w), float(screen_h), 0.0],
                cmap="inferno",
                aspect="auto",
                interpolation="bicubic",
            )
            fig.colorbar(img, ax=ax, fraction=0.046, pad=0.04, label="log(1 + samples/bin)")

    if not df_targets.empty:
        calib = df_targets[df_targets["phase"] != VALIDATION_PHASE]
        val = df_targets[df_targets["phase"] == VALIDATION_PHASE]
        if not calib.empty:
            ax.scatter(calib["x_px"], calib["y_px"], s=24, c="#74c0fc", marker="o", alpha=0.7, label="calib")
        if not val.empty:
            ax.scatter(val["x_px"], val["y_px"], s=42, c="#51cf66", marker="x", label="val")

    ax.set_xlim(0.0, float(screen_w))
    ax.set_ylim(float(screen_h), 0.0)
    ax.set_title(title)
    ax.set_xlabel("screen_x_px")
    ax.set_ylabel("screen_y_px")
    if not df_targets.empty:
        ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def generate_session_report(
    session_dir: str | Path,
    min_conf: float = 0.30,
    microsaccade_min_fps: float = DEFAULT_MICROSACCADE_MIN_FPS,
    log: Optional[Callable[[str], None]] = None,
) -> Path:
    session_dir = Path(session_dir)
    targets_path = session_dir / "targets.csv"
    pupil_path = session_dir / "pupil.csv"
    pog_path = session_dir / "pog.csv"
    frames_path = session_dir / "frames.csv"
    quality_path = session_dir / "quality.csv"
    blinks_path = session_dir / "events_blinks.csv"
    events_path = session_dir / "events_gaze.csv"

    if not targets_path.exists():
        raise FileNotFoundError(targets_path)
    if not pupil_path.exists():
        raise FileNotFoundError(pupil_path)
    if not pog_path.exists():
        raise FileNotFoundError(pog_path)

    def _log(msg: str) -> None:
        if log:
            log(msg)

    df_targets = ensure_targets_phase(pd.read_csv(targets_path))
    df_pupil = pd.read_csv(pupil_path)
    df_pog = pd.read_csv(pog_path)
    df_frames = pd.read_csv(frames_path) if frames_path.exists() else pd.DataFrame()
    df_blinks = read_optional_csv(blinks_path)
    df_events = read_optional_csv(events_path)

    if quality_path.exists():
        df_quality = pd.read_csv(quality_path)
    else:
        df_quality = build_quality_table(
            df_pupil=df_pupil,
            df_targets=df_targets,
            df_blinks=df_blinks,
            min_conf=min_conf,
        )
        df_quality.to_csv(quality_path, index=False)

    raw_x_col, raw_y_col = ("pog_x", "pog_y")
    display_x_col, display_y_col = _pick_coord_columns(df_pog, prefer_display=True)
    df_val = _validation_frame_table(df_pog, df_targets, x_col=raw_x_col, y_col=raw_y_col)
    df_val_display = _validation_frame_table(df_pog, df_targets, x_col=display_x_col, y_col=display_y_col)
    quality_summary = summarize_quality_table(df_quality)
    capture_summary = summarize_capture_timing(df_frames, microsaccade_min_fps=microsaccade_min_fps)
    screen_w, screen_h = _screen_geometry(df_targets)

    session_duration_s = 0.0
    if not df_pog.empty:
        t = pd.to_numeric(df_pog["t_capture_s"], errors="coerce").dropna().to_numpy(dtype=np.float64)
        if len(t) > 1:
            session_duration_s = float(t[-1] - t[0])

    calibration_summary: dict = {}
    calibration_json_path = session_dir / "calibration.json"
    if calibration_json_path.exists():
        try:
            cal = json.loads(calibration_json_path.read_text(encoding="utf-8"))
            fm = cal.get("fit_metrics", {})
            vm = cal.get("validation_metrics", {})
            ms = cal.get("model_selection", {})
            s = cal.get("settings", {})
            calibration_summary = {
                "model_type": s.get("model_type"),
                "degree": s.get("degree"),
                "feature_set": s.get("feature_set"),
                "alpha": s.get("alpha"),
                "selected_eye": cal.get("selected_eye"),
                "fit_targets": fm.get("targets_used"),
                "fit_mean_px": fm.get("fit_error_mean_px"),
                "fit_median_px": fm.get("fit_error_median_px"),
                "val_mean_px": vm.get("validation_error_mean_px"),
                "val_median_px": vm.get("validation_error_median_px"),
                "val_p95_px": vm.get("validation_error_p95_px"),
                "val_n_samples": vm.get("n_validation_samples"),
                "auto_selection_score": ms.get("selected_score"),
                "auto_selection_feature_set": ms.get("selected_feature_set"),
            }
        except Exception:
            pass

    report = {
        "session_dir": str(session_dir),
        "settings": {
            "min_conf": float(min_conf),
            "microsaccade_min_fps": float(microsaccade_min_fps),
        },
        "capture": capture_summary,
        "quality": quality_summary,
        "validation_error_px": _validation_metrics(df_val),
        "validation_error_display_px": _validation_metrics(df_val_display),
        "precision_px": _precision_metrics(df_val, x_col=raw_x_col, y_col=raw_y_col),
        "precision_display_px": _precision_metrics(df_val_display, x_col=display_x_col, y_col=display_y_col),
        "heatmap_raw": _heatmap_metrics(df_pog, screen_w, screen_h, x_col=raw_x_col, y_col=raw_y_col),
        "heatmap": _heatmap_metrics(df_pog, screen_w, screen_h, x_col=display_x_col, y_col=display_y_col),
        "blinks": _blink_metrics(df_blinks, session_duration_s),
        "gaze_events": _event_metrics(df_events),
        "display": {
            "x_col": display_x_col,
            "y_col": display_y_col,
            "uses_smoothed_pog": bool(display_x_col != raw_x_col or display_y_col != raw_y_col),
        },
        "calibration": calibration_summary,
        "readiness": {
            "valid_for_microsaccades": bool(capture_summary["valid_for_microsaccades"]),
        },
    }

    report_dir = session_dir / "report"
    report_dir.mkdir(parents=True, exist_ok=True)
    json_path = report_dir / "session_report.json"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    _plot_validation_error(df_val, report_dir / "validation_error.png", title="Validation Error Over Time (Raw)")
    _plot_validation_trace(
        df_val,
        df_targets,
        report_dir / "validation_trace.png",
        x_col=raw_x_col,
        y_col=raw_y_col,
        title="Validation PoG Trace (Raw)",
    )
    _plot_quality(df_quality, report_dir / "quality_overview.png")
    _plot_pog_heatmap(
        df_pog,
        df_targets,
        report_dir / "pog_heatmap.png",
        x_col=display_x_col,
        y_col=display_y_col,
        title="PoG Heatmap (Display)",
    )
    if display_x_col != raw_x_col or display_y_col != raw_y_col:
        _plot_validation_error(
            df_val_display,
            report_dir / "validation_error_display.png",
            title="Validation Error Over Time (Display-Smoothed)",
        )
        _plot_validation_trace(
            df_val_display,
            df_targets,
            report_dir / "validation_trace_display.png",
            x_col=display_x_col,
            y_col=display_y_col,
            title="Validation PoG Trace (Display-Smoothed)",
        )
        _plot_pog_heatmap(
            df_pog,
            df_targets,
            report_dir / "pog_heatmap_raw.png",
            x_col=raw_x_col,
            y_col=raw_y_col,
            title="PoG Heatmap (Raw)",
        )

    _log(
        "[Report] fps_median="
        f"{capture_summary['measured_fps_median'] if capture_summary['measured_fps_median'] is not None else float('nan'):.2f} | "
        "raw_val_mean="
        f"{report['validation_error_px'].get('mean_px', float('nan')):.2f}px | "
        "disp_val_mean="
        f"{report['validation_error_display_px'].get('mean_px', float('nan')):.2f}px | "
        f"quality_ok={quality_summary['n_quality_ok']}/{quality_summary['n_frames']} | "
        f"heatmap_in_bounds={report['heatmap']['n_in_bounds']}/{report['heatmap']['n_samples']}"
    )
    _log(f"[Report] Wrote {json_path}")
    return json_path
