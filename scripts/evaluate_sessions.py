from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd

from eye_tracker.reports import generate_session_report


def _find_session_dirs(root: Path) -> list[Path]:
    return sorted([p for p in root.iterdir() if p.is_dir() and (p / "frames.csv").exists()])


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _maybe_generate_report(
    session_dir: Path,
    *,
    min_conf: float,
    microsaccade_min_fps: float,
    regenerate_existing: bool,
    log: bool,
) -> Path | None:
    report_path = session_dir / "report" / "session_report.json"
    if report_path.exists() and not regenerate_existing:
        try:
            report_payload = _read_json(report_path)
            if "capture" in report_payload and "readiness" in report_payload:
                return report_path
        except Exception:
            pass

    required = ["targets.csv", "pupil.csv", "pog.csv"]
    if not all((session_dir / name).exists() for name in required):
        return report_path if report_path.exists() else None

    if log:
        print(f"[Eval] Generating report for {session_dir.name}")
    return generate_session_report(
        session_dir=session_dir,
        min_conf=min_conf,
        microsaccade_min_fps=microsaccade_min_fps,
        log=print if log else None,
    )


def _session_row(session_dir: Path) -> dict[str, Any]:
    metadata_path = session_dir / "metadata.json"
    report_path = session_dir / "report" / "session_report.json"
    calibration_path = session_dir / "calibration.json"

    metadata = _read_json(metadata_path) if metadata_path.exists() else {}
    report = _read_json(report_path) if report_path.exists() else {}
    calibration = _read_json(calibration_path) if calibration_path.exists() else {}

    capture = report.get("capture") or metadata.get("capture") or {}
    quality = report.get("quality") or calibration.get("quality") or {}
    val = report.get("validation_error_px") or calibration.get("validation_metrics") or {}
    val_display = report.get("validation_error_display_px") or {}
    precision = report.get("precision_px") or {}
    precision_display = report.get("precision_display_px") or {}
    heatmap = report.get("heatmap") or {}
    heatmap_raw = report.get("heatmap_raw") or {}
    blinks = report.get("blinks") or {}
    gaze_events = report.get("gaze_events") or {}
    readiness = report.get("readiness") or {}

    return {
        "session": session_dir.name,
        "created_at_local": metadata.get("created_at_local"),
        "requested_fps": metadata.get("requested_fps"),
        "reported_fps": metadata.get("reported_fps"),
        "measured_fps_mean": capture.get("measured_fps_mean"),
        "measured_fps_median": capture.get("measured_fps_median"),
        "inter_frame_ms_median": capture.get("inter_frame_ms_median"),
        "duration_s": capture.get("duration_s"),
        "dropped_est_sum": capture.get("dropped_est_sum"),
        "valid_for_microsaccades": readiness.get(
            "valid_for_microsaccades",
            capture.get("valid_for_microsaccades"),
        ),
        "quality_ok_ratio": quality.get("quality_ok_ratio"),
        "quality_ok_frames": quality.get("n_quality_ok"),
        "n_frames": quality.get("n_frames") or capture.get("n_frames"),
        "validation_samples": val.get("n_samples", val.get("n_validation_samples")),
        "validation_mean_px": val.get("mean_px", val.get("validation_error_mean_px")),
        "validation_median_px": val.get("median_px", val.get("validation_error_median_px")),
        "validation_p95_px": val.get("p95_px", val.get("validation_error_p95_px")),
        "display_validation_mean_px": val_display.get("mean_px", val_display.get("validation_error_mean_px")),
        "display_validation_median_px": val_display.get("median_px", val_display.get("validation_error_median_px")),
        "display_validation_p95_px": val_display.get("p95_px", val_display.get("validation_error_p95_px")),
        "precision_rms_mean_px": precision.get("mean_rms_px"),
        "precision_rms_median_px": precision.get("median_rms_px"),
        "display_precision_rms_mean_px": precision_display.get("mean_rms_px"),
        "display_precision_rms_median_px": precision_display.get("median_rms_px"),
        "heatmap_in_bounds_ratio": heatmap.get("in_bounds_ratio"),
        "heatmap_raw_in_bounds_ratio": heatmap_raw.get("in_bounds_ratio"),
        "blink_count": blinks.get("count"),
        "fixation_count": gaze_events.get("fixations"),
        "saccade_count": gaze_events.get("saccades"),
        "microsaccade_count": gaze_events.get("microsaccades"),
        "selected_eye": calibration.get("selected_eye"),
    }


def _aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {"n_sessions": 0}

    df = pd.DataFrame(rows)
    numeric_cols = [
        "requested_fps",
        "reported_fps",
        "measured_fps_mean",
        "measured_fps_median",
        "quality_ok_ratio",
        "validation_mean_px",
        "validation_median_px",
        "validation_p95_px",
        "display_validation_mean_px",
        "precision_rms_mean_px",
        "display_precision_rms_mean_px",
        "heatmap_in_bounds_ratio",
    ]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    valid_micro = pd.to_numeric(df.get("valid_for_microsaccades"), errors="coerce").fillna(0).astype(int)
    return {
        "n_sessions": int(len(df)),
        "sessions_valid_for_microsaccades": int(valid_micro.sum()),
        "measured_fps_median_median": float(df["measured_fps_median"].median()) if df["measured_fps_median"].notna().any() else None,
        "validation_mean_px_median": float(df["validation_mean_px"].median()) if df["validation_mean_px"].notna().any() else None,
        "display_validation_mean_px_median": float(df["display_validation_mean_px"].median()) if df["display_validation_mean_px"].notna().any() else None,
        "precision_rms_mean_px_median": float(df["precision_rms_mean_px"].median()) if df["precision_rms_mean_px"].notna().any() else None,
        "display_precision_rms_mean_px_median": float(df["display_precision_rms_mean_px"].median()) if df["display_precision_rms_mean_px"].notna().any() else None,
        "quality_ok_ratio_median": float(df["quality_ok_ratio"].median()) if df["quality_ok_ratio"].notna().any() else None,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Batch-evaluate all recorded sessions.")
    ap.add_argument("--root", default="scripts/sessions")
    ap.add_argument("--out-dir", default="")
    ap.add_argument("--min-conf", type=float, default=0.30)
    ap.add_argument("--microsaccade-min-fps", type=float, default=90.0)
    ap.add_argument("--regenerate-existing", action="store_true")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    root = Path(args.root)
    out_dir = Path(args.out_dir) if args.out_dir else (root / "_summary")
    out_dir.mkdir(parents=True, exist_ok=True)

    session_dirs = _find_session_dirs(root)
    rows: list[dict[str, Any]] = []

    for session_dir in session_dirs:
        _maybe_generate_report(
            session_dir,
            min_conf=args.min_conf,
            microsaccade_min_fps=args.microsaccade_min_fps,
            regenerate_existing=args.regenerate_existing,
            log=not args.quiet,
        )
        rows.append(_session_row(session_dir))

    df = pd.DataFrame(rows).sort_values("session") if rows else pd.DataFrame()
    csv_path = out_dir / "session_summary.csv"
    df.to_csv(csv_path, index=False)

    payload = {
        "root": str(root),
        "out_dir": str(out_dir),
        "aggregate": _aggregate(rows),
        "sessions": rows,
    }
    json_path = out_dir / "session_summary.json"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(f"[Eval] Sessions: {len(rows)}")
    print(f"[Eval] Wrote {csv_path}")
    print(f"[Eval] Wrote {json_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
