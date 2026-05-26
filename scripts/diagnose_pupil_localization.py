from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from eye_tracker.analysis import build_quality_table, ensure_targets_phase, read_optional_csv
from eye_tracker.pipelines.calibration import evaluate_calibration


def _find_session_dirs(root: Path) -> list[Path]:
    return sorted(
        [
            p for p in root.iterdir()
            if p.is_dir() and (p / "targets.csv").exists() and (p / "pupil.csv").exists()
        ]
    )


def _rms_dispersion(x: np.ndarray, y: np.ndarray) -> float | None:
    finite = np.isfinite(x) & np.isfinite(y)
    if int(finite.sum()) < 3:
        return None
    x0 = x[finite]
    y0 = y[finite]
    cx = float(np.median(x0))
    cy = float(np.median(y0))
    dist = np.hypot(x0 - cx, y0 - cy)
    return float(np.sqrt(np.mean(dist**2)))


def _dispersion_summary(df_quality: pd.DataFrame) -> dict[str, Any]:
    base_mask = (
        (pd.to_numeric(df_quality.get("pupil_ok"), errors="coerce").fillna(0).astype(int) == 1)
        & (pd.to_numeric(df_quality.get("roi_ok"), errors="coerce").fillna(0).astype(int) == 1)
        & (pd.to_numeric(df_quality.get("conf_ok"), errors="coerce").fillna(0).astype(int) == 1)
        & (pd.to_numeric(df_quality.get("blink"), errors="coerce").fillna(0).astype(int) == 0)
        & (pd.to_numeric(df_quality.get("target_active"), errors="coerce").fillna(0).astype(int) == 1)
    )
    df_seg = df_quality.loc[base_mask].copy()
    if df_seg.empty:
        return {
            "n_targets": 0,
            "pupil_dispersion_median": None,
            "iris_dispersion_median": None,
            "pupil_to_iris_ratio_median": None,
            "targets_pupil_worse_ratio": None,
            "per_target": [],
        }

    per_target = []
    for target_id, seg in df_seg.groupby("target_id"):
        pupil_u = pd.to_numeric(seg.get("pupil_u"), errors="coerce").to_numpy(dtype=np.float64)
        pupil_v = pd.to_numeric(seg.get("pupil_v"), errors="coerce").to_numpy(dtype=np.float64)
        iris_x = pd.to_numeric(seg.get("selected_iris_rel_x"), errors="coerce").to_numpy(dtype=np.float64)
        iris_y = pd.to_numeric(seg.get("selected_iris_rel_y"), errors="coerce").to_numpy(dtype=np.float64)

        pupil_disp = _rms_dispersion(pupil_u, pupil_v)
        iris_disp = _rms_dispersion(iris_x, iris_y)
        ratio = None
        if pupil_disp is not None and iris_disp is not None and iris_disp > 1e-9:
            ratio = float(pupil_disp / iris_disp)

        per_target.append(
            {
                "target_id": None if pd.isna(target_id) else int(target_id),
                "phase": str(seg["target_phase"].iloc[0]) if "target_phase" in seg.columns else None,
                "samples": int(len(seg)),
                "pupil_dispersion": pupil_disp,
                "iris_dispersion": iris_disp,
                "pupil_to_iris_ratio": ratio,
            }
        )

    df_per_target = pd.DataFrame(per_target)
    pupil_disp = pd.to_numeric(df_per_target["pupil_dispersion"], errors="coerce")
    iris_disp = pd.to_numeric(df_per_target["iris_dispersion"], errors="coerce")
    ratio = pd.to_numeric(df_per_target["pupil_to_iris_ratio"], errors="coerce")
    valid_compare = pupil_disp.notna() & iris_disp.notna()

    return {
        "n_targets": int(len(df_per_target)),
        "pupil_dispersion_median": float(pupil_disp.median()) if pupil_disp.notna().any() else None,
        "iris_dispersion_median": float(iris_disp.median()) if iris_disp.notna().any() else None,
        "pupil_to_iris_ratio_median": float(ratio.median()) if ratio.notna().any() else None,
        "targets_pupil_worse_ratio": float((pupil_disp[valid_compare] > iris_disp[valid_compare]).mean()) if valid_compare.any() else None,
        "per_target": per_target,
    }


def _evaluate_feature_sets(session_dir: Path, *, min_conf: float) -> dict[str, Any]:
    common = dict(
        session_dir=session_dir,
        degree=2,
        alpha=1e-3,
        min_conf=min_conf,
        use_last_seconds=0.5,
        min_samples_per_target=5,
        smooth_window=5,
        stability_threshold=0.025,
        stability_z=4.0,
        velocity_floor=1.0,
    )

    feature_rows = {}
    for feature_set in ["basic", "landmark", "hybrid"]:
        result = evaluate_calibration(feature_set=feature_set, **common)
        val = result["val_metrics"]
        feature_rows[feature_set] = {
            "feature_set": feature_set,
            "effective_degree": int(result["effective_degree"]),
            "fit_mean_px": float(np.mean(result["fit_err"])),
            "fit_median_px": float(np.median(result["fit_err"])),
            "validation_mean_px": float(val.get("validation_error_mean_px", float("nan"))),
            "validation_median_px": float(val.get("validation_error_median_px", float("nan"))),
            "validation_p95_px": float(val.get("validation_error_p95_px", float("nan"))),
            "n_validation_samples": int(val.get("n_validation_samples", 0)),
            "quality_ok_ratio": float(result["quality_summary"]["quality_ok_ratio"]),
        }
    return feature_rows


def _session_payload(session_dir: Path, *, min_conf: float) -> dict[str, Any]:
    targets_path = session_dir / "targets.csv"
    pupil_path = session_dir / "pupil.csv"
    blinks_path = session_dir / "events_blinks.csv"

    df_targets = ensure_targets_phase(pd.read_csv(targets_path))
    df_pupil = pd.read_csv(pupil_path)
    df_blinks = read_optional_csv(blinks_path)
    df_quality = build_quality_table(
        df_pupil=df_pupil,
        df_targets=df_targets,
        df_blinks=df_blinks,
        min_conf=min_conf,
        smooth_window=5,
        stability_threshold=0.025,
        stability_z=4.0,
        velocity_floor=1.0,
    )

    feature_compare = _evaluate_feature_sets(session_dir, min_conf=min_conf)
    basic_mean = feature_compare["basic"]["validation_mean_px"]
    landmark_mean = feature_compare["landmark"]["validation_mean_px"]
    hybrid_mean = feature_compare["hybrid"]["validation_mean_px"]
    best_name = min(feature_compare.keys(), key=lambda key: feature_compare[key]["validation_mean_px"])

    dispersion = _dispersion_summary(df_quality)
    return {
        "session": session_dir.name,
        "feature_compare": feature_compare,
        "dispersion": dispersion,
        "evidence": {
            "landmark_better_than_basic_px": float(basic_mean - landmark_mean),
            "hybrid_better_than_basic_px": float(basic_mean - hybrid_mean),
            "best_feature_set": best_name,
            "pupil_to_iris_ratio_median": dispersion["pupil_to_iris_ratio_median"],
            "targets_pupil_worse_ratio": dispersion["targets_pupil_worse_ratio"],
        },
    }


def _aggregate(session_payloads: list[dict[str, Any]]) -> dict[str, Any]:
    if not session_payloads:
        return {"n_sessions": 0}

    deltas_landmark = []
    deltas_hybrid = []
    pupil_iris_ratio = []
    pupil_worse_ratio = []
    best_counts: dict[str, int] = {}

    for item in session_payloads:
        ev = item["evidence"]
        deltas_landmark.append(float(ev["landmark_better_than_basic_px"]))
        deltas_hybrid.append(float(ev["hybrid_better_than_basic_px"]))
        if ev["pupil_to_iris_ratio_median"] is not None:
            pupil_iris_ratio.append(float(ev["pupil_to_iris_ratio_median"]))
        if ev["targets_pupil_worse_ratio"] is not None:
            pupil_worse_ratio.append(float(ev["targets_pupil_worse_ratio"]))
        best_name = str(ev["best_feature_set"])
        best_counts[best_name] = best_counts.get(best_name, 0) + 1

    return {
        "n_sessions": int(len(session_payloads)),
        "landmark_better_than_basic_px_median": float(np.median(deltas_landmark)),
        "hybrid_better_than_basic_px_median": float(np.median(deltas_hybrid)),
        "sessions_landmark_better_than_basic_ratio": float(np.mean(np.asarray(deltas_landmark) > 0.0)),
        "sessions_hybrid_better_than_basic_ratio": float(np.mean(np.asarray(deltas_hybrid) > 0.0)),
        "pupil_to_iris_ratio_median": float(np.median(pupil_iris_ratio)) if pupil_iris_ratio else None,
        "targets_pupil_worse_ratio_median": float(np.median(pupil_worse_ratio)) if pupil_worse_ratio else None,
        "best_feature_set_counts": best_counts,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Diagnose whether pupil localization is the dominant gaze error source.")
    ap.add_argument("--root", default="scripts/sessions")
    ap.add_argument("--out-dir", default="runs/pupil_diagnostics")
    ap.add_argument("--min-conf", type=float, default=0.30)
    args = ap.parse_args()

    root = Path(args.root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    session_payloads = []
    for session_dir in _find_session_dirs(root):
        try:
            payload = _session_payload(session_dir, min_conf=args.min_conf)
        except Exception as exc:
            payload = {
                "session": session_dir.name,
                "error": str(exc),
            }
        session_payloads.append(payload)
        print(f"[Diag] {session_dir.name}")

    successful = [item for item in session_payloads if "error" not in item]
    aggregate = _aggregate(successful)

    json_path = out_dir / "pupil_diagnostics.json"
    json_path.write_text(
        json.dumps(
            {
                "root": str(root),
                "aggregate": aggregate,
                "sessions": session_payloads,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    csv_rows = []
    for item in successful:
        feature_compare = item["feature_compare"]
        dispersion = item["dispersion"]
        csv_rows.append(
            {
                "session": item["session"],
                "basic_val_mean_px": feature_compare["basic"]["validation_mean_px"],
                "landmark_val_mean_px": feature_compare["landmark"]["validation_mean_px"],
                "hybrid_val_mean_px": feature_compare["hybrid"]["validation_mean_px"],
                "best_feature_set": item["evidence"]["best_feature_set"],
                "landmark_better_than_basic_px": item["evidence"]["landmark_better_than_basic_px"],
                "hybrid_better_than_basic_px": item["evidence"]["hybrid_better_than_basic_px"],
                "pupil_dispersion_median": dispersion["pupil_dispersion_median"],
                "iris_dispersion_median": dispersion["iris_dispersion_median"],
                "pupil_to_iris_ratio_median": dispersion["pupil_to_iris_ratio_median"],
                "targets_pupil_worse_ratio": dispersion["targets_pupil_worse_ratio"],
            }
        )
    csv_path = out_dir / "pupil_diagnostics.csv"
    pd.DataFrame(csv_rows).to_csv(csv_path, index=False)

    print(f"[Diag] Wrote {json_path}")
    print(f"[Diag] Wrote {csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
