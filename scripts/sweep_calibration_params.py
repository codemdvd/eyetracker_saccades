from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path
from typing import Any

import pandas as pd

from eye_tracker.pipelines import calibrate_pog, evaluate_calibration
from eye_tracker.reports import generate_session_report


def _parse_csv_list(raw: str, cast) -> list:
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    if not parts:
        return []
    return [cast(p) for p in parts]


def _find_session_dirs(root: Path) -> list[Path]:
    return sorted(
        [
            p for p in root.iterdir()
            if p.is_dir() and (p / "targets.csv").exists() and (p / "pupil.csv").exists()
        ]
    )


def _grid_from_args(args) -> list[dict[str, Any]]:
    grid = []
    for feature_set, degree, alpha, use_last_seconds, min_samples_per_target, smooth_window, stability_threshold, stability_z, velocity_floor in itertools.product(
        _parse_csv_list(args.feature_set_grid, str),
        _parse_csv_list(args.degree_grid, int),
        _parse_csv_list(args.alpha_grid, float),
        _parse_csv_list(args.use_last_seconds_grid, float),
        _parse_csv_list(args.min_samples_per_target_grid, int),
        _parse_csv_list(args.smooth_window_grid, int),
        _parse_csv_list(args.stability_threshold_grid, float),
        _parse_csv_list(args.stability_z_grid, float),
        _parse_csv_list(args.velocity_floor_grid, float),
    ):
        grid.append(
            {
                "feature_set": feature_set,
                "degree": degree,
                "alpha": alpha,
                "min_conf": args.min_conf,
                "use_last_seconds": use_last_seconds,
                "min_samples_per_target": min_samples_per_target,
                "smooth_window": smooth_window,
                "stability_threshold": stability_threshold,
                "stability_z": stability_z,
                "velocity_floor": velocity_floor,
            }
        )
    return grid


def _score_trial(rows: list[dict[str, Any]], failure_penalty_px: float) -> dict[str, Any]:
    if not rows:
        return {
            "n_sessions": 0,
            "n_success": 0,
            "score": float("inf"),
        }

    df = pd.DataFrame(rows)
    n_sessions = int(len(df))
    n_success = int(df["success"].sum())
    success_df = df[df["success"] == 1].copy()

    if success_df.empty:
        return {
            "n_sessions": n_sessions,
            "n_success": 0,
            "score": float(failure_penalty_px),
        }

    failure_count = n_sessions - n_success
    median_validation_mean = float(success_df["validation_mean_px"].median())
    median_validation_p95 = float(success_df["validation_p95_px"].median())
    median_precision = float(success_df["precision_rms_mean_px"].median())
    median_quality = float(success_df["quality_ok_ratio"].median())

    score = (
        median_validation_mean
        + (0.15 * median_validation_p95)
        + (0.25 * median_precision)
        + (failure_count * float(failure_penalty_px))
        + (max(0.0, 0.85 - median_quality) * 400.0)
    )
    return {
        "n_sessions": n_sessions,
        "n_success": n_success,
        "failure_count": int(failure_count),
        "median_validation_mean_px": median_validation_mean,
        "median_validation_p95_px": median_validation_p95,
        "median_precision_rms_mean_px": median_precision,
        "median_quality_ok_ratio": median_quality,
        "score": float(score),
    }


def _trial_rows(session_dirs: list[Path], params: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for session_dir in session_dirs:
        try:
            result = evaluate_calibration(session_dir=session_dir, **params)
            val = result["val_metrics"]
            quality = result["quality_summary"]
            df_pog = result["df_pog"]
            ok = pd.to_numeric(df_pog.get("ok"), errors="coerce").fillna(0).astype(int) == 1
            finite = pd.to_numeric(df_pog.get("pog_x"), errors="coerce").notna() & pd.to_numeric(
                df_pog.get("pog_y"), errors="coerce"
            ).notna()
            valid = df_pog.loc[ok & finite].copy()
            if valid.empty:
                precision_rms = None
                in_bounds_ratio = None
            else:
                x = pd.to_numeric(valid["pog_x"], errors="coerce")
                y = pd.to_numeric(valid["pog_y"], errors="coerce")
                cx = float(x.median())
                cy = float(y.median())
                precision_rms = float((((x - cx) ** 2 + (y - cy) ** 2) ** 0.5).pow(2).mean() ** 0.5)
                if {"target_x", "target_y"}.issubset(valid.columns):
                    in_bounds_ratio = float(len(valid) / max(len(df_pog), 1))
                else:
                    in_bounds_ratio = None

            rows.append(
                {
                    "session": session_dir.name,
                    "success": 1,
                    "quality_ok_ratio": float(quality["quality_ok_ratio"]),
                    "validation_mean_px": float(val.get("validation_error_mean_px", float("nan"))),
                    "validation_median_px": float(val.get("validation_error_median_px", float("nan"))),
                    "validation_p95_px": float(val.get("validation_error_p95_px", float("nan"))),
                    "precision_rms_mean_px": precision_rms,
                    "n_quality_ok": int(quality["n_quality_ok"]),
                    "n_frames": int(quality["n_frames"]),
                    "n_validation_samples": int(val.get("n_validation_samples", 0)),
                    "heatmap_in_bounds_ratio_proxy": in_bounds_ratio,
                }
            )
        except Exception as exc:
            rows.append(
                {
                    "session": session_dir.name,
                    "success": 0,
                    "quality_ok_ratio": None,
                    "validation_mean_px": None,
                    "validation_median_px": None,
                    "validation_p95_px": None,
                    "precision_rms_mean_px": None,
                    "n_quality_ok": None,
                    "n_frames": None,
                    "n_validation_samples": 0,
                    "heatmap_in_bounds_ratio_proxy": None,
                    "error": str(exc),
                }
            )
    return rows


def _apply_best(session_dirs: list[Path], params: dict[str, Any]) -> None:
    for session_dir in session_dirs:
        try:
            calibrate_pog(session_dir=session_dir, log=None, **params)
            generate_session_report(session_dir=session_dir, log=None, min_conf=params["min_conf"])
            print(f"[Sweep] Applied best params to {session_dir.name}")
        except Exception as exc:
            print(f"[Sweep] Failed to apply best params to {session_dir.name}: {exc}")


def main() -> int:
    ap = argparse.ArgumentParser(description="Sweep calibration and pupil stability parameters across sessions.")
    ap.add_argument("--root", default="scripts/sessions")
    ap.add_argument("--out-dir", default="runs/calibration_sweep")
    ap.add_argument("--min-conf", type=float, default=0.30)
    ap.add_argument("--feature-set-grid", default="basic,rich")
    ap.add_argument("--degree-grid", default="2")
    ap.add_argument("--alpha-grid", default="0.001")
    ap.add_argument("--use-last-seconds-grid", default="0.3,0.4,0.5")
    ap.add_argument("--min-samples-per-target-grid", default="5")
    ap.add_argument("--smooth-window-grid", default="3,5,7")
    ap.add_argument("--stability-threshold-grid", default="0.02,0.025,0.03")
    ap.add_argument("--stability-z-grid", default="3.0,4.0,5.0")
    ap.add_argument("--velocity-floor-grid", default="1.5,2.0,2.5")
    ap.add_argument("--failure-penalty-px", type=float, default=1000.0)
    ap.add_argument("--top-k", type=int, default=10)
    ap.add_argument("--apply-best", action="store_true")
    args = ap.parse_args()

    root = Path(args.root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    session_dirs = _find_session_dirs(root)
    grid = _grid_from_args(args)
    trial_payloads = []

    print(f"[Sweep] Sessions: {len(session_dirs)}")
    print(f"[Sweep] Trials: {len(grid)}")

    for idx, params in enumerate(grid, start=1):
        rows = _trial_rows(session_dirs, params)
        aggregate = _score_trial(rows, failure_penalty_px=args.failure_penalty_px)
        payload = {
            "trial_id": idx,
            "params": params,
            "aggregate": aggregate,
            "sessions": rows,
        }
        trial_payloads.append(payload)
        print(
            f"[Sweep] {idx}/{len(grid)} score={aggregate['score']:.2f} "
            f"success={aggregate['n_success']}/{aggregate['n_sessions']} params={params}"
        )

    trial_payloads.sort(key=lambda item: item["aggregate"]["score"])
    top_k = trial_payloads[: max(int(args.top_k), 1)]

    rows = []
    for item in trial_payloads:
        row = {"trial_id": item["trial_id"], **item["params"], **item["aggregate"]}
        rows.append(row)
    df = pd.DataFrame(rows)
    csv_path = out_dir / "calibration_sweep_ranking.csv"
    df.to_csv(csv_path, index=False)

    json_path = out_dir / "calibration_sweep_results.json"
    json_path.write_text(
        json.dumps(
            {
                "root": str(root),
                "n_sessions": len(session_dirs),
                "n_trials": len(grid),
                "best": top_k[0] if top_k else None,
                "top_k": top_k,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print(f"[Sweep] Wrote {csv_path}")
    print(f"[Sweep] Wrote {json_path}")

    if args.apply_best and top_k:
        _apply_best(session_dirs, top_k[0]["params"])

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
