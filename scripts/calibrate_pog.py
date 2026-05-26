from __future__ import annotations

import argparse
from eye_tracker.pipelines.calibration import calibrate_pog


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", required=True)
    ap.add_argument("--degree", type=int, default=2)
    ap.add_argument("--alpha", type=float, default=1e-3)
    ap.add_argument("--min-conf", type=float, default=0.30)
    ap.add_argument("--use-last-seconds", type=float, default=0.50)
    ap.add_argument("--min-samples-per-target", type=int, default=5)
    ap.add_argument("--smooth-window", type=int, default=5)
    ap.add_argument("--stability-threshold", type=float, default=0.03)
    ap.add_argument("--stability-z", type=float, default=4.0)
    ap.add_argument("--velocity-floor", type=float, default=1.0)
    ap.add_argument("--feature-set", choices=["auto", "basic", "geometry", "rich", "landmark", "hybrid"], default="auto")
    ap.add_argument("--display-smoothing-tau-s", type=float, default=0.10)
    ap.add_argument("--display-reset-gap-s", type=float, default=0.20)
    args = ap.parse_args()

    calibrate_pog(
        session_dir=args.session,
        degree=args.degree,
        alpha=args.alpha,
        min_conf=args.min_conf,
        use_last_seconds=args.use_last_seconds,
        min_samples_per_target=args.min_samples_per_target,
        smooth_window=args.smooth_window,
        stability_threshold=args.stability_threshold,
        stability_z=args.stability_z,
        velocity_floor=args.velocity_floor,
        feature_set=args.feature_set,
        display_smoothing_tau_s=args.display_smoothing_tau_s,
        display_reset_gap_s=args.display_reset_gap_s,
        log=print,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
