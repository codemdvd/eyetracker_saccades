from __future__ import annotations

import argparse

from eye_tracker.events import extract_gaze_events


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", required=True)
    ap.add_argument("--velocity-threshold-px-s", type=float, default=1500.0)
    ap.add_argument("--min-fixation-ms", type=float, default=60.0)
    ap.add_argument("--min-saccade-ms", type=float, default=10.0)
    ap.add_argument("--microsaccade-lambda", type=float, default=6.0)
    ap.add_argument("--microsaccade-min-duration-ms", type=float, default=8.0)
    ap.add_argument("--microsaccade-max-amplitude-roi", type=float, default=0.08)
    ap.add_argument("--min-conf", type=float, default=0.30)
    args = ap.parse_args()

    extract_gaze_events(
        session_dir=args.session,
        velocity_threshold_px_s=args.velocity_threshold_px_s,
        min_fixation_ms=args.min_fixation_ms,
        min_saccade_ms=args.min_saccade_ms,
        microsaccade_lambda=args.microsaccade_lambda,
        microsaccade_min_duration_ms=args.microsaccade_min_duration_ms,
        microsaccade_max_amplitude_roi=args.microsaccade_max_amplitude_roi,
        min_conf=args.min_conf,
        log=print,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
