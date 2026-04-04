from __future__ import annotations

import argparse
from eye_tracker.pipelines.calibration import calibrate_pog


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", required=True)
    ap.add_argument("--degree", type=int, default=2)
    ap.add_argument("--alpha", type=float, default=1e-3)
    ap.add_argument("--min-conf", type=float, default=0.30)
    ap.add_argument("--use-last-seconds", type=float, default=0.40)
    args = ap.parse_args()

    calibrate_pog(
        session_dir=args.session,
        degree=args.degree,
        alpha=args.alpha,
        min_conf=args.min_conf,
        use_last_seconds=args.use_last_seconds,
        log=print,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())