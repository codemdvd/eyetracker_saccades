from __future__ import annotations

import argparse
from eye_tracker.pipelines.blinks import extract_blinks


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", required=True)
    ap.add_argument("--ear-threshold", type=float, default=0.20)
    ap.add_argument("--min-frames", type=int, default=6)
    ap.add_argument("--merge-gap", type=float, default=0.05)
    ap.add_argument("--save-ear", action="store_true")
    args = ap.parse_args()

    extract_blinks(
        session_dir=args.session,
        ear_threshold=args.ear_threshold,
        min_frames=args.min_frames,
        merge_gap_s=args.merge_gap,
        save_ear=args.save_ear,
        log=print,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())