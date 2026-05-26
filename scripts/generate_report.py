from __future__ import annotations

import argparse

from eye_tracker.reports import generate_session_report


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", required=True)
    ap.add_argument("--min-conf", type=float, default=0.30)
    args = ap.parse_args()

    generate_session_report(
        session_dir=args.session,
        min_conf=args.min_conf,
        log=print,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
