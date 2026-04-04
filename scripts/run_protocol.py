from __future__ import annotations

import argparse
import time
from pathlib import Path

from eye_tracker.capture.recorder import SessionRecorder
from eye_tracker.io.session_layout import create_session
from eye_tracker.protocol.targets import run_targets_task

import pygame


def get_display_size_fallback() -> tuple[int, int]:
    # Use pygame to query the current display resolution reliably
    pygame.init()
    info = pygame.display.Info()
    w, h = info.current_w, info.current_h
    pygame.quit()
    return w, h


def main() -> int:
    ap = argparse.ArgumentParser(description="Run a full session: record camera + show 13-point targets.")
    ap.add_argument("--out", default="sessions", help="Output root folder (default: sessions).")

    ap.add_argument("--camera", type=int, default=0, help="UVC camera index (default: 0).")
    ap.add_argument("--width", type=int, default=1280, help="Requested camera width (default: 1280).")
    ap.add_argument("--height", type=int, default=720, help="Requested camera height (default: 720).")
    ap.add_argument("--fps", type=float, default=120.0, help="Requested camera FPS (default: 120).")

    ap.add_argument("--screen-w", type=int, default=2560, help="Screen width (default: 2560).")
    ap.add_argument("--screen-h", type=int, default=1600, help="Screen height (default: 1600).")
    ap.add_argument("--auto-screen", action="store_true", help="Auto-detect screen size (overrides --screen-w/--screen-h).")

    ap.add_argument("--hold", type=float, default=1.2, help="Seconds per target (default: 1.2).")
    ap.add_argument("--inter", type=float, default=0.25, help="Seconds between targets (default: 0.25).")
    ap.add_argument("--radius", type=int, default=20, help="Target radius in pixels (default: 20).")

    ap.add_argument("--warmup", type=float, default=1.0, help="Warm-up seconds before targets (default: 1.0).")
    ap.add_argument("--notes", default="", help="Optional notes for metadata.json.")
    args = ap.parse_args()

    session = create_session(args.out)

    if args.auto_screen:
        sw, sh = get_display_size_fallback()
    else:
        sw, sh = args.screen_w, args.screen_h

    print(f"[Session] {session.session_id}")
    print(f"[Path]    {session.session_dir}")
    print(f"[Screen]  {sw}x{sh}")
    print(f"[Camera]  idx={args.camera}, req={args.width}x{args.height}@{args.fps}")

    recorder = SessionRecorder(
        session_id=session.session_id,
        video_path=session.video_path,
        frames_csv_path=session.frames_csv_path,
        camera_index=args.camera,
        width=args.width,
        height=args.height,
        fps=args.fps,
        mirror=True,  # mirror everything
    )

    recorder.start()
    print("[Recorder] started (mirrored).")

    # Warm-up to allow exposure/FPS stabilize
    if args.warmup > 0:
        time.sleep(args.warmup)

    protocol_info = {}
    try:
        protocol_info = run_targets_task(
            targets_csv_path=session.targets_csv_path,
            screen_w=sw,
            screen_h=sh,
            hold_s=args.hold,
            inter_s=args.inter,
            radius_px=args.radius,
            full_screen=True,
        )
    finally:
        recorder.stop()
        print("[Recorder] stopped.")

    # Write metadata
    recorder.write_metadata(
        session.metadata_json_path,
        extra={
            "notes": args.notes,
            "protocol": {
                "name": "13-point targets",
                **protocol_info,
            },
        },
    )

    print("[Done] wrote:")
    print(f"  {session.video_path}")
    print(f"  {session.frames_csv_path}")
    print(f"  {session.targets_csv_path}")
    print(f"  {session.metadata_json_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())