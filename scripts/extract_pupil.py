from __future__ import annotations

import argparse
from eye_tracker.pipelines.pupil import extract_pupil


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", required=True)
    ap.add_argument("--min-conf", type=float, default=0.25)
    ap.add_argument("--eye-mode", choices=["fixed", "best"], default="fixed")
    ap.add_argument("--pick-window-frames", type=int, default=60)
    ap.add_argument("--detector", choices=["baseline", "yolo"], default="baseline")
    ap.add_argument("--yolo-weights", default="")
    ap.add_argument("--yolo-train-imgsz", type=int, default=640)
    ap.add_argument("--yolo-conf", type=float, default=0.25)
    ap.add_argument("--yolo-iou", type=float, default=0.5)
    ap.add_argument("--yolo-device", default="cpu")
    ap.add_argument("--yolo-half", action="store_true")
    args = ap.parse_args()

    extract_pupil(
        session_dir=args.session,
        min_conf=args.min_conf,
        eye_mode=args.eye_mode,
        pick_window_frames=args.pick_window_frames,
        detector_name=args.detector,
        yolo_weights_path=args.yolo_weights or None,
        yolo_train_imgsz=args.yolo_train_imgsz,
        yolo_conf=args.yolo_conf,
        yolo_iou=args.yolo_iou,
        yolo_device=args.yolo_device,
        yolo_half=args.yolo_half,
        log=print,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
