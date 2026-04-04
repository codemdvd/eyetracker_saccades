# session_recorder.py
# Records a video session from a UVC camera on Windows and logs per-frame timestamps.
# This version mirrors (horizontally flips) ALL frames before preview + saving.
#
# Output:
#   sessions/<timestamped_session_id>/video.mp4
#   sessions/<timestamped_session_id>/frames.csv
#   sessions/<timestamped_session_id>/metadata.json
#
# Usage examples:
#   python session_recorder.py
#   python session_recorder.py --camera 0 --width 1280 --height 720 --fps 120 --out sessions --preview
#
# Notes:
# - UVC cameras may ignore requested FPS/resolution; we measure actual FPS and log it.
# - For stable eye tracking, try to disable auto exposure/gain in the camera driver/app when possible.

import argparse
import csv
import json
import signal
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Tuple

import cv2


@dataclass
class Metadata:
    session_id: str
    created_at_local: str
    camera_index: int
    requested_width: int
    requested_height: int
    requested_fps: float
    backend: str
    actual_width: int
    actual_height: int
    reported_fps: float
    codec: str
    output_video: str
    output_frames_csv: str
    mirrored_horizontally: bool
    notes: str


def safe_mkdir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=False)


def now_session_id() -> str:
    return datetime.now().strftime("%Y-%m-%d_%H-%M-%S")


def open_camera(camera_index: int, width: int, height: int, fps: float) -> Tuple[cv2.VideoCapture, str]:
    # On Windows, CAP_DSHOW often helps with UVC stability.
    cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
    backend = "CAP_DSHOW"

    if not cap.isOpened():
        cap = cv2.VideoCapture(camera_index)
        backend = "DEFAULT"

    if not cap.isOpened():
        raise RuntimeError(f"Failed to open camera index {camera_index}.")

    # Try to set properties (camera may ignore them)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, float(width))
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, float(height))
    cap.set(cv2.CAP_PROP_FPS, float(fps))

    return cap, backend


def make_writer(out_path: Path, width: int, height: int, fps: float) -> Tuple[cv2.VideoWriter, str, Path]:
    # MP4V is broadly available on Windows; if it fails, fallback to XVID/AVI.
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, fps, (width, height), True)
    codec = "mp4v"
    final_path = out_path

    if not writer.isOpened():
        final_path = out_path.with_suffix(".avi")
        fourcc = cv2.VideoWriter_fourcc(*"XVID")
        writer = cv2.VideoWriter(str(final_path), fourcc, fps, (width, height), True)
        codec = "XVID"
        if not writer.isOpened():
            raise RuntimeError("Failed to create a VideoWriter (mp4v and XVID both failed).")

    return writer, codec, final_path


def measure_fps(timestamps: list[float]) -> float:
    if len(timestamps) < 2:
        return 0.0
    dt = timestamps[-1] - timestamps[0]
    if dt <= 0:
        return 0.0
    return (len(timestamps) - 1) / dt


def main() -> int:
    parser = argparse.ArgumentParser(description="UVC session recorder (video + per-frame timestamps).")
    parser.add_argument("--camera", type=int, default=0, help="Camera index (default: 0).")
    parser.add_argument("--width", type=int, default=1280, help="Requested frame width (default: 1280).")
    parser.add_argument("--height", type=int, default=720, help="Requested frame height (default: 720).")
    parser.add_argument("--fps", type=float, default=120.0, help="Requested FPS (default: 120).")
    parser.add_argument("--out", type=str, default="sessions", help="Output root directory (default: sessions).")
    parser.add_argument("--preview", action="store_true", help="Show live preview window.")
    parser.add_argument("--max-seconds", type=float, default=0.0, help="Stop automatically after N seconds (0=manual).")
    parser.add_argument("--notes", type=str, default="", help="Optional notes to store in metadata.json.")
    args = parser.parse_args()

    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)

    session_id = now_session_id()
    session_dir = out_root / session_id
    safe_mkdir(session_dir)

    video_path = session_dir / "video.mp4"
    frames_csv_path = session_dir / "frames.csv"
    meta_path = session_dir / "metadata.json"

    stop_flag = {"stop": False}

    def _handle_stop(signum, frame):
        stop_flag["stop"] = True

    signal.signal(signal.SIGINT, _handle_stop)
    if hasattr(signal, "SIGBREAK"):
        signal.signal(signal.SIGBREAK, _handle_stop)

    cap, backend = open_camera(args.camera, args.width, args.height, args.fps)

    actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    reported_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)

    writer, codec, final_video_path = make_writer(video_path, actual_w, actual_h, args.fps)

    # CSV header
    with frames_csv_path.open("w", newline="", encoding="utf-8") as f_csv:
        w_csv = csv.writer(f_csv)
        w_csv.writerow(["frame_id", "t_capture_s", "t_wall_iso", "dropped_est"])

        frame_id = 0
        timestamps_window: list[float] = []
        window_max = 300  # for rolling FPS estimate

        print(f"[Session] {session_id}")
        print(f"[Output]  {session_dir}")
        print(f"[Camera]  index={args.camera}, backend={backend}")
        print(f"[Mode]    requested={args.width}x{args.height}@{args.fps} | actual={actual_w}x{actual_h} | reported_fps={reported_fps:.2f}")
        print("[Mirror]  recording + preview: ON (horizontal flip)")
        print("[Control] Press Ctrl+C to stop. (ESC also stops if --preview is enabled)")

        start_time = time.perf_counter()
        while not stop_flag["stop"]:
            ret, frame = cap.read()
            t_cap = time.perf_counter()

            if not ret or frame is None:
                w_csv.writerow([frame_id, f"{t_cap:.6f}", datetime.now().isoformat(timespec="milliseconds"), 1])
                frame_id += 1
                continue

            # Mirror horizontally (flip left-right) for ALL frames (recording + preview).
            frame = cv2.flip(frame, 1)

            # Ensure frame size matches writer
            if frame.shape[1] != actual_w or frame.shape[0] != actual_h:
                frame = cv2.resize(frame, (actual_w, actual_h), interpolation=cv2.INTER_AREA)

            writer.write(frame)

            w_csv.writerow([frame_id, f"{t_cap:.6f}", datetime.now().isoformat(timespec="milliseconds"), 0])

            timestamps_window.append(t_cap)
            if len(timestamps_window) > window_max:
                timestamps_window.pop(0)

            if frame_id % 60 == 0 and frame_id > 0:
                fps_meas = measure_fps(timestamps_window)
                elapsed = t_cap - start_time
                print(f"[Live] frames={frame_id:6d}  elapsed={elapsed:7.2f}s  fps~{fps_meas:6.2f}")

            if args.preview:
                overlay = frame.copy()
                fps_meas = measure_fps(timestamps_window)
                cv2.putText(
                    overlay,
                    f"{actual_w}x{actual_h}  fps~{fps_meas:.1f}  frame={frame_id}",
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (255, 255, 255),
                    2,
                    cv2.LINE_AA,
                )
                cv2.imshow("session_recorder (mirrored)", overlay)
                if cv2.waitKey(1) & 0xFF == 27:
                    stop_flag["stop"] = True

            if args.max_seconds and (t_cap - start_time) >= args.max_seconds:
                stop_flag["stop"] = True

            frame_id += 1

    writer.release()
    cap.release()
    if args.preview:
        cv2.destroyAllWindows()

    meta = Metadata(
        session_id=session_id,
        created_at_local=datetime.now().isoformat(timespec="seconds"),
        camera_index=args.camera,
        requested_width=args.width,
        requested_height=args.height,
        requested_fps=args.fps,
        backend=backend,
        actual_width=actual_w,
        actual_height=actual_h,
        reported_fps=reported_fps,
        codec=codec,
        output_video=str(final_video_path),
        output_frames_csv=str(frames_csv_path),
        mirrored_horizontally=True,
        notes=args.notes.strip(),
    )

    meta_path.write_text(json.dumps(asdict(meta), indent=2), encoding="utf-8")
    print(f"[Done] Wrote:\n  {final_video_path}\n  {frames_csv_path}\n  {meta_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())