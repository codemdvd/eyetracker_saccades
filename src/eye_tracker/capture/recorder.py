from __future__ import annotations

import csv
import json
import threading
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Optional, Tuple

import cv2


@dataclass
class RecorderMetadata:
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
    mirrored_horizontally: bool
    output_video: str
    output_frames_csv: str


def _open_camera(camera_index: int, width: int, height: int, fps: float) -> Tuple[cv2.VideoCapture, str]:
    # CAP_DSHOW is usually best on Windows for UVC
    cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
    backend = "CAP_DSHOW"
    if not cap.isOpened():
        cap = cv2.VideoCapture(camera_index)
        backend = "DEFAULT"
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open camera index {camera_index}.")

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, float(width))
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, float(height))
    cap.set(cv2.CAP_PROP_FPS, float(fps))
    return cap, backend


def _make_writer(out_path: Path, width: int, height: int, fps: float) -> Tuple[cv2.VideoWriter, str, Path]:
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
            raise RuntimeError("Failed to create VideoWriter (mp4v and XVID).")

    return writer, codec, final_path


class SessionRecorder:
    """
    Records:
      - video (mirrored horizontally)
      - frames.csv with perf_counter timestamps
      - metadata.json (written by caller after stop)
    """

    def __init__(
        self,
        session_id: str,
        video_path: Path,
        frames_csv_path: Path,
        camera_index: int = 0,
        width: int = 1280,
        height: int = 720,
        fps: float = 120.0,
        mirror: bool = True,
    ) -> None:
        self.session_id = session_id
        self.video_path = video_path
        self.frames_csv_path = frames_csv_path
        self.camera_index = camera_index
        self.req_w = width
        self.req_h = height
        self.req_fps = fps
        self.mirror = mirror

        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

        self.metadata: Optional[RecorderMetadata] = None

    def start(self) -> None:
        if self._thread is not None:
            raise RuntimeError("Recorder already started.")

        cap, backend = _open_camera(self.camera_index, self.req_w, self.req_h, self.req_fps)

        actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        reported_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)

        writer, codec, final_video_path = _make_writer(self.video_path, actual_w, actual_h, self.req_fps)

        # Store metadata skeleton
        self.metadata = RecorderMetadata(
            session_id=self.session_id,
            created_at_local=datetime.now().isoformat(timespec="seconds"),
            camera_index=self.camera_index,
            requested_width=self.req_w,
            requested_height=self.req_h,
            requested_fps=self.req_fps,
            backend=backend,
            actual_width=actual_w,
            actual_height=actual_h,
            reported_fps=reported_fps,
            codec=codec,
            mirrored_horizontally=self.mirror,
            output_video=str(final_video_path),
            output_frames_csv=str(self.frames_csv_path),
        )

        def _run() -> None:
            with self.frames_csv_path.open("w", newline="", encoding="utf-8") as f_csv:
                w_csv = csv.writer(f_csv)
                w_csv.writerow(["frame_id", "t_capture_s", "t_wall_iso", "dropped_est"])

                frame_id = 0
                while not self._stop.is_set():
                    ret, frame = cap.read()
                    t_cap = time.perf_counter()

                    if not ret or frame is None:
                        w_csv.writerow([frame_id, f"{t_cap:.6f}", datetime.now().isoformat(timespec="milliseconds"), 1])
                        frame_id += 1
                        continue

                    if self.mirror:
                        frame = cv2.flip(frame, 1)

                    if frame.shape[1] != actual_w or frame.shape[0] != actual_h:
                        frame = cv2.resize(frame, (actual_w, actual_h), interpolation=cv2.INTER_AREA)

                    writer.write(frame)
                    w_csv.writerow([frame_id, f"{t_cap:.6f}", datetime.now().isoformat(timespec="milliseconds"), 0])
                    frame_id += 1

            writer.release()
            cap.release()

        self._thread = threading.Thread(target=_run, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)

    def write_metadata(self, metadata_path: Path, extra: dict) -> None:
        if self.metadata is None:
            raise RuntimeError("Recorder metadata is not available (did you call start?).")
        payload = asdict(self.metadata)
        payload.update(extra)
        metadata_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")