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
import pandas as pd

from eye_tracker.analysis import summarize_capture_timing
from eye_tracker.capture.camera_source import CameraSource, OpenCVCameraSource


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
      - video (optionally mirrored horizontally)
      - frames.csv with perf_counter timestamps
      - metadata.json (written by caller after stop)

    Pass a pre-configured CameraSource via `camera_source` to use any backend.
    If camera_source is None, an OpenCVCameraSource is created from the
    camera_index / width / height / fps parameters (backward-compatible).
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
        camera_source: Optional[CameraSource] = None,
    ) -> None:
        self.session_id = session_id
        self.video_path = video_path
        self.frames_csv_path = frames_csv_path
        self.camera_index = camera_index
        self.req_w = width
        self.req_h = height
        self.req_fps = fps
        self.mirror = mirror

        self._source: CameraSource = camera_source or OpenCVCameraSource(
            camera_index=camera_index, width=width, height=height, fps=fps
        )

        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.metadata: Optional[RecorderMetadata] = None

    def start(self) -> None:
        if self._thread is not None:
            raise RuntimeError("Recorder already started.")

        self._source.open()

        # Metadata placeholder — actual_width/height/codec/output_video are filled
        # lazily on the first frame because Daheng resolution is only known then.
        self.metadata = RecorderMetadata(
            session_id=self.session_id,
            created_at_local=datetime.now().isoformat(timespec="seconds"),
            camera_index=self.camera_index,
            requested_width=self.req_w,
            requested_height=self.req_h,
            requested_fps=self.req_fps,
            backend=self._source.backend_name,
            actual_width=0,
            actual_height=0,
            reported_fps=self._source.reported_fps,
            codec="",
            mirrored_horizontally=self.mirror,
            output_video=str(self.video_path),
            output_frames_csv=str(self.frames_csv_path),
        )

        source = self._source
        mirror = self.mirror
        stop_event = self._stop
        frames_csv_path = self.frames_csv_path
        video_path = self.video_path
        req_fps = self.req_fps
        metadata = self.metadata  # mutable dataclass reference

        def _run() -> None:
            writer = None
            actual_w = 0
            actual_h = 0

            with frames_csv_path.open("w", newline="", encoding="utf-8") as f_csv:
                w_csv = csv.writer(f_csv)
                w_csv.writerow(["frame_id", "t_capture_s", "t_wall_iso", "dropped_est"])

                frame_id = 0
                while not stop_event.is_set():
                    frame = source.read()
                    t_cap = time.perf_counter()

                    if frame is None:
                        w_csv.writerow(
                            [frame_id, f"{t_cap:.6f}", datetime.now().isoformat(timespec="milliseconds"), 1]
                        )
                        frame_id += 1
                        continue

                    if mirror:
                        frame = cv2.flip(frame, 1)

                    if writer is None:
                        actual_h, actual_w = frame.shape[:2]
                        writer, codec, final_video_path = _make_writer(
                            video_path, actual_w, actual_h, req_fps
                        )
                        metadata.actual_width = actual_w
                        metadata.actual_height = actual_h
                        metadata.codec = codec
                        metadata.output_video = str(final_video_path)

                    if frame.shape[1] != actual_w or frame.shape[0] != actual_h:
                        frame = cv2.resize(frame, (actual_w, actual_h), interpolation=cv2.INTER_AREA)

                    writer.write(frame)
                    w_csv.writerow(
                        [frame_id, f"{t_cap:.6f}", datetime.now().isoformat(timespec="milliseconds"), 0]
                    )
                    frame_id += 1

            if writer is not None:
                writer.release()
            source.close()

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
        if self.frames_csv_path.exists():
            try:
                payload["capture"] = summarize_capture_timing(pd.read_csv(self.frames_csv_path))
            except Exception:
                payload["capture"] = {"error": "failed_to_summarize_capture_timing"}
        payload.update(extra)
        metadata_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
