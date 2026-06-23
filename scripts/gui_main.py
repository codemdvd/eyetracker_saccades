from __future__ import annotations

import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import cv2
import numpy as np
import mediapipe as mp

from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QApplication, QWidget, QLabel, QPushButton, QComboBox, QHBoxLayout, QVBoxLayout,
    QFormLayout, QLineEdit, QMessageBox, QFileDialog, QTextEdit, QGroupBox
)

from eye_tracker.io.session_layout import create_session
from eye_tracker.capture.recorder import SessionRecorder
from eye_tracker.capture.camera_source import create_camera_source
from eye_tracker.protocol.targets import run_targets_task

from eye_tracker.pipelines.blinks import extract_blinks
from eye_tracker.pipelines.pupil import extract_pupil
from eye_tracker.pipelines.calibration import calibrate_pog
from eye_tracker.events import extract_gaze_events
from eye_tracker.reports import generate_session_report

from session_viewer import SessionViewer
from realtime_tracker import RealtimeTrackerWindow


# --------- FaceMesh preview helpers ---------
LEFT_EYE_BOX = [33, 133, 159, 145, 160, 144, 158, 153]
RIGHT_EYE_BOX = [362, 263, 386, 374, 385, 380, 387, 373]


def bbox_from_landmarks(lm, indices, w, h, margin=0.35):
    pts = np.array([[lm[i].x * w, lm[i].y * h] for i in indices], dtype=np.float32)
    x_min, y_min = pts.min(axis=0)
    x_max, y_max = pts.max(axis=0)
    bw = x_max - x_min
    bh = y_max - y_min
    x0 = int(max(0, x_min - margin * bw))
    y0 = int(max(0, y_min - margin * bh))
    x1 = int(min(w - 1, x_max + margin * bw))
    y1 = int(min(h - 1, y_max + margin * bh))
    return x0, y0, x1, y1


@dataclass
class PreviewConfig:
    camera_index: int = 0
    width: int = 1280
    height: int = 720
    fps: float = 120.0
    mirror: bool = True
    draw_landmarks: bool = False
    camera_backend: str = "opencv"
    daheng_exposure: float = 5000.0
    daheng_gain: float = 12.0
    daheng_roi_width: int = 0
    daheng_roi_height: int = 0
    daheng_roi_offset_x: int = 0
    daheng_roi_offset_y: int = 0
    facemesh_scale: float = 0.5  # downsample factor for FaceMesh (1.0 = full res)
    run_facemesh: bool = True
    show_pupil: bool = False
    yolo_weights: str = ""


class PreviewWorker(QThread):
    frame_ready = Signal(QImage)
    status_ready = Signal(str)

    def __init__(self, cfg: PreviewConfig):
        super().__init__()
        self.cfg = cfg
        self._stop = False

        self._fm = None
        if cfg.run_facemesh:
            self._fm = mp.solutions.face_mesh.FaceMesh(
                static_image_mode=False,
                max_num_faces=1,
                refine_landmarks=True,
                min_detection_confidence=0.5,
                min_tracking_confidence=0.5,
            )

        self._detector = None
        self._last_pupils: dict = {}  # eye -> (x, y) in full-frame pixels
        if cfg.run_facemesh and cfg.show_pupil and cfg.yolo_weights:
            try:
                from eye_tracker.pupil.detector_yolo import PupilDetectorYoloSeg
                self._detector = PupilDetectorYoloSeg(
                    weights_path=cfg.yolo_weights,
                    train_imgsz=640,
                    conf=0.25,
                    device="cpu",
                )
            except Exception as exc:
                print(f"[Preview] YOLO init failed: {exc}")

    def stop(self):
        self._stop = True

    def run(self):
        source = create_camera_source(
            backend=self.cfg.camera_backend,
            camera_index=self.cfg.camera_index,
            width=self.cfg.width,
            height=self.cfg.height,
            fps=self.cfg.fps,
            daheng_exposure=self.cfg.daheng_exposure,
            daheng_gain=self.cfg.daheng_gain,
            daheng_roi_width=self.cfg.daheng_roi_width,
            daheng_roi_height=self.cfg.daheng_roi_height,
            daheng_roi_offset_x=self.cfg.daheng_roi_offset_x,
            daheng_roi_offset_y=self.cfg.daheng_roi_offset_y,
        )
        try:
            source.open()
        except Exception as exc:
            self.status_ready.emit(f"ERROR: {exc}")
            return

        t_prev = time.perf_counter()
        fps_smoothed = 0.0
        frame_i = 0

        while not self._stop:
            frame = source.read()
            if frame is None:
                self.status_ready.emit("FACE: LOST | (frame read failed)")
                continue

            t_now = time.perf_counter()
            dt = t_now - t_prev
            t_prev = t_now
            if dt > 1e-6:
                inst = 1.0 / dt
                fps_smoothed = 0.9 * fps_smoothed + 0.1 * inst if fps_smoothed > 0 else inst

            if self.cfg.mirror:
                frame = cv2.flip(frame, 1)

            h, w = frame.shape[:2]

            face_ok = False
            if self._fm is not None:
                # Downsample for FaceMesh to reduce inference cost
                scale = self.cfg.facemesh_scale
                if scale < 1.0:
                    fm_w = max(1, int(w * scale))
                    fm_h = max(1, int(h * scale))
                    small = cv2.resize(frame, (fm_w, fm_h), interpolation=cv2.INTER_AREA)
                else:
                    small = frame
                    fm_w, fm_h = w, h

                rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
                fm_res = self._fm.process(rgb)

                if fm_res.multi_face_landmarks:
                    face_ok = True
                    lm = fm_res.multi_face_landmarks[0].landmark

                    lx0, ly0, lx1, ly1 = bbox_from_landmarks(lm, LEFT_EYE_BOX, w, h, margin=0.35)
                    rx0, ry0, rx1, ry1 = bbox_from_landmarks(lm, RIGHT_EYE_BOX, w, h, margin=0.35)
                    cv2.rectangle(frame, (lx0, ly0), (lx1, ly1), (0, 255, 0), 2)
                    cv2.rectangle(frame, (rx0, ry0), (rx1, ry1), (0, 255, 0), 2)

                    if self.cfg.draw_landmarks and frame_i % 2 == 0:
                        for p in lm:
                            x = int(p.x * w)
                            y = int(p.y * h)
                            if 0 <= x < w and 0 <= y < h:
                                cv2.circle(frame, (x, y), 1, (0, 255, 255), -1)

                    # YOLO pupil detection — run every 5 frames, draw cached result every frame
                    if self._detector is not None and frame_i % 5 == 0:
                        for (x0, y0, x1, y1), eye_key in [
                            ((lx0, ly0, lx1, ly1), "left"),
                            ((rx0, ry0, rx1, ry1), "right"),
                        ]:
                            roi = frame[y0:y1, x0:x1]
                            if roi.size == 0:
                                continue
                            det = self._detector.detect(roi)
                            if det is not None:
                                self._last_pupils[eye_key] = (x0 + int(det.cx), y0 + int(det.cy))
                            else:
                                self._last_pupils[eye_key] = None

                    if self._detector is not None:
                        for pos in self._last_pupils.values():
                            if pos is not None:
                                cv2.circle(frame, pos, 6, (0, 0, 0), -1)
                                cv2.circle(frame, pos, 5, (0, 255, 255), -1)

            fm_tag = "FM:ON" if self._fm is not None else "FM:OFF"
            status = (
                f"{'FACE: OK' if face_ok else ('FACE: LOST' if self._fm is not None else fm_tag)}"
                f" | FPS~{fps_smoothed:.1f} | mode={w}x{h} | backend={self.cfg.camera_backend}"
            )
            cv2.putText(frame, status, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                        (255, 255, 255), 2, cv2.LINE_AA)
            self.status_ready.emit(status)

            rgb2 = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            qimg = QImage(rgb2.data, rgb2.shape[1], rgb2.shape[0], rgb2.strides[0], QImage.Format_RGB888).copy()
            self.frame_ready.emit(qimg)

            frame_i += 1

        source.close()
        if self._fm is not None:
            self._fm.close()


# --------- Generic worker for pipeline tasks ---------
class TaskWorker(QThread):
    log = Signal(str)
    done = Signal()
    error = Signal(str)

    def __init__(self, fn: Callable[[Callable[[str], None]], None]):
        super().__init__()
        self.fn = fn

    def run(self):
        try:
            self.fn(lambda s: self.log.emit(s))
            self.done.emit()
        except Exception as e:
            self.error.emit(str(e))


# --------- Main GUI ---------
class MainWindow(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Eye Tracking GUI (Preview + Pipeline)")

        # --- Preview UI ---
        self.video_label = QLabel("Preview")
        self.video_label.setAlignment(Qt.AlignCenter)
        self.video_label.setMinimumSize(900, 500)

        self.preview_status = QLabel("Status: idle")

        self.backend_box = QComboBox()
        self.backend_box.addItems(["opencv", "daheng"])
        self.backend_box.setCurrentIndex(1)  # default: Daheng
        self.backend_box.currentIndexChanged.connect(self._on_backend_changed)

        self.camera_edit = QLineEdit("1")
        self.width_edit = QLineEdit("1440")
        self.height_edit = QLineEdit("1080")
        self.fps_edit = QLineEdit("220")

        self.mirror_box = QComboBox()
        self.mirror_box.addItems(["Mirror ON", "Mirror OFF"])
        self.mirror_box.setCurrentIndex(0)

        self.landmarks_box = QComboBox()
        self.landmarks_box.addItems(["Landmarks OFF", "Landmarks ON"])
        self.landmarks_box.setCurrentIndex(0)

        self.facemesh_box = QComboBox()
        self.facemesh_box.addItems(["FaceMesh: ON", "FaceMesh: OFF"])
        self.facemesh_box.setCurrentIndex(0)

        self.pupil_overlay_box = QComboBox()
        self.pupil_overlay_box.addItems(["Pupil: OFF", "Pupil: YOLO"])
        self.pupil_overlay_box.currentIndexChanged.connect(self._on_pupil_overlay_changed)

        default_weights = str(
            Path(__file__).parent.parent /
            "runs/segment/pupil_seg_v2_multiuser/weights/best.pt"
        )
        self.yolo_weights_edit = QLineEdit(default_weights)
        btn_browse_weights = QPushButton("...")
        btn_browse_weights.setFixedWidth(32)
        btn_browse_weights.clicked.connect(self._browse_yolo_weights)
        self._yolo_weights_row = QHBoxLayout()
        self._yolo_weights_row.addWidget(self.yolo_weights_edit)
        self._yolo_weights_row.addWidget(btn_browse_weights)

        # Daheng-specific controls (shown only when backend=daheng)
        self.daheng_exposure_edit = QLineEdit("2500.0")
        self.daheng_gain_edit = QLineEdit("18.0")
        self.daheng_roi_h_edit = QLineEdit("480")
        self.daheng_roi_offset_y_edit = QLineEdit("120")
        self._daheng_rows: list = []  # track form rows for show/hide

        self.btn_preview_start = QPushButton("Start Preview")
        self.btn_preview_stop = QPushButton("Stop Preview")
        self.btn_preview_stop.setEnabled(False)

        self.btn_preview_start.clicked.connect(self.start_preview)
        self.btn_preview_stop.clicked.connect(self.stop_preview)

        self.preview_form = QFormLayout()
        self.preview_form.addRow("Backend:", self.backend_box)
        self.preview_form.addRow("Camera / device index:", self.camera_edit)
        self.preview_form.addRow("Width:", self.width_edit)
        self.preview_form.addRow("Height:", self.height_edit)
        self.preview_form.addRow("FPS (request):", self.fps_edit)
        self.preview_form.addRow("Mirror:", self.mirror_box)
        self.preview_form.addRow("FaceMesh:", self.facemesh_box)
        self.preview_form.addRow("Draw landmarks:", self.landmarks_box)
        self.preview_form.addRow("Pupil overlay:", self.pupil_overlay_box)
        self._yolo_weights_label = QLabel("YOLO weights:")
        self.preview_form.addRow(self._yolo_weights_label, self._yolo_weights_row)
        self._exposure_label = QLabel("Daheng exposure (µs):")
        self._gain_label = QLabel("Daheng gain (dB):")
        self._roi_h_label = QLabel("Daheng ROI height (px):")
        self._roi_offset_y_label = QLabel("Daheng ROI offset Y (px):")
        self.preview_form.addRow(self._exposure_label, self.daheng_exposure_edit)
        self.preview_form.addRow(self._gain_label, self.daheng_gain_edit)
        self.preview_form.addRow(self._roi_h_label, self.daheng_roi_h_edit)
        self.preview_form.addRow(self._roi_offset_y_label, self.daheng_roi_offset_y_edit)

        preview_btns = QHBoxLayout()
        preview_btns.addWidget(self.btn_preview_start)
        preview_btns.addWidget(self.btn_preview_stop)

        preview_box = QGroupBox("Live Preview")
        pv_layout = QVBoxLayout()
        pv_layout.addLayout(self.preview_form)
        pv_layout.addLayout(preview_btns)
        pv_layout.addWidget(self.preview_status)
        pv_layout.addWidget(self.video_label)
        preview_box.setLayout(pv_layout)

        # Apply initial visibility
        self._on_backend_changed(1)
        self._on_pupil_overlay_changed(0)

        # --- Pipeline UI ---
        self.sessions_root = QLineEdit("sessions")
        btn_browse_root = QPushButton("Browse...")
        btn_browse_root.clicked.connect(self.pick_sessions_root)
        root_row = QHBoxLayout()
        root_row.addWidget(self.sessions_root)
        root_row.addWidget(btn_browse_root)

        self.session_path = QLineEdit("")
        btn_pick_session = QPushButton("Select session...")
        btn_pick_session.clicked.connect(self.pick_session_folder)
        sess_row = QHBoxLayout()
        sess_row.addWidget(self.session_path)
        sess_row.addWidget(btn_pick_session)

        self.hold_edit = QLineEdit("4.0")
        self.inter_edit = QLineEdit("0.25")
        self.radius_edit = QLineEdit("20")

        self.ear_thr_edit = QLineEdit("0.20")
        self.min_frames_edit = QLineEdit("6")

        self.min_conf_pupil_edit = QLineEdit("0.25")
        self.min_conf_calib_edit = QLineEdit("0.30")
        self.degree_edit = QLineEdit("2")

        # Pupil detector selector for pipeline
        self.pipe_detector_box = QComboBox()
        self.pipe_detector_box.addItems(["baseline", "yolo"])
        self.pipe_detector_box.setCurrentIndex(1)  # default: YOLO
        self.pipe_detector_box.currentIndexChanged.connect(self._on_pipe_detector_changed)

        default_weights = str(
            Path(__file__).parent.parent /
            "runs/segment/pupil_seg_v2_multiuser/weights/best.pt"
        )
        self.pipe_yolo_weights_edit = QLineEdit(default_weights)
        btn_browse_pipe_weights = QPushButton("...")
        btn_browse_pipe_weights.setFixedWidth(32)
        btn_browse_pipe_weights.clicked.connect(self._browse_pipe_yolo_weights)
        pipe_weights_row = QHBoxLayout()
        pipe_weights_row.addWidget(self.pipe_yolo_weights_edit)
        pipe_weights_row.addWidget(btn_browse_pipe_weights)
        self._pipe_yolo_weights_label = QLabel("YOLO weights:")

        pipe_form = QFormLayout()
        pipe_form.addRow("Sessions root:", root_row)
        pipe_form.addRow("Selected session:", sess_row)
        pipe_form.addRow("Protocol hold (s):", self.hold_edit)
        pipe_form.addRow("Protocol inter (s):", self.inter_edit)
        pipe_form.addRow("Protocol dot radius:", self.radius_edit)

        pipe_form.addRow("Blink EAR threshold:", self.ear_thr_edit)
        pipe_form.addRow("Blink min frames:", self.min_frames_edit)

        pipe_form.addRow("Pupil detector:", self.pipe_detector_box)
        pipe_form.addRow(self._pipe_yolo_weights_label, pipe_weights_row)
        pipe_form.addRow("Pupil min conf:", self.min_conf_pupil_edit)
        pipe_form.addRow("Calib min conf:", self.min_conf_calib_edit)
        pipe_form.addRow("Calib degree:", self.degree_edit)

        self.btn_record_run = QPushButton("🔴  Record session + run pipeline")
        self.btn_rerun = QPushButton("▶  Re-run pipeline (selected session)")
        self.btn_view = QPushButton("📊  Open Session Viewer")
        self.btn_realtime = QPushButton("👁  Open Realtime Tracker")

        self.btn_record_run.clicked.connect(self.on_record_and_run)
        self.btn_rerun.clicked.connect(self.on_rerun_pipeline)
        self.btn_view.clicked.connect(self.on_open_viewer)
        self.btn_realtime.clicked.connect(self.on_open_realtime_tracker)

        pipe_btns = QVBoxLayout()
        row1 = QHBoxLayout()
        row1.addWidget(self.btn_record_run)
        row1.addWidget(self.btn_rerun)
        row2 = QHBoxLayout()
        row2.addWidget(self.btn_view)
        row2.addWidget(self.btn_realtime)
        pipe_btns.addLayout(row1)
        pipe_btns.addLayout(row2)

        self.log_box = QTextEdit()
        self.log_box.setReadOnly(True)

        pipeline_box = QGroupBox("Pipeline")
        pl_layout = QVBoxLayout()
        pl_layout.addLayout(pipe_form)
        pl_layout.addLayout(pipe_btns)
        pl_layout.addWidget(QLabel("Log:"))
        pl_layout.addWidget(self.log_box)
        pipeline_box.setLayout(pl_layout)

        # --- Main layout ---
        main_layout = QHBoxLayout()
        main_layout.addWidget(preview_box, 2)
        main_layout.addWidget(pipeline_box, 1)
        self.setLayout(main_layout)

        self.preview_worker: Optional[PreviewWorker] = None
        self.task_worker: Optional[TaskWorker] = None

        self._on_pipe_detector_changed(1)  # default: yolo

    # ---------- Backend visibility ----------
    def _on_backend_changed(self, index: int) -> None:
        is_daheng = (self.backend_box.currentText() == "daheng")
        for w in [self.daheng_exposure_edit, self._exposure_label,
                  self.daheng_gain_edit, self._gain_label,
                  self.daheng_roi_h_edit, self._roi_h_label,
                  self.daheng_roi_offset_y_edit, self._roi_offset_y_label]:
            w.setVisible(is_daheng)
        # For Daheng, width/height show the native sensor resolution (read-only display)
        self.width_edit.setReadOnly(is_daheng)
        self.height_edit.setReadOnly(is_daheng)
        self.fps_edit.setEnabled(True)
        # gxipy is 1-based; OpenCV is 0-based — set sensible defaults
        if is_daheng and self.camera_edit.text() == "0":
            self.camera_edit.setText("1")
            self.width_edit.setText("1440")
            self.height_edit.setText("1080")
            self.fps_edit.setText("220")
        elif not is_daheng and self.camera_edit.text() == "1":
            self.camera_edit.setText("0")
            self.width_edit.setText("1280")
            self.height_edit.setText("720")
            self.fps_edit.setText("120")

    def _on_pipe_detector_changed(self, index: int) -> None:
        is_yolo = (self.pipe_detector_box.currentText() == "yolo")
        self.pipe_yolo_weights_edit.setVisible(is_yolo)
        self._pipe_yolo_weights_label.setVisible(is_yolo)

    def _browse_pipe_yolo_weights(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Select YOLO weights", "", "PyTorch weights (*.pt)")
        if path:
            self.pipe_yolo_weights_edit.setText(path)

    def _on_pupil_overlay_changed(self, index: int) -> None:
        show = (self.pupil_overlay_box.currentIndex() == 1)
        self.yolo_weights_edit.setVisible(show)
        self._yolo_weights_label.setVisible(show)

    def _browse_yolo_weights(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Select YOLO weights", "", "PyTorch weights (*.pt)")
        if path:
            self.yolo_weights_edit.setText(path)

    def _get_preview_config(self) -> PreviewConfig:
        show_pupil = (self.pupil_overlay_box.currentIndex() == 1)
        is_daheng = (self.backend_box.currentText() == "daheng")
        roi_h = int(self.daheng_roi_h_edit.text() or "0") if is_daheng else 0
        roi_oy = int(self.daheng_roi_offset_y_edit.text() or "0") if is_daheng else 0
        run_fm = (self.facemesh_box.currentIndex() == 0)
        return PreviewConfig(
            camera_index=int(self.camera_edit.text()),
            width=int(self.width_edit.text()),
            height=int(self.height_edit.text()),
            fps=float(self.fps_edit.text()),
            mirror=(self.mirror_box.currentIndex() == 0),
            draw_landmarks=(self.landmarks_box.currentIndex() == 1),
            camera_backend=self.backend_box.currentText(),
            daheng_exposure=float(self.daheng_exposure_edit.text()),
            daheng_gain=float(self.daheng_gain_edit.text()),
            daheng_roi_width=0,
            daheng_roi_height=roi_h,
            daheng_roi_offset_x=0,
            daheng_roi_offset_y=roi_oy,
            run_facemesh=run_fm,
            show_pupil=show_pupil,
            yolo_weights=self.yolo_weights_edit.text().strip() if show_pupil else "",
        )

    # ---------- Logging helpers ----------
    def log(self, s: str):
        self.log_box.append(s)

    def on_task_error(self, msg: str):
        self.log(f"[ERROR] {msg}")
        QMessageBox.critical(self, "Error", msg)

    def start_task(self, fn: Callable[[Callable[[str], None]], None]):
        if self.task_worker is not None and self.task_worker.isRunning():
            QMessageBox.warning(self, "Busy", "A task is already running.")
            return
        self.task_worker = TaskWorker(fn)
        self.task_worker.log.connect(self.log)
        self.task_worker.error.connect(self.on_task_error)
        self.task_worker.done.connect(lambda: self.log("[OK] Done"))
        self.task_worker.start()

    # ---------- Preview ----------
    def start_preview(self):
        if self.preview_worker is not None:
            return
        try:
            cfg = self._get_preview_config()
        except ValueError:
            QMessageBox.warning(self, "Bad input", "Please enter valid numeric values.")
            return

        self.preview_worker = PreviewWorker(cfg)
        self.preview_worker.frame_ready.connect(self.on_preview_frame)
        self.preview_worker.status_ready.connect(self.on_preview_status)
        self.preview_worker.start()

        self.btn_preview_start.setEnabled(False)
        self.btn_preview_stop.setEnabled(True)
        self.preview_status.setText("Status: starting...")

    def stop_preview(self):
        if self.preview_worker is None:
            return
        self.preview_worker.stop()
        self.preview_worker.wait(2000)
        self.preview_worker = None
        self.btn_preview_start.setEnabled(True)
        self.btn_preview_stop.setEnabled(False)
        self.preview_status.setText("Status: stopped")

    def on_preview_status(self, s: str):
        self.preview_status.setText(s)

    def on_preview_frame(self, img: QImage):
        pix = QPixmap.fromImage(img)
        pix = pix.scaled(self.video_label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
        self.video_label.setPixmap(pix)

    # ---------- File pickers ----------
    def pick_sessions_root(self):
        folder = QFileDialog.getExistingDirectory(self, "Select sessions root")
        if folder:
            self.sessions_root.setText(folder)

    def pick_session_folder(self):
        folder = QFileDialog.getExistingDirectory(self, "Select a session folder")
        if folder:
            self.session_path.setText(folder)

    def _get_session_dir(self) -> str:
        s = self.session_path.text().strip()
        if not s:
            raise RuntimeError("Select a session folder first.")
        return s

    # ---------- Pipeline helpers ----------
    def _collect_params(self) -> dict:
        is_yolo = (self.pipe_detector_box.currentText() == "yolo")
        is_daheng = (self.backend_box.currentText() == "daheng")
        roi_h = int(self.daheng_roi_h_edit.text() or "0") if is_daheng else 0
        roi_oy = int(self.daheng_roi_offset_y_edit.text() or "0") if is_daheng else 0
        return dict(
            camera=int(self.camera_edit.text()),
            width=int(self.width_edit.text()),
            height=int(self.height_edit.text()),
            fps=float(self.fps_edit.text()),
            hold=float(self.hold_edit.text()),
            inter=float(self.inter_edit.text()),
            radius=int(self.radius_edit.text()),
            backend=self.backend_box.currentText(),
            daheng_exposure=float(self.daheng_exposure_edit.text()),
            daheng_gain=float(self.daheng_gain_edit.text()),
            daheng_roi_width=0,
            daheng_roi_height=roi_h,
            daheng_roi_offset_x=0,
            daheng_roi_offset_y=roi_oy,
            ear_thr=float(self.ear_thr_edit.text()),
            min_frames=int(self.min_frames_edit.text()),
            min_conf_pupil=float(self.min_conf_pupil_edit.text()),
            min_conf_calib=float(self.min_conf_calib_edit.text()),
            degree=int(self.degree_edit.text()),
            detector=self.pipe_detector_box.currentText(),
            yolo_weights=self.pipe_yolo_weights_edit.text().strip() if is_yolo else "",
        )

    def _run_full_pipeline(self, session_dir: str, p: dict, log) -> None:
        log("[1/5] Extracting blinks...")
        extract_blinks(session_dir=session_dir, ear_threshold=p["ear_thr"],
                       min_frames=p["min_frames"], save_ear=True,
                       stride=1, n_workers=4, log=log)
        log("[2/5] Extracting pupil...")
        extract_pupil(
            session_dir=session_dir,
            min_conf=p["min_conf_pupil"],
            detector_name=p.get("detector", "baseline"),
            yolo_weights_path=p.get("yolo_weights") or None,
            stride=1,
            n_workers=4,
            log=log,
        )
        log("[3/5] Calibrating PoG...")
        calibrate_pog(session_dir=session_dir, min_conf=p["min_conf_calib"],
                      degree=p["degree"], log=log)
        log("[4/5] Extracting gaze events...")
        extract_gaze_events(session_dir=session_dir, min_conf=p["min_conf_calib"], log=log)
        log("[5/5] Generating report...")
        generate_session_report(session_dir=session_dir, min_conf=p["min_conf_calib"], log=log)

    # ---------- Pipeline actions ----------
    def on_record_and_run(self):
        out_root = self.sessions_root.text().strip() or str(Path(__file__).parent / "sessions")
        try:
            p = self._collect_params()
        except ValueError:
            QMessageBox.warning(self, "Bad input", "Check numeric fields.")
            return

        def task(log):
            log("[Protocol] Creating session...")
            session = create_session(out_root)
            log(f"[Session] {session.session_id}")
            log(f"[Path] {session.session_dir}")

            cam_source = create_camera_source(
                backend=p["backend"], camera_index=p["camera"],
                width=p["width"], height=p["height"], fps=p["fps"],
                daheng_exposure=p["daheng_exposure"], daheng_gain=p["daheng_gain"],
                daheng_roi_width=p["daheng_roi_width"],
                daheng_roi_height=p["daheng_roi_height"],
                daheng_roi_offset_x=p["daheng_roi_offset_x"],
                daheng_roi_offset_y=p["daheng_roi_offset_y"],
            )
            rec = SessionRecorder(
                session_id=session.session_id,
                video_path=session.video_path,
                frames_csv_path=session.frames_csv_path,
                camera_index=p["camera"], width=p["width"], height=p["height"],
                fps=p["fps"], mirror=True, camera_source=cam_source,
            )
            log(f"[Record] Starting (backend={p['backend']})...")
            rec.start()

            log("[Protocol] Running targets (SPACE to start, ESC to abort)...")
            protocol_info = run_targets_task(
                targets_csv_path=session.targets_csv_path,
                screen_w=0, screen_h=0,
                hold_s=p["hold"], inter_s=p["inter"], radius_px=p["radius"],
                full_screen=True,
            )

            log("[Record] Stopping...")
            rec.stop()
            rec.write_metadata(session.metadata_json_path,
                               extra={"protocol": {"name": "13-point targets", **protocol_info}})
            log("[Record] Done. Running pipeline...")

            self.session_path.setText(str(session.session_dir))
            self._run_full_pipeline(str(session.session_dir), p, log)

        self.start_task(task)

    def on_rerun_pipeline(self):
        try:
            session_dir = self._get_session_dir()
            p = self._collect_params()
        except Exception as e:
            QMessageBox.warning(self, "Input error", str(e))
            return

        def task(log):
            self._run_full_pipeline(session_dir, p, log)

        self.start_task(task)

    def closeEvent(self, event):
        self.stop_preview()
        event.accept()

    def on_open_viewer(self):
        session_dir = self.session_path.text().strip()
        if not session_dir:
            QMessageBox.warning(self, "No session", "Select or create a session first.")
            return
        self.viewer = SessionViewer(session_dir=session_dir)
        self.viewer.resize(1400, 800)
        self.viewer.show()

    def on_open_realtime_tracker(self):
        session_dir = self.session_path.text().strip()
        if not session_dir:
            QMessageBox.warning(self, "No session", "Select a calibrated session first.")
            return
        calibration_json = Path(session_dir) / "calibration.json"
        if not calibration_json.exists():
            QMessageBox.warning(self, "No calibration", "Run Calibrate PoG for this session first.")
            return

        self.realtime_window = RealtimeTrackerWindow(
            session_dir=session_dir,
            camera_index=int(self.camera_edit.text()),
            width=int(self.width_edit.text()),
            height=int(self.height_edit.text()),
            fps=float(self.fps_edit.text()),
            camera_backend=self.backend_box.currentText(),
            daheng_exposure=float(self.daheng_exposure_edit.text()),
            daheng_gain=float(self.daheng_gain_edit.text()),
        )
        self.realtime_window.resize(1500, 820)
        self.realtime_window.show()


def main():
    app = QApplication(sys.argv)
    w = MainWindow()
    w.resize(1400, 800)
    w.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
