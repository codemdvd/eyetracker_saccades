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

# --- Your project imports (pipelines + session/protocol) ---
from eye_tracker.io.session_layout import create_session
from eye_tracker.capture.recorder import SessionRecorder
from eye_tracker.protocol.targets import run_targets_task

from eye_tracker.pipelines.blinks import extract_blinks
from eye_tracker.pipelines.pupil import extract_pupil
from eye_tracker.pipelines.calibration import calibrate_pog

from session_viewer import SessionViewer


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
    draw_landmarks: bool = False  # default OFF for speed


class PreviewWorker(QThread):
    frame_ready = Signal(QImage)
    status_ready = Signal(str)

    def __init__(self, cfg: PreviewConfig):
        super().__init__()
        self.cfg = cfg
        self._stop = False

        self._fm = mp.solutions.face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )

    def stop(self):
        self._stop = True

    def run(self):
        cap = cv2.VideoCapture(self.cfg.camera_index, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap = cv2.VideoCapture(self.cfg.camera_index)

        if not cap.isOpened():
            self.status_ready.emit("ERROR: Cannot open camera")
            return

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, float(self.cfg.width))
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, float(self.cfg.height))
        cap.set(cv2.CAP_PROP_FPS, float(self.cfg.fps))

        actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        reported_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)

        t_prev = time.perf_counter()
        fps_smoothed = 0.0
        frame_i = 0

        while not self._stop:
            ret, frame = cap.read()
            if not ret or frame is None:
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
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            res = self._fm.process(rgb)

            face_ok = False
            if res.multi_face_landmarks:
                face_ok = True
                lm = res.multi_face_landmarks[0].landmark

                lx0, ly0, lx1, ly1 = bbox_from_landmarks(lm, LEFT_EYE_BOX, w, h, margin=0.35)
                rx0, ry0, rx1, ry1 = bbox_from_landmarks(lm, RIGHT_EYE_BOX, w, h, margin=0.35)
                cv2.rectangle(frame, (lx0, ly0), (lx1, ly1), (0, 255, 0), 2)
                cv2.rectangle(frame, (rx0, ry0), (rx1, ry1), (0, 255, 0), 2)

                if self.cfg.draw_landmarks:
                    # To keep it responsive, draw landmarks every 2nd frame
                    if frame_i % 2 == 0:
                        for p in lm:
                            x = int(p.x * w)
                            y = int(p.y * h)
                            if 0 <= x < w and 0 <= y < h:
                                cv2.circle(frame, (x, y), 1, (0, 255, 255), -1)

            status = (
                f"FACE: {'OK' if face_ok else 'LOST'} | FPS~{fps_smoothed:.1f} | "
                f"mode={actual_w}x{actual_h} | reported_fps={reported_fps:.1f}"
            )
            cv2.putText(frame, status, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                        (255, 255, 255), 2, cv2.LINE_AA)
            self.status_ready.emit(status)

            rgb2 = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            qimg = QImage(rgb2.data, rgb2.shape[1], rgb2.shape[0], rgb2.strides[0], QImage.Format_RGB888).copy()
            self.frame_ready.emit(qimg)

            frame_i += 1

        cap.release()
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

        self.camera_edit = QLineEdit("0")
        self.width_edit = QLineEdit("1280")
        self.height_edit = QLineEdit("720")
        self.fps_edit = QLineEdit("120")

        self.mirror_box = QComboBox()
        self.mirror_box.addItems(["Mirror ON", "Mirror OFF"])
        self.mirror_box.setCurrentIndex(0)

        self.landmarks_box = QComboBox()
        self.landmarks_box.addItems(["Landmarks OFF", "Landmarks ON"])
        self.landmarks_box.setCurrentIndex(0)

        self.btn_preview_start = QPushButton("Start Preview")
        self.btn_preview_stop = QPushButton("Stop Preview")
        self.btn_preview_stop.setEnabled(False)

        self.btn_preview_start.clicked.connect(self.start_preview)
        self.btn_preview_stop.clicked.connect(self.stop_preview)

        preview_form = QFormLayout()
        preview_form.addRow("Camera index:", self.camera_edit)
        preview_form.addRow("Width:", self.width_edit)
        preview_form.addRow("Height:", self.height_edit)
        preview_form.addRow("FPS (request):", self.fps_edit)
        preview_form.addRow("Mirror:", self.mirror_box)
        preview_form.addRow("Draw landmarks:", self.landmarks_box)

        preview_btns = QHBoxLayout()
        preview_btns.addWidget(self.btn_preview_start)
        preview_btns.addWidget(self.btn_preview_stop)

        preview_box = QGroupBox("Live Preview")
        pv_layout = QVBoxLayout()
        pv_layout.addLayout(preview_form)
        pv_layout.addLayout(preview_btns)
        pv_layout.addWidget(self.preview_status)
        pv_layout.addWidget(self.video_label)
        preview_box.setLayout(pv_layout)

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

        self.hold_edit = QLineEdit("1.2")
        self.inter_edit = QLineEdit("0.25")
        self.radius_edit = QLineEdit("20")

        self.ear_thr_edit = QLineEdit("0.20")
        self.min_frames_edit = QLineEdit("6")

        self.min_conf_pupil_edit = QLineEdit("0.25")
        self.min_conf_calib_edit = QLineEdit("0.30")
        self.degree_edit = QLineEdit("2")

        pipe_form = QFormLayout()
        pipe_form.addRow("Sessions root:", root_row)
        pipe_form.addRow("Selected session:", sess_row)
        pipe_form.addRow("Protocol hold (s):", self.hold_edit)
        pipe_form.addRow("Protocol inter (s):", self.inter_edit)
        pipe_form.addRow("Protocol dot radius:", self.radius_edit)

        pipe_form.addRow("Blink EAR threshold:", self.ear_thr_edit)
        pipe_form.addRow("Blink min frames:", self.min_frames_edit)

        pipe_form.addRow("Pupil min conf:", self.min_conf_pupil_edit)
        pipe_form.addRow("Calib min conf:", self.min_conf_calib_edit)
        pipe_form.addRow("Calib degree:", self.degree_edit)

        self.btn_run_protocol = QPushButton("Run protocol (record + targets)")
        self.btn_blinks = QPushButton("Extract blinks")
        self.btn_pupil = QPushButton("Extract pupil")
        self.btn_calib = QPushButton("Calibrate PoG")
        self.btn_view = QPushButton("Open Session Viewer")
        self.btn_view.clicked.connect(self.on_open_viewer)

        self.btn_run_protocol.clicked.connect(self.on_run_protocol)
        self.btn_blinks.clicked.connect(self.on_extract_blinks)
        self.btn_pupil.clicked.connect(self.on_extract_pupil)
        self.btn_calib.clicked.connect(self.on_calibrate)

        pipe_btns = QHBoxLayout()
        pipe_btns.addWidget(self.btn_run_protocol)
        pipe_btns.addWidget(self.btn_blinks)
        pipe_btns.addWidget(self.btn_pupil)
        pipe_btns.addWidget(self.btn_calib)
        pipe_btns.addWidget(self.btn_view)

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
            cfg = PreviewConfig(
                camera_index=int(self.camera_edit.text()),
                width=int(self.width_edit.text()),
                height=int(self.height_edit.text()),
                fps=float(self.fps_edit.text()),
                mirror=(self.mirror_box.currentIndex() == 0),
                draw_landmarks=(self.landmarks_box.currentIndex() == 1),
            )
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

    # ---------- Pipeline actions ----------
    def on_run_protocol(self):
        out_root = self.sessions_root.text().strip() or "sessions"
        try:
            camera = int(self.camera_edit.text())
            width = int(self.width_edit.text())
            height = int(self.height_edit.text())
            fps = float(self.fps_edit.text())
            hold = float(self.hold_edit.text())
            inter = float(self.inter_edit.text())
            radius = int(self.radius_edit.text())
        except ValueError:
            QMessageBox.warning(self, "Bad input", "Check numeric fields.")
            return

        def task(log):
            log("[Protocol] Creating session...")
            session = create_session(out_root)
            log(f"[Session] {session.session_id}")
            log(f"[Path] {session.session_dir}")

            rec = SessionRecorder(
                session_id=session.session_id,
                video_path=session.video_path,
                frames_csv_path=session.frames_csv_path,
                camera_index=camera,
                width=width,
                height=height,
                fps=fps,
                mirror=True,
            )
            log("[Protocol] Starting recorder...")
            rec.start()

            log("[Protocol] Running targets (SPACE to start, ESC to abort)...")
            protocol_info = run_targets_task(
                targets_csv_path=session.targets_csv_path,
                screen_w=0,
                screen_h=0,
                hold_s=hold,
                inter_s=inter,
                radius_px=radius,
                full_screen=True,
            )

            log("[Protocol] Stopping recorder...")
            rec.stop()

            rec.write_metadata(
                session.metadata_json_path,
                extra={"protocol": {"name": "13-point targets", **protocol_info}},
            )
            log("[Protocol] Wrote video/frames/targets/metadata.")
            # Update selected session in GUI (safe because Qt signals run in UI thread; we do direct set after task ends)
            self.session_path.setText(str(session.session_dir))

        self.start_task(task)

    def on_extract_blinks(self):
        try:
            session_dir = self._get_session_dir()
            ear_thr = float(self.ear_thr_edit.text())
            min_frames = int(self.min_frames_edit.text())
        except Exception as e:
            QMessageBox.warning(self, "Input error", str(e))
            return

        def task(log):
            extract_blinks(
                session_dir=session_dir,
                ear_threshold=ear_thr,
                min_frames=min_frames,
                save_ear=True,
                log=log,
            )

        self.start_task(task)

    def on_extract_pupil(self):
        try:
            session_dir = self._get_session_dir()
            min_conf = float(self.min_conf_pupil_edit.text())
        except Exception as e:
            QMessageBox.warning(self, "Input error", str(e))
            return

        def task(log):
            extract_pupil(session_dir=session_dir, min_conf=min_conf, log=log)

        self.start_task(task)

    def on_calibrate(self):
        try:
            session_dir = self._get_session_dir()
            min_conf = float(self.min_conf_calib_edit.text())
            degree = int(self.degree_edit.text())
        except Exception as e:
            QMessageBox.warning(self, "Input error", str(e))
            return

        def task(log):
            calibrate_pog(session_dir=session_dir, min_conf=min_conf, degree=degree, log=log)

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


def main():
    app = QApplication(sys.argv)
    w = MainWindow()
    w.resize(1400, 800)
    w.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()