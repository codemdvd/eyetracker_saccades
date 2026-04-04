from __future__ import annotations

import sys
import time
from dataclasses import dataclass

import cv2
import numpy as np
import mediapipe as mp

from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QApplication, QWidget, QLabel, QPushButton, QComboBox,
    QHBoxLayout, QVBoxLayout, QFormLayout, QLineEdit, QMessageBox
)

# Eye landmark sets for rough ROI boxes (same idea as in your pipeline)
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
    draw_landmarks: bool = True


class PreviewWorker(QThread):
    frame_ready = Signal(QImage)
    status_ready = Signal(str)

    def __init__(self, cfg: PreviewConfig):
        super().__init__()
        self.cfg = cfg
        self._stop = False

        self._mp_face_mesh = mp.solutions.face_mesh
        self._fm = self._mp_face_mesh.FaceMesh(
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

        # try set mode (camera may ignore)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, float(self.cfg.width))
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, float(self.cfg.height))
        cap.set(cv2.CAP_PROP_FPS, float(self.cfg.fps))

        actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        reported_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)

        t_prev = time.perf_counter()
        fps_smoothed = 0.0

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
                face_lms = res.multi_face_landmarks[0]  
                lm = face_lms.landmark

                # Eye ROI rectangles (as before)
                lx0, ly0, lx1, ly1 = bbox_from_landmarks(lm, LEFT_EYE_BOX, w, h, margin=0.35)
                rx0, ry0, rx1, ry1 = bbox_from_landmarks(lm, RIGHT_EYE_BOX, w, h, margin=0.35)
                cv2.rectangle(frame, (lx0, ly0), (lx1, ly1), (0, 255, 0), 2)
                cv2.rectangle(frame, (rx0, ry0), (rx1, ry1), (0, 255, 0), 2)

                # Draw ALL FaceMesh landmarks (468 points)
                if self.cfg.draw_landmarks:
                    for p in lm:
                        x = int(p.x * w)
                        y = int(p.y * h)
                        if 0 <= x < w and 0 <= y < h:
                            cv2.circle(frame, (x, y), 1, (0, 255, 255), -1)  # yellow points

            # overlay status text
            status = f"FACE: {'OK' if face_ok else 'LOST'} | FPS~{fps_smoothed:.1f} | mode={actual_w}x{actual_h} | reported_fps={reported_fps:.1f}"
            cv2.putText(frame, status, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
            self.status_ready.emit(status)

            # convert to QImage
            rgb2 = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            qimg = QImage(rgb2.data, rgb2.shape[1], rgb2.shape[0], rgb2.strides[0], QImage.Format_RGB888).copy()
            self.frame_ready.emit(qimg)

        cap.release()
        self._fm.close()


class PreviewWindow(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Eye Tracker Preview (FaceMesh)")

        self.video_label = QLabel("Preview")
        self.video_label.setAlignment(Qt.AlignCenter)
        self.video_label.setMinimumSize(960, 540)

        self.status_label = QLabel("Status: idle")

        self.camera_edit = QLineEdit("0")
        self.width_edit = QLineEdit("1280")
        self.height_edit = QLineEdit("720")
        self.fps_edit = QLineEdit("120")

        self.mirror_box = QComboBox()
        self.mirror_box.addItems(["Mirror ON", "Mirror OFF"])
        self.mirror_box.setCurrentIndex(0)

        self.landmarks_box = QComboBox()
        self.landmarks_box.addItems(["Landmarks ON", "Landmarks OFF"])
        self.landmarks_box.setCurrentIndex(0)

        form = QFormLayout()
        form.addRow("Camera index:", self.camera_edit)
        form.addRow("Width:", self.width_edit)
        form.addRow("Height:", self.height_edit)
        form.addRow("FPS (request):", self.fps_edit)
        form.addRow("Preview mirror:", self.mirror_box)
        form.addRow("Draw landmarks:", self.landmarks_box)

        self.btn_start = QPushButton("Start Preview")
        self.btn_stop = QPushButton("Stop")
        self.btn_stop.setEnabled(False)

        self.btn_start.clicked.connect(self.start_preview)
        self.btn_stop.clicked.connect(self.stop_preview)

        btns = QHBoxLayout()
        btns.addWidget(self.btn_start)
        btns.addWidget(self.btn_stop)

        layout = QVBoxLayout()
        layout.addLayout(form)
        layout.addLayout(btns)
        layout.addWidget(self.status_label)
        layout.addWidget(self.video_label)
        self.setLayout(layout)

        self.worker: PreviewWorker | None = None

    def start_preview(self):
        if self.worker is not None:
            return

        try:
            cfg = PreviewConfig(
                camera_index=int(self.camera_edit.text()),
                width=int(self.width_edit.text()),
                height=int(self.height_edit.text()),
                fps=float(self.fps_edit.text()),
                mirror=(self.mirror_box.currentIndex() == 0),
                draw_landmarks=(self.landmarks_box.currentIndex() == 0),
            )
        except ValueError:
            QMessageBox.warning(self, "Bad input", "Please enter valid numeric values.")
            return

        self.worker = PreviewWorker(cfg)
        self.worker.frame_ready.connect(self.on_frame)
        self.worker.status_ready.connect(self.on_status)
        self.worker.start()

        self.btn_start.setEnabled(False)
        self.btn_stop.setEnabled(True)
        self.status_label.setText("Status: starting...")

    def stop_preview(self):
        if self.worker is None:
            return
        self.worker.stop()
        self.worker.wait(2000)
        self.worker = None
        self.btn_start.setEnabled(True)
        self.btn_stop.setEnabled(False)
        self.status_label.setText("Status: stopped")

    def on_status(self, s: str):
        self.status_label.setText(s)

    def on_frame(self, img: QImage):
        pix = QPixmap.fromImage(img)
        pix = pix.scaled(self.video_label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
        self.video_label.setPixmap(pix)

    def closeEvent(self, event):
        self.stop_preview()
        event.accept()


def main():
    app = QApplication(sys.argv)
    w = PreviewWindow()
    w.resize(1100, 800)
    w.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()