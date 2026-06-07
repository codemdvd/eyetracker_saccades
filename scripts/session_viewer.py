from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np
import pandas as pd

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QImage, QPixmap, QPainter, QPen
from PySide6.QtWidgets import (
    QApplication,
    QWidget,
    QLabel,
    QPushButton,
    QHBoxLayout,
    QVBoxLayout,
    QFileDialog,
    QSlider,
    QCheckBox,
    QMessageBox,
    QGroupBox,
)

from eye_tracker.vision.eye_roi import FaceMeshEyeROI
from eye_tracker.analysis import VALIDATION_PHASE, ensure_targets_phase


def cv_to_qimage(bgr: np.ndarray) -> QImage:
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return QImage(
        rgb.data, rgb.shape[1], rgb.shape[0], rgb.strides[0], QImage.Format_RGB888
    ).copy()


class ScreenView(QWidget):
    """Draws targets + current PoG point + active target + error in screen coordinates."""

    def __init__(self) -> None:
        super().__init__()
        self.setMinimumSize(420, 300)

        self.targets: Optional[pd.DataFrame] = None
        self.pog_x: Optional[float] = None
        self.pog_y: Optional[float] = None
        self.screen_w: Optional[int] = None
        self.screen_h: Optional[int] = None

        self.active_target_x: Optional[float] = None
        self.active_target_y: Optional[float] = None
        self.active_target_phase: Optional[str] = None
        self.err_px: Optional[float] = None

    def set_targets(self, df_targets: Optional[pd.DataFrame]) -> None:
        self.targets = ensure_targets_phase(df_targets) if df_targets is not None else None
        if df_targets is not None and len(df_targets) > 0:
            self.screen_w = int(df_targets["screen_w"].iloc[0])
            self.screen_h = int(df_targets["screen_h"].iloc[0])
        else:
            self.screen_w = None
            self.screen_h = None
        self.update()

    def set_pog(self, x: Optional[float], y: Optional[float]) -> None:
        self.pog_x = x
        self.pog_y = y
        self.update()

    def set_active_target(
        self, x: Optional[float], y: Optional[float], phase: Optional[str], err_px: Optional[float]
    ) -> None:
        self.active_target_x = x
        self.active_target_y = y
        self.active_target_phase = phase
        self.err_px = err_px
        self.update()

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        if not p.isActive():
            return

        p.setRenderHint(QPainter.Antialiasing, True)
        p.fillRect(self.rect(), Qt.white)

        if not self.screen_w or not self.screen_h:
            p.setPen(QPen(Qt.black, 2))
            p.drawText(self.rect(), Qt.AlignCenter, "No targets.csv / screen size")
            return

        w = self.width()
        h = self.height()
        margin = 20
        area_w = w - 2 * margin
        area_h = h - 2 * margin
        if area_w <= 10 or area_h <= 10:
            return

        sx = area_w / self.screen_w
        sy = area_h / self.screen_h

        def map_xy(x, y):
            return (margin + x * sx, margin + y * sy)

        # border
        p.setPen(QPen(Qt.black, 2))
        p.drawRect(margin, margin, area_w, area_h)

        # all targets (grey)
        if self.targets is not None:
            for _, row in self.targets.iterrows():
                tx = float(row["x_px"])
                ty = float(row["y_px"])
                phase = str(row.get("phase", "calib"))
                px, py = map_xy(tx, ty)
                color = Qt.darkGreen if phase == VALIDATION_PHASE else Qt.gray
                p.setPen(QPen(color, 2))
                p.drawEllipse(int(px) - 5, int(py) - 5, 10, 10)

        # PoG (red)
        if (
            self.pog_x is not None
            and self.pog_y is not None
            and np.isfinite(self.pog_x)
            and np.isfinite(self.pog_y)
        ):
            px, py = map_xy(float(self.pog_x), float(self.pog_y))
            p.setPen(QPen(Qt.red, 3))
            p.drawLine(int(px) - 8, int(py), int(px) + 8, int(py))
            p.drawLine(int(px), int(py) - 8, int(px), int(py) + 8)
            p.drawEllipse(int(px) - 4, int(py) - 4, 8, 8)

        # active target (blue)
        if self.active_target_x is not None and self.active_target_y is not None:
            txp, typ = map_xy(float(self.active_target_x), float(self.active_target_y))
            color = Qt.darkGreen if self.active_target_phase == VALIDATION_PHASE else Qt.blue
            p.setPen(QPen(color, 3))
            p.drawEllipse(int(txp) - 8, int(typ) - 8, 16, 16)
            p.drawLine(int(txp) - 10, int(typ), int(txp) + 10, int(typ))
            p.drawLine(int(txp), int(typ) - 10, int(txp), int(typ) + 10)

        # error line + label
        if (
            self.active_target_x is not None
            and self.active_target_y is not None
            and self.pog_x is not None
            and self.pog_y is not None
            and np.isfinite(self.pog_x)
            and np.isfinite(self.pog_y)
            and self.active_target_phase == VALIDATION_PHASE
        ):
            px, py = map_xy(float(self.pog_x), float(self.pog_y))
            txp, typ = map_xy(float(self.active_target_x), float(self.active_target_y))
            p.setPen(QPen(Qt.darkMagenta, 2))
            p.drawLine(int(px), int(py), int(txp), int(typ))
            if self.err_px is not None:
                p.setPen(QPen(Qt.black, 2))
                p.drawText(margin, margin - 5, f"error: {self.err_px:.1f} px")


class SessionViewer(QWidget):
    def __init__(self, session_dir: Optional[str] = None) -> None:
        super().__init__()
        self.setWindowTitle("Session Viewer (ROI + Pupil + PoG)")

        self.session_dir: Optional[Path] = Path(session_dir) if session_dir else None

        # --- UI: video + controls ---
        self.video_label = QLabel("Video")
        self.video_label.setAlignment(Qt.AlignCenter)
        self.video_label.setMinimumSize(900, 520)

        self.btn_open = QPushButton("Open session folder…")
        self.btn_play = QPushButton("Play")
        self.btn_pause = QPushButton("Pause")
        self.btn_pause.setEnabled(False)

        self.slider = QSlider(Qt.Horizontal)
        self.slider.setMinimum(0)
        self.slider.setValue(0)

        self.chk_roi = QCheckBox("Show ROI (FaceMesh)")
        self.chk_roi.setChecked(True)

        self.chk_pupil = QCheckBox("Show pupil point (pupil.csv)")
        self.chk_pupil.setChecked(True)

        self.chk_pog = QCheckBox("Show PoG on screen (pog.csv)")
        self.chk_pog.setChecked(True)

        self.info = QLabel("No session loaded")

        self.btn_open.clicked.connect(self.pick_session)
        self.btn_play.clicked.connect(self.play)
        self.btn_pause.clicked.connect(self.pause)
        self.slider.valueChanged.connect(self.on_seek)

        # --- UI: right side (screen + ROI previews) ---
        self.screen_view = ScreenView()

        self.roi_left_label = QLabel("Left eye ROI")
        self.roi_left_label.setAlignment(Qt.AlignCenter)
        self.roi_left_label.setMinimumSize(200, 120)

        self.roi_right_label = QLabel("Right eye ROI")
        self.roi_right_label.setAlignment(Qt.AlignCenter)
        self.roi_right_label.setMinimumSize(200, 120)

        # Layout boxes
        left_box = QGroupBox("Video + overlays")
        left_layout = QVBoxLayout()
        left_layout.addWidget(self.video_label)
        left_layout.addWidget(self.slider)

        controls = QHBoxLayout()
        controls.addWidget(self.btn_open)
        controls.addStretch(1)
        controls.addWidget(self.btn_play)
        controls.addWidget(self.btn_pause)
        left_layout.addLayout(controls)

        toggles = QHBoxLayout()
        toggles.addWidget(self.chk_roi)
        toggles.addWidget(self.chk_pupil)
        toggles.addWidget(self.chk_pog)
        left_layout.addLayout(toggles)

        left_layout.addWidget(self.info)
        left_box.setLayout(left_layout)

        right_box = QGroupBox("Screen view (targets + PoG)")
        right_layout = QVBoxLayout()
        right_layout.addWidget(self.screen_view)

        right_layout.addWidget(QLabel("Left ROI (with pupil)"))
        right_layout.addWidget(self.roi_left_label)
        right_layout.addWidget(QLabel("Right ROI (with pupil)"))
        right_layout.addWidget(self.roi_right_label)

        right_box.setLayout(right_layout)

        main = QHBoxLayout()
        main.addWidget(left_box, 3)
        main.addWidget(right_box, 1)
        self.setLayout(main)

        # Playback state
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.on_tick)
        self.play_fps = 30  # GUI display rate (Hz)
        self.recording_fps = 30.0  # actual camera FPS — updated in load_session

        # Data
        self.cap: Optional[cv2.VideoCapture] = None
        self.frames_df: Optional[pd.DataFrame] = None
        self.pupil_df: Optional[pd.DataFrame] = None
        self.pog_df: Optional[pd.DataFrame] = None
        self.targets_df: Optional[pd.DataFrame] = None
        self.quality_df: Optional[pd.DataFrame] = None

        self.fm_roi = FaceMeshEyeROI()

        if self.session_dir:
            self.load_session(self.session_dir)

    def closeEvent(self, event) -> None:
        self.pause()
        if self.cap is not None:
            self.cap.release()
        self.fm_roi.close()
        event.accept()

    def pick_session(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Select a session folder")
        if folder:
            self.load_session(Path(folder))

    def load_session(self, session_dir: Path) -> None:
        video = session_dir / "video.mp4"
        frames = session_dir / "frames.csv"

        if not video.exists() or not frames.exists():
            QMessageBox.warning(
                self, "Invalid session", "Session must contain video.mp4 and frames.csv"
            )
            return

        if self.cap is not None:
            self.cap.release()

        self.session_dir = session_dir
        self.cap = cv2.VideoCapture(str(video))
        if not self.cap.isOpened():
            QMessageBox.critical(self, "Error", f"Cannot open video: {video}")
            return

        n_video = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

        self.frames_df = pd.read_csv(frames)

        # Determine actual recording FPS from metadata.json (measured from frames.csv timestamps)
        meta = session_dir / "metadata.json"
        if meta.exists():
            import json
            m = json.loads(meta.read_text())
            self.recording_fps = float(
                m.get("capture", {}).get("measured_fps_median") or
                m.get("capture", {}).get("measured_fps_mean") or
                m.get("reported_fps") or 30.0
            )
        else:
            # Fallback: estimate from frames.csv timestamps
            t = pd.to_numeric(self.frames_df.get("t_capture_s"), errors="coerce").dropna()
            if len(t) > 10:
                self.recording_fps = float((len(t) - 1) / (t.iloc[-1] - t.iloc[0]))
            else:
                self.recording_fps = 30.0
        self.recording_fps = max(1.0, self.recording_fps)

        # optional files
        self.pupil_df = None
        self.pog_df = None
        self.targets_df = None
        self.quality_df = None

        p = session_dir / "pupil.csv"
        if p.exists():
            self.pupil_df = pd.read_csv(p)

        g = session_dir / "pog.csv"
        if g.exists():
            self.pog_df = pd.read_csv(g)

        t = session_dir / "targets.csv"
        if t.exists():
            self.targets_df = ensure_targets_phase(pd.read_csv(t))

        q = session_dir / "quality.csv"
        if q.exists():
            self.quality_df = pd.read_csv(q)
        self.screen_view.set_targets(self.targets_df)

        n = min(n_video if n_video > 0 else len(self.frames_df), len(self.frames_df))
        self.slider.setMaximum(max(0, n - 1))
        self.slider.setValue(0)

        self.info.setText(
            f"Session: {session_dir.name} | frames(video)={n_video} | frames(csv)={len(self.frames_df)} | "
            f"pupil={'yes' if self.pupil_df is not None else 'no'} | "
            f"pog={'yes' if self.pog_df is not None else 'no'} | "
            f"quality={'yes' if self.quality_df is not None else 'no'}"
        )
        self.render_frame(0)

    def play(self) -> None:
        if self.cap is None:
            return
        self.btn_play.setEnabled(False)
        self.btn_pause.setEnabled(True)
        self.timer.start(int(1000 / self.play_fps))

    def pause(self) -> None:
        self.timer.stop()
        self.btn_play.setEnabled(True)
        self.btn_pause.setEnabled(False)

    def on_tick(self) -> None:
        i = self.slider.value()
        if i >= self.slider.maximum():
            self.pause()
            return
        step = max(1, round(self.recording_fps / self.play_fps))
        self.slider.setValue(min(i + step, self.slider.maximum()))

    def on_seek(self, i: int) -> None:
        self.render_frame(i)

    def get_active_target(self, t_capture: float):
        if self.targets_df is None:
            return None, None, None, None
        df = self.targets_df
        hit = df[(df["t_start_s"] <= t_capture) & (t_capture <= df["t_end_s"])]
        if len(hit) == 0:
            return None, None, None, None
        row = hit.iloc[0]
        tx = float(row["x_px"])
        ty = float(row["y_px"])
        phase = str(row.get("phase", "calib"))
        tid = int(row.get("target_id", -1))
        return tx, ty, phase, tid

    def _set_saved_roi_overlay(self, frame: np.ndarray, pupil_row: Optional[pd.Series]) -> None:
        if pupil_row is None:
            return
        keys = ["eye_x0", "eye_y0", "eye_w", "eye_h"]
        if not all(pd.notna(pupil_row.get(k)) for k in keys):
            return
        x0 = int(float(pupil_row["eye_x0"]))
        y0 = int(float(pupil_row["eye_y0"]))
        w = int(float(pupil_row["eye_w"]))
        h = int(float(pupil_row["eye_h"]))
        if w <= 0 or h <= 0:
            return
        cv2.rectangle(frame, (x0, y0), (x0 + w, y0 + h), (0, 200, 255), 2)

    def _set_roi_preview(self, label: QLabel, eye_roi, pupil_xy_full: Optional[Tuple[float, float]]) -> None:
        if eye_roi is None:
            label.setText("N/A")
            label.setPixmap(QPixmap())
            return

        roi = eye_roi.roi_bgr.copy()

        # Draw pupil inside ROI if provided and falls inside this ROI
        if pupil_xy_full is not None:
            px, py = pupil_xy_full
            rx = int(px - eye_roi.x0)
            ry = int(py - eye_roi.y0)
            if 0 <= rx < roi.shape[1] and 0 <= ry < roi.shape[0]:
                cv2.circle(roi, (rx, ry), 6, (0, 0, 255), -1)          # red filled dot
                cv2.circle(roi, (rx, ry), 10, (255, 255, 255), 2)     # white ring

        roi_resized = cv2.resize(roi, (200, 120), interpolation=cv2.INTER_AREA)
        label.setPixmap(QPixmap.fromImage(cv_to_qimage(roi_resized)))

    def render_frame(self, i: int) -> None:
        if self.cap is None or self.frames_df is None:
            return

        self.cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ret, frame = self.cap.read()
        if not ret or frame is None:
            return

        # Extract ROIs from FaceMesh (for overlay and ROI previews)
        left_roi = None
        right_roi = None
        if self.chk_roi.isChecked():
            left_roi, right_roi = self.fm_roi.extract_eyes(frame)
            for eye_roi in (left_roi, right_roi):
                if eye_roi is None:
                    continue
                cv2.rectangle(
                    frame,
                    (eye_roi.x0, eye_roi.y0),
                    (eye_roi.x1, eye_roi.y1),
                    (0, 255, 0),
                    2,
                )
        else:
            # still need ROI previews? if ROI checkbox off, we won't compute them
            left_roi, right_roi = None, None

        # Pupil from pupil.csv (full-frame coords)
        pupil_xy_full: Optional[Tuple[float, float]] = None
        pupil_eye: Optional[str] = None
        selected_eye: Optional[str] = None
        pupil_conf: Optional[float] = None
        pupil_ok = 0
        pupil_u = None
        pupil_v = None
        pupil_row: Optional[pd.Series] = None

        if self.pupil_df is not None and int(i) < len(self.pupil_df):
            row = self.pupil_df.iloc[int(i)]
            pupil_row = row
            pupil_ok = int(row.get("ok", 0))
            pupil_eye = row.get("eye", None)
            selected_eye = row.get("selected_eye", pupil_eye)
            pupil_conf = float(row.get("conf", 0.0)) if pd.notna(row.get("conf", None)) else 0.0
            pupil_u = float(row["pupil_u"]) if pd.notna(row.get("pupil_u")) else None
            pupil_v = float(row["pupil_v"]) if pd.notna(row.get("pupil_v")) else None

            if (
                pupil_ok == 1
                and pd.notna(row.get("pupil_x"))
                and pd.notna(row.get("pupil_y"))
                ):
                pupil_xy_full = (float(row["pupil_x"]), float(row["pupil_y"]))

        self._set_saved_roi_overlay(frame, pupil_row)

        # Video overlay: pupil point
        if self.chk_pupil.isChecked():
            if pupil_xy_full is not None:
                x = int(pupil_xy_full[0])
                y = int(pupil_xy_full[1])
                cv2.circle(frame, (x, y), 6, (0, 0, 255), -1)
                cv2.putText(
                    frame,
                    f"pupil conf={pupil_conf:.2f} eye={pupil_eye} selected={selected_eye}",
                    (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 255),
                    2,
                    cv2.LINE_AA,
                )
            else:
                cv2.putText(
                    frame,
                    f"pupil: not found selected={selected_eye}",
                    (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 255),
                    2,
                    cv2.LINE_AA,
                )

        # ROI previews: draw pupil inside ROI ONLY for the chosen eye in pupil.csv
        # (If pupil_eye is None or ROI not computed, you will just see raw ROI crops.)
        self._set_roi_preview(
            self.roi_left_label,
            left_roi,
            pupil_xy_full if (pupil_eye == "left") else None,
        )
        self._set_roi_preview(
            self.roi_right_label,
            right_roi,
            pupil_xy_full if (pupil_eye == "right") else None,
        )

        # Time
        t_capture = float(self.frames_df["t_capture_s"].iloc[int(i)])
        cv2.putText(
            frame,
            f"frame={i}  t={t_capture:.3f}s",
            (10, 90),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

        if pupil_u is not None and pupil_v is not None:
            cv2.putText(
                frame,
                f"pupil_u={pupil_u:.3f} pupil_v={pupil_v:.3f}",
                (10, 120),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )

        # Active target and PoG/error
        tx, ty, phase, tid = self.get_active_target(t_capture)

        cur_pog_x = None
        cur_pog_y = None
        err_px = None

        if self.chk_pog.isChecked() and self.pog_df is not None and int(i) < len(self.pog_df):
            pr = self.pog_df.iloc[int(i)]
            ok = int(pr.get("ok", 0))
            pog_x_key = "pog_x_display" if pd.notna(pr.get("pog_x_display")) else "pog_x"
            pog_y_key = "pog_y_display" if pd.notna(pr.get("pog_y_display")) else "pog_y"
            if ok == 1 and pd.notna(pr.get(pog_x_key)) and pd.notna(pr.get(pog_y_key)):
                cur_pog_x = float(pr[pog_x_key])
                cur_pog_y = float(pr[pog_y_key])
                if tx is not None and ty is not None and phase == VALIDATION_PHASE:
                    err_px = float(np.hypot(cur_pog_x - tx, cur_pog_y - ty))
                else:
                    err_px = None

        self.screen_view.set_pog(cur_pog_x, cur_pog_y)
        self.screen_view.set_active_target(tx, ty, phase, err_px)

        if tx is not None and ty is not None and err_px is not None:
            cv2.putText(
                frame,
                f"target err={err_px:.1f}px",
                (10, 150),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )

        quality_reason = None
        quality_ok = None
        if self.quality_df is not None and int(i) < len(self.quality_df):
            qr = self.quality_df.iloc[int(i)]
            quality_ok = int(qr.get("quality_ok", 0))
            quality_reason = str(qr.get("quality_reason", "unknown"))
        elif self.pog_df is not None and int(i) < len(self.pog_df):
            qr = self.pog_df.iloc[int(i)]
            quality_ok = int(qr.get("ok", 0))
            quality_reason = str(qr.get("quality_reason", "unknown"))

        if quality_reason is not None:
            cv2.putText(
                frame,
                f"quality={'OK' if quality_ok == 1 else 'BAD'} reason={quality_reason} phase={phase}",
                (10, 180),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )

        # Display frame in QLabel
        qimg = cv_to_qimage(frame)
        pix = QPixmap.fromImage(qimg).scaled(
            self.video_label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation
        )
        self.video_label.setPixmap(pix)


def main() -> None:
    app = QApplication(sys.argv)
    session = sys.argv[1] if len(sys.argv) > 1 else None
    w = SessionViewer(session_dir=session)
    w.resize(1400, 800)
    w.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
