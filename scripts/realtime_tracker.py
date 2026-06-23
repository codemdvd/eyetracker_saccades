from __future__ import annotations

import sys
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import pandas as pd
import torch

from PySide6.QtCore import Qt, QThread, Signal, QPointF
from PySide6.QtGui import (
    QColor, QFont, QImage, QPainter, QPen, QPixmap, QBrush,
)
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from eye_tracker.analysis import extract_frame_geometry_features, ensure_targets_phase
from eye_tracker.capture.camera_source import create_camera_source
from eye_tracker.pipelines.calibration import (
    DEFAULT_DISPLAY_RESET_GAP_S,
    DEFAULT_DISPLAY_SMOOTHING_TAU_S,
    load_calibration,
)
from eye_tracker.pupil import create_pupil_detector
from eye_tracker.vision.eye_roi import FaceMeshEyeROI


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def cv_to_qimage(bgr: np.ndarray) -> QImage:
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return QImage(
        rgb.data, rgb.shape[1], rgb.shape[0], rgb.strides[0], QImage.Format_RGB888
    ).copy()


# ─────────────────────────────────────────────────────────────────────────────
# Config
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class RealtimeTrackerConfig:
    session_dir: str
    camera_index: int = 1
    width: int = 1440
    height: int = 1080
    fps: float = 220.0
    mirror: bool = True
    camera_backend: str = "daheng"
    daheng_exposure: float = 2500.0
    daheng_gain: float = 18.0
    yolo_weights: str = ""


# ─────────────────────────────────────────────────────────────────────────────
# Gaze Screen Widget  ── live crosshair on a screen-space canvas
# ─────────────────────────────────────────────────────────────────────────────

TRAIL_LEN = 30   # number of past gaze points to draw as a fading trail


class GazeScreenWidget(QWidget):
    """
    Draws a representation of the physical screen and shows where the user is
    currently looking (in screen-pixel coordinates).

    Includes:
      • calibration target dots (grey = calib, green = val)
      • fading trail of the last TRAIL_LEN gaze positions
      • current gaze crosshair (large, cyan)
      • legend / no-data state
    """

    def __init__(self, parent: Optional[QWidget] = None, large: bool = False) -> None:
        super().__init__(parent)
        self._large = large
        self.setMinimumSize(380, 260)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

        self.screen_w: int = 1920
        self.screen_h: int = 1080
        self.targets_df: Optional[pd.DataFrame] = None
        self._status_text: str = ""

        self._trail: deque[tuple[float, float]] = deque(maxlen=TRAIL_LEN)
        self._current: Optional[tuple[float, float]] = None
        self._pupil_ok: bool = False

    # ── public API ────────────────────────────────────────────────────────────

    def set_targets(self, df: Optional[pd.DataFrame]) -> None:
        self.targets_df = ensure_targets_phase(df) if df is not None else None
        if self.targets_df is not None and not self.targets_df.empty:
            self.screen_w = max(1, int(self.targets_df["screen_w"].iloc[0]))
            self.screen_h = max(1, int(self.targets_df["screen_h"].iloc[0]))
        self.update()

    def set_status(self, text: str) -> None:
        self._status_text = text
        self.update()

    def update_gaze(self, pog_x: float, pog_y: float, pupil_ok: bool) -> None:
        self._pupil_ok = pupil_ok
        if pupil_ok and np.isfinite(pog_x) and np.isfinite(pog_y):
            self._current = (pog_x, pog_y)
            self._trail.append((pog_x, pog_y))
        else:
            self._current = None
        self.update()

    def reset(self) -> None:
        self._trail.clear()
        self._current = None
        self.update()

    # ── painting ──────────────────────────────────────────────────────────────

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        if not p.isActive():
            return
        p.setRenderHint(QPainter.Antialiasing, True)

        W, H = self.width(), self.height()
        scale = 4 if self._large else 1
        margin = 8 if self._large else 24

        # Background
        p.fillRect(0, 0, W, H, QColor(18, 18, 22) if self._large else QColor(30, 30, 35))

        # Screen area (proportional to actual screen aspect ratio)
        aspect = self.screen_w / max(self.screen_h, 1)
        area_w = W - 2 * margin
        area_h = H - 2 * margin
        if area_w / max(area_h, 1) > aspect:
            draw_h = area_h
            draw_w = int(draw_h * aspect)
        else:
            draw_w = area_w
            draw_h = int(draw_w / aspect)
        ox = margin + (area_w - draw_w) // 2
        oy = margin + (area_h - draw_h) // 2

        # Screen background
        bg_color = QColor(28, 28, 34) if self._large else QColor(245, 245, 250)
        p.fillRect(ox, oy, draw_w, draw_h, bg_color)

        # Screen border
        p.setPen(QPen(QColor(60, 90, 140) if self._large else QColor(100, 130, 180), 2))
        p.drawRect(ox, oy, draw_w, draw_h)

        def to_canvas(sx: float, sy: float) -> tuple[int, int]:
            cx = ox + int((sx / self.screen_w) * draw_w)
            cy = oy + int((sy / self.screen_h) * draw_h)
            return cx, cy

        # Calibration targets
        dot_r = 5 * scale
        if self.targets_df is not None:
            for _, row in self.targets_df.iterrows():
                tx, ty = to_canvas(float(row["x_px"]), float(row["y_px"]))
                phase = str(row.get("phase", "calib"))
                color = QColor(60, 180, 60, 180) if phase == "val" else QColor(80, 80, 100, 120)
                p.setPen(QPen(color, 1))
                p.setBrush(Qt.NoBrush)
                p.drawEllipse(tx - dot_r, ty - dot_r, 2 * dot_r, 2 * dot_r)

        # Fading trail
        trail = list(self._trail)
        n = len(trail)
        for i, (sx, sy) in enumerate(trail[:-1]):
            alpha = int(30 + 140 * (i / max(n - 1, 1)))
            cx, cy = to_canvas(sx, sy)
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(0, 200, 255, alpha))
            r = max(2 * scale, int(4 * scale * (i / max(n - 1, 1))))
            p.drawEllipse(cx - r, cy - r, 2 * r, 2 * r)

        # Current gaze crosshair
        if self._current is not None:
            gx, gy = to_canvas(*self._current)
            arm = 16 * scale
            ring = 10 * scale
            glow_w = 8 * scale
            line_w = max(2, 2 * scale)
            # outer glow
            p.setPen(QPen(QColor(0, 220, 255, 50), glow_w))
            p.drawLine(gx - arm - 4, gy, gx + arm + 4, gy)
            p.drawLine(gx, gy - arm - 4, gx, gy + arm + 4)
            # main crosshair
            p.setPen(QPen(QColor(0, 220, 255), line_w))
            p.drawLine(gx - arm, gy, gx - ring, gy)
            p.drawLine(gx + ring, gy, gx + arm, gy)
            p.drawLine(gx, gy - arm, gx, gy - ring)
            p.drawLine(gx, gy + ring, gx, gy + arm)
            # center circle
            p.setPen(QPen(QColor(0, 220, 255), line_w))
            p.setBrush(QColor(0, 220, 255, 40) if self._large else Qt.NoBrush)
            p.drawEllipse(gx - ring, gy - ring, 2 * ring, 2 * ring)
        else:
            p.setPen(QColor(100, 100, 110))
            font = QFont("Arial", 11 * scale)
            p.setFont(font)
            p.drawText(ox, oy, draw_w, draw_h, Qt.AlignCenter,
                       "No gaze\n(low pupil confidence)")

        # Status overlay (large mode only)
        if self._large and self._status_text:
            p.setPen(QColor(80, 130, 180))
            p.setFont(QFont("Arial", 14))
            p.drawText(12, H - 10, self._status_text)

        # ESC hint (large mode only)
        if self._large:
            p.setPen(QColor(60, 60, 70))
            p.setFont(QFont("Arial", 12))
            p.drawText(W - 130, H - 10, "ESC — закрыть")

        p.end()


# ─────────────────────────────────────────────────────────────────────────────
# Heatmap Widget
# ─────────────────────────────────────────────────────────────────────────────

class HeatmapView(QWidget):
    def __init__(self) -> None:
        super().__init__()
        self.setMinimumSize(200, 120)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.screen_w: int = 1920
        self.screen_h: int = 1080
        self.targets_df: Optional[pd.DataFrame] = None
        self.hist = np.zeros((64, 96), dtype=np.float32)
        self._current: Optional[tuple[float, float]] = None

    def set_targets(self, df: Optional[pd.DataFrame]) -> None:
        self.targets_df = ensure_targets_phase(df) if df is not None else None
        if self.targets_df is not None and not self.targets_df.empty:
            self.screen_w = max(1, int(self.targets_df["screen_w"].iloc[0]))
            self.screen_h = max(1, int(self.targets_df["screen_h"].iloc[0]))
        self.update()

    def reset(self) -> None:
        self.hist[:] = 0.0
        self._current = None
        self.update()

    def add_sample(self, pog_x: float, pog_y: float) -> None:
        if not np.isfinite(pog_x) or not np.isfinite(pog_y):
            self._current = None
            self.update()
            return
        self._current = (pog_x, pog_y)
        if 0.0 <= pog_x <= self.screen_w and 0.0 <= pog_y <= self.screen_h:
            bx = int(np.clip((pog_x / self.screen_w) * self.hist.shape[1], 0, self.hist.shape[1] - 1))
            by = int(np.clip((pog_y / self.screen_h) * self.hist.shape[0], 0, self.hist.shape[0] - 1))
            self.hist[by, bx] += 1.0
        self.update()

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        if not p.isActive():
            return
        p.setRenderHint(QPainter.Antialiasing, True)
        W, H = self.width(), self.height()
        p.fillRect(0, 0, W, H, QColor(20, 20, 25))

        margin = 4
        area_w = W - 2 * margin
        area_h = H - 2 * margin

        if np.any(self.hist > 0):
            heat = np.log1p(self.hist)
            heat_norm = heat / max(float(np.max(heat)), 1e-6)
            heat_u8 = np.uint8(np.clip(heat_norm * 255.0, 0, 255))
            heat_bgr = cv2.applyColorMap(heat_u8, cv2.COLORMAP_INFERNO)
            heat_rgb = cv2.cvtColor(heat_bgr, cv2.COLOR_BGR2RGB)
            qimg = QImage(
                heat_rgb.data, heat_rgb.shape[1], heat_rgb.shape[0],
                heat_rgb.strides[0], QImage.Format_RGB888
            ).copy()
            pix = QPixmap.fromImage(qimg).scaled(
                area_w, area_h, Qt.IgnoreAspectRatio, Qt.SmoothTransformation
            )
            p.drawPixmap(margin, margin, pix)
        else:
            p.setPen(QColor(80, 80, 90))
            p.drawText(0, 0, W, H, Qt.AlignCenter, "No data yet")

        p.setPen(QPen(QColor(100, 130, 180), 1))
        p.drawRect(margin, margin, area_w, area_h)

        if self.targets_df is not None:
            for _, row in self.targets_df.iterrows():
                tx = margin + int((float(row["x_px"]) / self.screen_w) * area_w)
                ty = margin + int((float(row["y_px"]) / self.screen_h) * area_h)
                p.setPen(QPen(QColor(255, 255, 255, 120), 1))
                p.setBrush(Qt.NoBrush)
                p.drawEllipse(tx - 3, ty - 3, 6, 6)

        p.end()


# ─────────────────────────────────────────────────────────────────────────────
# Fullscreen heatmap window
# ─────────────────────────────────────────────────────────────────────────────

class FullscreenHeatmapWindow(QWidget):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Gaze Heatmap — Fullscreen")
        self.setWindowFlags(Qt.Window | Qt.FramelessWindowHint)
        self.setStyleSheet("background: black;")
        self._view = HeatmapView()
        lay = QVBoxLayout()
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self._view)
        self.setLayout(lay)

    def set_targets(self, df: Optional[pd.DataFrame]) -> None:
        self._view.set_targets(df)

    def add_sample(self, x: float, y: float) -> None:
        self._view.add_sample(x, y)

    def reset(self) -> None:
        self._view.reset()

    def open_fullscreen(self) -> None:
        self.showFullScreen()
        self.raise_()
        self.activateWindow()

    def keyPressEvent(self, event) -> None:
        if event.key() == Qt.Key_Escape:
            self.close()
        else:
            super().keyPressEvent(event)


# ─────────────────────────────────────────────────────────────────────────────
# Fullscreen gaze overlay window
# ─────────────────────────────────────────────────────────────────────────────

class FullscreenGazeWindow(QWidget):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Gaze — Fullscreen")
        self.setWindowFlags(Qt.Window | Qt.FramelessWindowHint)
        self._view = GazeScreenWidget(large=True)
        lay = QVBoxLayout()
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self._view)
        self.setLayout(lay)

    def set_targets(self, df: Optional[pd.DataFrame]) -> None:
        self._view.set_targets(df)

    def update_gaze(self, pog_x: float, pog_y: float, pupil_ok: bool) -> None:
        self._view.update_gaze(pog_x, pog_y, pupil_ok)

    def set_status(self, text: str) -> None:
        self._view.set_status(text)

    def reset(self) -> None:
        self._view.reset()

    def open_fullscreen(self) -> None:
        self.showFullScreen()
        self.raise_()
        self.activateWindow()

    def keyPressEvent(self, event) -> None:
        if event.key() == Qt.Key_Escape:
            self.close()
        else:
            super().keyPressEvent(event)


# ─────────────────────────────────────────────────────────────────────────────
# Worker thread
# ─────────────────────────────────────────────────────────────────────────────

class RealtimeTrackerWorker(QThread):
    frame_ready = Signal(QImage)
    status_ready = Signal(str)
    pog_ready = Signal(object)   # dict with pog_x, pog_y, conf, ok

    def __init__(self, cfg: RealtimeTrackerConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self._stop = False

        session_dir = Path(cfg.session_dir)
        model, cal = load_calibration(session_dir)
        self.model = model
        self.selected_eye = str(cal.get("selected_eye") or "right")
        settings = cal.get("settings", {})
        self.min_conf = float(settings.get("min_conf", 0.30))
        self.feature_columns: list[str] = list(
            settings.get("feature_columns")
            or getattr(model, "feature_columns", ["pupil_u_smooth", "pupil_v_smooth"])
        )
        self.smooth_window = max(1, int(settings.get("smooth_window", 5)))
        self._tau = float(settings.get("display_smoothing_tau_s", DEFAULT_DISPLAY_SMOOTHING_TAU_S))
        self._reset_gap = float(settings.get("display_reset_gap_s", DEFAULT_DISPLAY_RESET_GAP_S))

        self._u_hist: deque[float] = deque(maxlen=self.smooth_window)
        self._v_hist: deque[float] = deque(maxlen=self.smooth_window)
        self._disp_x = self._disp_y = self._disp_t = np.nan



        targets_path = session_dir / "targets.csv"
        self.targets_df: Optional[pd.DataFrame] = None
        if targets_path.exists():
            self.targets_df = ensure_targets_phase(pd.read_csv(targets_path))
        if self.targets_df is not None and not self.targets_df.empty:
            self.screen_w = max(1, int(self.targets_df["screen_w"].iloc[0]))
            self.screen_h = max(1, int(self.targets_df["screen_h"].iloc[0]))
        else:
            self.screen_w, self.screen_h = 1920, 1080

        self.fm = FaceMeshEyeROI()
        _device = "cuda" if torch.cuda.is_available() else "cpu"
        if cfg.yolo_weights and Path(cfg.yolo_weights).exists():
            self.detector = create_pupil_detector(
                "yolo", yolo_weights_path=cfg.yolo_weights, yolo_device=_device
            )
        else:
            self.detector = create_pupil_detector("baseline")

    def stop(self) -> None:
        self._stop = True

    def _reset(self) -> None:
        self._u_hist.clear()
        self._v_hist.clear()
        self._disp_x = self._disp_y = self._disp_t = np.nan

    def _smooth(self, hist: deque[float], v: float) -> float:
        hist.append(float(v))
        return float(np.median(np.asarray(hist, dtype=np.float64)))

    def _build_features(
        self, *, pupil_u: float, pupil_v: float,
        left_roi, right_roi, fw: int, fh: int
    ) -> Optional[np.ndarray]:
        u_s = self._smooth(self._u_hist, pupil_u)
        v_s = self._smooth(self._v_hist, pupil_v)
        geom = extract_frame_geometry_features(
            left_eye=left_roi, right_eye=right_roi,
            selected_eye=self.selected_eye, frame_w=fw, frame_h=fh,
        )
        lookup = {
            "pupil_u": pupil_u, "pupil_v": pupil_v,
            "pupil_u_smooth": u_s, "pupil_v_smooth": v_s,
            **geom,
        }
        vals = []
        for col in self.feature_columns:
            v = lookup.get(col)
            if v is None or not np.isfinite(v):
                return None
            vals.append(float(v))
        return np.asarray([vals], dtype=np.float64)

    def _smooth_display(self, rx: float, ry: float, t: float) -> tuple[float, float]:
        if not (np.isfinite(self._disp_x) and np.isfinite(self._disp_t)):
            self._disp_x, self._disp_y, self._disp_t = rx, ry, t
            return rx, ry
        dt = t - self._disp_t
        if not np.isfinite(dt) or dt <= 0 or dt > self._reset_gap:
            self._disp_x, self._disp_y, self._disp_t = rx, ry, t
            return rx, ry
        a = 1.0 - np.exp(-dt / max(self._tau, 1e-6))
        self._disp_x += a * (rx - self._disp_x)
        self._disp_y += a * (ry - self._disp_y)
        self._disp_t = t
        return self._disp_x, self._disp_y

    def run(self) -> None:
        source = create_camera_source(
            backend=self.cfg.camera_backend,
            camera_index=self.cfg.camera_index,
            width=self.cfg.width,
            height=self.cfg.height,
            fps=self.cfg.fps,
            daheng_exposure=self.cfg.daheng_exposure,
            daheng_gain=self.cfg.daheng_gain,
        )
        try:
            source.open()
        except Exception as exc:
            self.status_ready.emit(f"ERROR: {exc}")
            return

        t_prev = time.perf_counter()
        fps_s = 0.0
        fw = fh = 0

        while not self._stop:
            frame = source.read()
            if frame is None:
                self.status_ready.emit("Frame read failed")
                continue

            if self.cfg.mirror:
                frame = cv2.flip(frame, 1)

            if fw == 0:
                fh, fw = frame.shape[:2]

            t_now = time.perf_counter()
            dt = t_now - t_prev
            t_prev = t_now
            if dt > 1e-6:
                fps_s = (1.0 / dt) if fps_s <= 0 else (0.9 * fps_s + 0.1 / dt)

            left_roi, right_roi = self.fm.extract_eyes(frame)
            chosen = left_roi if self.selected_eye == "left" else right_roi
            face_ok = left_roi is not None or right_roi is not None
            pupil_ok = False
            conf = 0.0
            pog_x = pog_y = np.nan

            if chosen is not None:
                cv2.rectangle(frame, (chosen.x0, chosen.y0), (chosen.x1, chosen.y1), (50, 220, 50), 2)
                res = self.detector.detect(chosen.roi_bgr)
                if res is not None:
                    conf = float(res.conf)
                    px = float(chosen.x0 + res.cx)
                    py = float(chosen.y0 + res.cy)
                    ew = max(1, chosen.x1 - chosen.x0)
                    eh = max(1, chosen.y1 - chosen.y0)
                    pu = (px - chosen.x0) / ew
                    pv = (py - chosen.y0) / eh
                    cv2.circle(frame, (int(px), int(py)), 6, (0, 80, 255), -1)
                    cv2.circle(frame, (int(px), int(py)), 10, (255, 255, 255), 1)

                    if conf >= self.min_conf:
                        fv = self._build_features(
                            pupil_u=pu, pupil_v=pv,
                            left_roi=left_roi, right_roi=right_roi,
                            fw=max(fw, 1), fh=max(fh, 1),
                        )
                        if fv is not None:
                            pred = self.model.predict(fv)
                            raw_x, raw_y = float(pred[0, 0]), float(pred[0, 1])
                            pog_x, pog_y = self._smooth_display(raw_x, raw_y, t_now)
                            pupil_ok = True
                        else:
                            self._reset()
                    else:
                        self._reset()
                else:
                    self._reset()
            else:
                self._reset()

            # Overlay status on frame
            face_color = (50, 220, 50) if face_ok else (0, 80, 220)
            pupil_color = (50, 220, 50) if pupil_ok else (0, 80, 220)
            cv2.putText(frame, f"FPS {fps_s:.0f}", (fw - 110, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2)
            cv2.putText(frame, f"Face {'OK' if face_ok else 'LOST'}",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, face_color, 2)
            cv2.putText(frame, f"Pupil {'OK' if pupil_ok else 'LOW'} ({conf:.2f})",
                        (10, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.65, pupil_color, 2)
            cv2.putText(frame, f"Eye: {self.selected_eye}",
                        (10, 86), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (180, 180, 180), 2)

            status = (
                f"Face={'OK' if face_ok else 'LOST'} | "
                f"Pupil={'OK' if pupil_ok else 'LOW'} conf={conf:.2f} | "
                f"Eye={self.selected_eye} | FPS~{fps_s:.0f}"
            )
            self.status_ready.emit(status)
            self.frame_ready.emit(cv_to_qimage(frame))
            self.pog_ready.emit({
                "pog_x": pog_x, "pog_y": pog_y, "conf": conf, "ok": pupil_ok,
            })

        source.close()
        self.fm.close()


# ─────────────────────────────────────────────────────────────────────────────
# Main window
# ─────────────────────────────────────────────────────────────────────────────

_DARK = "#1e1e23"
_PANEL = "#27272f"
_ACCENT = "#4a90d9"

_STYLE = f"""
QWidget {{ background: {_DARK}; color: #dde; font-size: 13px; }}
QGroupBox {{
    border: 1px solid #3a3a50;
    border-radius: 6px;
    margin-top: 14px;
    padding: 6px;
    font-weight: bold;
    color: #9ab;
}}
QGroupBox::title {{ subcontrol-origin: margin; left: 10px; padding: 0 4px; }}
QPushButton {{
    background: #333344; border: 1px solid #4a4a6a;
    border-radius: 5px; padding: 6px 14px; color: #dde;
}}
QPushButton:hover {{ background: #3a3a58; }}
QPushButton:disabled {{ color: #666; }}
QPushButton#btn_start {{ background: #2a5a2a; border-color: #3a8a3a; color: #afa; }}
QPushButton#btn_start:hover {{ background: #336633; }}
QPushButton#btn_stop {{ background: #5a2a2a; border-color: #8a3a3a; color: #faa; }}
QPushButton#btn_stop:disabled {{ background: #333; color: #666; border-color: #444; }}
QLabel#status_label {{ color: #8ab; font-size: 12px; padding: 2px 6px; }}
QLabel#section_title {{
    font-size: 11px; font-weight: bold; color: #7a9abb;
    letter-spacing: 1px; padding: 2px 0;
}}
QLineEdit, QComboBox {{
    background: #2a2a35; border: 1px solid #3a3a55;
    border-radius: 4px; padding: 3px 6px; color: #ccd;
}}
"""


def _find_default_yolo_weights() -> str:
    """Return path to best.pt if found next to this script, else empty string."""
    base = Path(__file__).parent.parent  # project root
    preferred = base / "runs" / "segment" / "pupil_seg_v2_multiuser" / "weights" / "best.pt"
    if preferred.exists():
        return str(preferred)
    # fallback: any best.pt under runs/segment/
    for p in sorted((base / "runs" / "segment").glob("*/weights/best.pt")):
        return str(p)
    return ""


def _section_title(text: str) -> QLabel:
    lbl = QLabel(text.upper())
    lbl.setObjectName("section_title")
    return lbl


class RealtimeTrackerWindow(QWidget):
    def __init__(
        self,
        session_dir: Optional[str] = None,
        camera_index: int = 1,
        width: int = 1440,
        height: int = 1080,
        fps: float = 220.0,
        camera_backend: str = "daheng",
        daheng_exposure: float = 2500.0,
        daheng_gain: float = 18.0,
    ) -> None:
        super().__init__()
        self.setWindowTitle("Realtime Eye Tracker")
        self.setStyleSheet(_STYLE)

        self.worker: Optional[RealtimeTrackerWorker] = None
        self._fullscreen_heatmap = FullscreenHeatmapWindow()
        self._fullscreen_gaze = FullscreenGazeWindow()

        # ── Widgets ───────────────────────────────────────────────────────────

        # Session
        self._session_edit = QLineEdit(session_dir or "")
        self._session_edit.setPlaceholderText("Path to calibrated session folder…")
        self._btn_pick = QPushButton("Browse…")
        self._btn_pick.clicked.connect(self._pick_session)

        # Controls
        self._btn_start = QPushButton("▶  Start")
        self._btn_start.setObjectName("btn_start")
        self._btn_stop = QPushButton("■  Stop")
        self._btn_stop.setObjectName("btn_stop")
        self._btn_stop.setEnabled(False)
        self._btn_reset = QPushButton("↺  Reset Heatmap")
        self._btn_fullscreen = QPushButton("⛶  Fullscreen Heatmap")
        self._btn_gaze_fs = QPushButton("👁  Fullscreen Gaze")

        self._btn_start.clicked.connect(self._start)
        self._btn_stop.clicked.connect(self._stop)
        self._btn_reset.clicked.connect(self._reset_heatmap)
        self._btn_fullscreen.clicked.connect(lambda: self._fullscreen_heatmap.open_fullscreen())
        self._btn_gaze_fs.clicked.connect(lambda: self._fullscreen_gaze.open_fullscreen())

        # Status
        self._status_lbl = QLabel("Idle — load a calibrated session and press Start")
        self._status_lbl.setObjectName("status_label")

        # Camera settings
        self._backend_box = QComboBox()
        self._backend_box.addItems(["daheng", "opencv"])
        self._backend_box.setCurrentIndex(0 if camera_backend == "daheng" else 1)
        self._backend_box.currentIndexChanged.connect(self._on_backend_changed)

        self._cam_edit = QLineEdit(str(camera_index))
        self._exp_edit = QLineEdit(str(daheng_exposure))
        self._gain_edit = QLineEdit(str(daheng_gain))
        self._fps_edit = QLineEdit(str(fps))
        self._w_edit = QLineEdit(str(width))
        self._h_edit = QLineEdit(str(height))
        self._exp_lbl = QLabel("Exposure (µs):")
        self._gain_lbl = QLabel("Gain (dB):")

        # YOLO weights — auto-filled with finetune model if present
        self._yolo_edit = QLineEdit(_find_default_yolo_weights())
        self._yolo_edit.setPlaceholderText("(optional) path to best.pt — leave empty for baseline")
        self._btn_yolo = QPushButton("Browse…")
        self._btn_yolo.clicked.connect(self._pick_yolo)

        # Video label (eye camera feed)
        self._video_lbl = QLabel()
        self._video_lbl.setAlignment(Qt.AlignCenter)
        self._video_lbl.setMinimumSize(480, 320)
        self._video_lbl.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self._video_lbl.setStyleSheet("background: #111; border-radius: 4px;")

        # Gaze screen widget
        self._gaze_widget = GazeScreenWidget()

        # Heatmap
        self._heatmap = HeatmapView()

        # ── Layout ────────────────────────────────────────────────────────────
        self._build_layout()
        self._on_backend_changed(0)

        if session_dir:
            self._load_targets(Path(session_dir))

    def _build_layout(self) -> None:
        # ── TOP BAR: session + controls + status ─────────────────────────────
        session_row = QHBoxLayout()
        session_row.addWidget(QLabel("Session:"))
        session_row.addWidget(self._session_edit, stretch=1)
        session_row.addWidget(self._btn_pick)

        ctrl_row = QHBoxLayout()
        ctrl_row.addWidget(self._btn_start)
        ctrl_row.addWidget(self._btn_stop)
        ctrl_row.addSpacing(10)
        ctrl_row.addWidget(self._btn_reset)
        ctrl_row.addWidget(self._btn_fullscreen)
        ctrl_row.addWidget(self._btn_gaze_fs)
        ctrl_row.addStretch(1)

        top_bar = QVBoxLayout()
        top_bar.addLayout(session_row)
        top_bar.addLayout(ctrl_row)
        top_bar.addWidget(self._status_lbl)

        top_group = QGroupBox("Session & Controls")
        top_group.setLayout(top_bar)

        # ── CAMERA SETTINGS (compact form) ───────────────────────────────────
        cam_form = QFormLayout()
        cam_form.setHorizontalSpacing(10)
        cam_form.setVerticalSpacing(4)
        cam_form.addRow("Backend:", self._backend_box)
        cam_form.addRow("Device index:", self._cam_edit)
        cam_form.addRow("Width:", self._w_edit)
        cam_form.addRow("Height:", self._h_edit)
        cam_form.addRow("FPS:", self._fps_edit)
        cam_form.addRow(self._exp_lbl, self._exp_edit)
        cam_form.addRow(self._gain_lbl, self._gain_edit)

        yolo_row = QHBoxLayout()
        yolo_row.addWidget(self._yolo_edit, stretch=1)
        yolo_row.addWidget(self._btn_yolo)
        yolo_widget = QWidget()
        yolo_widget.setLayout(yolo_row)
        cam_form.addRow("YOLO weights:", yolo_widget)

        cam_settings = QGroupBox("Camera Settings")
        cam_settings.setLayout(cam_form)

        # ── LEFT COLUMN: camera feed + camera settings ────────────────────────
        left_col = QVBoxLayout()
        left_col.addWidget(_section_title("Eye Camera"))
        left_col.addWidget(self._video_lbl, stretch=1)
        left_col.addWidget(cam_settings)

        left_panel = QWidget()
        left_panel.setLayout(left_col)

        # ── RIGHT COLUMN: gaze screen + heatmap ──────────────────────────────
        right_col = QVBoxLayout()
        right_col.addWidget(_section_title("Gaze on Screen"))
        right_col.addWidget(self._gaze_widget, stretch=3)
        right_col.addSpacing(8)
        right_col.addWidget(_section_title("Accumulated Heatmap"))
        right_col.addWidget(self._heatmap, stretch=2)

        right_panel = QWidget()
        right_panel.setLayout(right_col)

        # ── MAIN SPLIT ────────────────────────────────────────────────────────
        main_split = QHBoxLayout()
        main_split.setSpacing(12)
        main_split.addWidget(left_panel, stretch=3)
        main_split.addWidget(right_panel, stretch=2)

        root = QVBoxLayout()
        root.setContentsMargins(12, 12, 12, 12)
        root.setSpacing(10)
        root.addWidget(top_group)
        root.addLayout(main_split, stretch=1)
        self.setLayout(root)

    # ── Backend toggling ──────────────────────────────────────────────────────

    def _on_backend_changed(self, _: int) -> None:
        is_daheng = self._backend_box.currentText() == "daheng"
        self._exp_edit.setVisible(is_daheng)
        self._exp_lbl.setVisible(is_daheng)
        self._gain_edit.setVisible(is_daheng)
        self._gain_lbl.setVisible(is_daheng)
        self._w_edit.setReadOnly(is_daheng)
        self._h_edit.setReadOnly(is_daheng)
        if is_daheng and self._cam_edit.text() == "0":
            self._cam_edit.setText("1")
            self._w_edit.setText("1440")
            self._h_edit.setText("1080")
            self._fps_edit.setText("220")
        elif not is_daheng and self._cam_edit.text() == "1":
            self._cam_edit.setText("0")
            self._w_edit.setText("1280")
            self._h_edit.setText("720")
            self._fps_edit.setText("120")

    # ── Session picking / loading ─────────────────────────────────────────────

    def _pick_session(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Select calibrated session folder")
        if folder:
            self._session_edit.setText(folder)
            self._load_targets(Path(folder))

    def _pick_yolo(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Select YOLO weights", "", "PyTorch weights (*.pt)"
        )
        if path:
            self._yolo_edit.setText(path)

    def _load_targets(self, session_dir: Path) -> None:
        tp = session_dir / "targets.csv"
        if not tp.exists():
            return
        df = pd.read_csv(tp)
        self._gaze_widget.set_targets(df)
        self._heatmap.set_targets(df)
        self._fullscreen_heatmap.set_targets(df)
        self._fullscreen_gaze.set_targets(df)

    # ── Start / Stop ──────────────────────────────────────────────────────────

    def _start(self) -> None:
        if self.worker is not None:
            return
        session_dir = self._session_edit.text().strip()
        if not session_dir:
            QMessageBox.warning(self, "No session", "Select a calibrated session first.")
            return
        if not (Path(session_dir) / "calibration.json").exists():
            QMessageBox.warning(self, "No calibration",
                                "calibration.json not found.\nRun the pipeline on this session first.")
            return
        try:
            cfg = RealtimeTrackerConfig(
                session_dir=session_dir,
                camera_index=int(self._cam_edit.text()),
                width=int(self._w_edit.text()),
                height=int(self._h_edit.text()),
                fps=float(self._fps_edit.text()),
                mirror=True,
                camera_backend=self._backend_box.currentText(),
                daheng_exposure=float(self._exp_edit.text()),
                daheng_gain=float(self._gain_edit.text()),
                yolo_weights=self._yolo_edit.text().strip(),
            )
        except ValueError:
            QMessageBox.warning(self, "Bad input", "Invalid camera settings.")
            return

        self._load_targets(Path(session_dir))
        try:
            self.worker = RealtimeTrackerWorker(cfg)
        except Exception as exc:
            QMessageBox.critical(self, "Calibration load error", str(exc))
            self.worker = None
            return

        self.worker.frame_ready.connect(self._on_frame)
        self.worker.status_ready.connect(self._on_status)
        self.worker.pog_ready.connect(self._on_pog)
        self.worker.start()

        self._btn_start.setEnabled(False)
        self._btn_stop.setEnabled(True)
        self._status_lbl.setText("Starting camera…")

    def _stop(self) -> None:
        if self.worker is None:
            return
        self.worker.stop()
        self.worker.wait(3000)
        self.worker = None
        self._btn_start.setEnabled(True)
        self._btn_stop.setEnabled(False)
        self._status_lbl.setText("Stopped")
        self._gaze_widget.update_gaze(np.nan, np.nan, False)

    def _reset_heatmap(self) -> None:
        self._heatmap.reset()
        self._fullscreen_heatmap.reset()
        self._gaze_widget.reset()
        self._fullscreen_gaze.reset()

    # ── Slots ─────────────────────────────────────────────────────────────────

    def _on_frame(self, img: QImage) -> None:
        pix = QPixmap.fromImage(img).scaled(
            self._video_lbl.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation
        )
        self._video_lbl.setPixmap(pix)

    def _on_status(self, s: str) -> None:
        self._status_lbl.setText(s)
        self._fullscreen_gaze.set_status(s)

    def _on_pog(self, payload: object) -> None:
        if not isinstance(payload, dict):
            return
        pog_x = float(payload.get("pog_x", np.nan))
        pog_y = float(payload.get("pog_y", np.nan))
        ok = bool(payload.get("ok", False))
        self._gaze_widget.update_gaze(pog_x, pog_y, ok)
        self._heatmap.add_sample(pog_x, pog_y)
        self._fullscreen_heatmap.add_sample(pog_x, pog_y)
        self._fullscreen_gaze.update_gaze(pog_x, pog_y, ok)

    def closeEvent(self, event) -> None:
        self._stop()
        self._fullscreen_heatmap.close()
        self._fullscreen_gaze.close()
        event.accept()


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    app = QApplication(sys.argv)
    session = sys.argv[1] if len(sys.argv) > 1 else None
    w = RealtimeTrackerWindow(session_dir=session)
    w.resize(1400, 820)
    w.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
