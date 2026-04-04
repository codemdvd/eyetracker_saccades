import sys
from pathlib import Path
from dataclasses import dataclass

from PySide6.QtCore import QObject, Signal, QThread
from PySide6.QtWidgets import (
    QApplication, QWidget, QVBoxLayout, QHBoxLayout, QPushButton,
    QLabel, QLineEdit, QFileDialog, QTextEdit, QFormLayout, QMessageBox
)

# Import your pipeline functions
from eye_tracker.io.session_layout import create_session
from eye_tracker.capture.recorder import SessionRecorder
from eye_tracker.protocol.targets import run_targets_task


from eye_tracker.pipelines.blinks import extract_blinks
from eye_tracker.pipelines.pupil import extract_pupil
from eye_tracker.pipelines.calibration import calibrate_pog


@dataclass
class RunConfig:
    out_root: str
    camera: int
    width: int
    height: int
    fps: float
    hold: float
    inter: float
    radius: int


class Worker(QObject):
    log = Signal(str)
    done = Signal()
    error = Signal(str)

    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def run(self):
        try:
            self.fn(self.log.emit)
            self.done.emit()
        except Exception as e:
            self.error.emit(str(e))


class ControlPanel(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Eye Tracking Control Panel")

        self.log_box = QTextEdit()
        self.log_box.setReadOnly(True)

        form = QFormLayout()

        self.out_root = QLineEdit("sessions")
        btn_pick = QPushButton("Browse...")
        btn_pick.clicked.connect(self.pick_folder)
        row = QHBoxLayout()
        row.addWidget(self.out_root)
        row.addWidget(btn_pick)
        form.addRow(QLabel("Sessions root:"), row)

        self.camera = QLineEdit("0")
        self.width = QLineEdit("1280")
        self.height = QLineEdit("720")
        self.fps = QLineEdit("120")

        self.hold = QLineEdit("1.2")
        self.inter = QLineEdit("0.25")
        self.radius = QLineEdit("20")

        form.addRow("Camera index:", self.camera)
        form.addRow("Width:", self.width)
        form.addRow("Height:", self.height)
        form.addRow("FPS:", self.fps)
        form.addRow("Hold per target (s):", self.hold)
        form.addRow("Inter target (s):", self.inter)
        form.addRow("Dot radius (px):", self.radius)

        self.session_path = QLineEdit("")
        btn_session = QPushButton("Select session...")
        btn_session.clicked.connect(self.pick_session)
        row2 = QHBoxLayout()
        row2.addWidget(self.session_path)
        row2.addWidget(btn_session)
        form.addRow(QLabel("Selected session:"), row2)

        btn_protocol = QPushButton("Run protocol session (record + targets)")
        btn_blinks = QPushButton("Extract blinks")
        btn_pupil = QPushButton("Extract pupil (baseline)")
        btn_calib = QPushButton("Calibrate PoG")

        btn_protocol.clicked.connect(self.on_protocol)
        btn_blinks.clicked.connect(self.on_blinks)
        btn_pupil.clicked.connect(self.on_pupil)
        btn_calib.clicked.connect(self.on_calib)

        btns = QHBoxLayout()
        btns.addWidget(btn_protocol)
        btns.addWidget(btn_blinks)
        btns.addWidget(btn_pupil)
        btns.addWidget(btn_calib)

        layout = QVBoxLayout()
        layout.addLayout(form)
        layout.addLayout(btns)
        layout.addWidget(QLabel("Log:"))
        layout.addWidget(self.log_box)
        self.setLayout(layout)

        self.thread = None

    def log(self, s: str):
        self.log_box.append(s)

    def pick_folder(self):
        folder = QFileDialog.getExistingDirectory(self, "Select sessions root")
        if folder:
            self.out_root.setText(folder)

    def pick_session(self):
        folder = QFileDialog.getExistingDirectory(self, "Select a session folder")
        if folder:
            self.session_path.setText(folder)

    def start_worker(self, fn):
        self.thread = QThread()
        self.worker = Worker(fn)
        self.worker.moveToThread(self.thread)
        self.thread.started.connect(self.worker.run)
        self.worker.log.connect(self.log)
        self.worker.done.connect(self.thread.quit)
        self.worker.done.connect(lambda: self.log("[OK] Done"))
        self.worker.error.connect(self.on_error)
        self.thread.start()

    def on_error(self, msg: str):
        self.log(f"[ERROR] {msg}")
        QMessageBox.critical(self, "Error", msg)

    def get_cfg(self) -> RunConfig:
        return RunConfig(
            out_root=self.out_root.text(),
            camera=int(self.camera.text()),
            width=int(self.width.text()),
            height=int(self.height.text()),
            fps=float(self.fps.text()),
            hold=float(self.hold.text()),
            inter=float(self.inter.text()),
            radius=int(self.radius.text()),
        )

    def on_protocol(self):
        cfg = self.get_cfg()

        def task(log):
            session = create_session(cfg.out_root)
            log(f"[Session] {session.session_id}")
            log(f"[Path] {session.session_dir}")

            recorder = SessionRecorder(
                session_id=session.session_id,
                video_path=session.video_path,
                frames_csv_path=session.frames_csv_path,
                camera_index=cfg.camera,
                width=cfg.width,
                height=cfg.height,
                fps=cfg.fps,
                mirror=True,
            )
            recorder.start()
            log("[Recorder] started")

            protocol_info = run_targets_task(
                targets_csv_path=session.targets_csv_path,
                screen_w=0,
                screen_h=0,
                hold_s=cfg.hold,
                inter_s=cfg.inter,
                radius_px=cfg.radius,
                full_screen=True,
            )

            recorder.stop()
            log("[Recorder] stopped")

            recorder.write_metadata(
                session.metadata_json_path,
                extra={"protocol": protocol_info},
            )
            log("[Wrote] video/frames/targets/metadata")
            self.session_path.setText(str(session.session_dir))

        self.start_worker(task)

    def on_blinks(self):
        session_dir = self.session_path.text().strip()
        if not session_dir:
            QMessageBox.warning(self, "No session", "Select a session folder first.")
            return

        def task(log):
            extract_blinks(session_dir, save_ear=True, log=log)

        self.start_worker(task)

    def on_pupil(self):
        session_dir = self.session_path.text().strip()
        if not session_dir:
            QMessageBox.warning(self, "No session", "Select a session folder first.")
            return

        def task(log):
            extract_pupil(session_dir, log=log)

        self.start_worker(task)

    def on_calib(self):
        session_dir = self.session_path.text().strip()
        if not session_dir:
            QMessageBox.warning(self, "No session", "Select a session folder first.")
            return

        def task(log):
            calibrate_pog(session_dir, log=log)

        self.start_worker(task)


def main():
    app = QApplication(sys.argv)
    w = ControlPanel()
    w.resize(1100, 700)
    w.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()