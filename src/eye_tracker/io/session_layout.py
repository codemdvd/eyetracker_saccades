from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path


@dataclass(frozen=True)
class SessionPaths:
    session_id: str
    session_dir: Path
    video_path: Path
    frames_csv_path: Path
    targets_csv_path: Path
    metadata_json_path: Path


def make_session_id() -> str:
    return datetime.now().strftime("%Y-%m-%d_%H-%M-%S")


def create_session(out_root: str | Path) -> SessionPaths:
    out_root = Path(out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    session_id = make_session_id()
    session_dir = out_root / session_id
    session_dir.mkdir(parents=True, exist_ok=False)

    return SessionPaths(
        session_id=session_id,
        session_dir=session_dir,
        video_path=session_dir / "video.mp4",
        frames_csv_path=session_dir / "frames.csv",
        targets_csv_path=session_dir / "targets.csv",
        metadata_json_path=session_dir / "metadata.json",
    )