from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Optional

import cv2
import pandas as pd

from eye_tracker.analysis import annotate_samples_with_targets, ensure_targets_phase
from eye_tracker.vision.eye_roi import FaceMeshEyeROI


def _find_session_dirs(root: Path) -> list[Path]:
    return sorted([p for p in root.iterdir() if p.is_dir() and (p / "frames.csv").exists() and (p / "video.mp4").exists()])


def _iter_sessions(root: Optional[Path], session: Optional[Path], sessions: list[Path]) -> list[Path]:
    if sessions:
        return sessions
    if session is not None:
        return [session]
    if root is None:
        raise ValueError("Either --root, --session, or --sessions must be provided.")
    return _find_session_dirs(root)


def _save_roi(
    out_root: Path,
    session_id: str,
    eye: str,
    frame_id: int,
    roi_bgr,
) -> tuple[Path, int, int]:
    eye_dir = out_root / session_id / eye
    eye_dir.mkdir(parents=True, exist_ok=True)
    image_path = eye_dir / f"frame_{frame_id:06d}.png"
    cv2.imwrite(str(image_path), roi_bgr)
    h, w = roi_bgr.shape[:2]
    return image_path, w, h


def main() -> int:
    ap = argparse.ArgumentParser(description="Export eye ROI crops for manual annotation or detector benchmarking.")
    ap.add_argument("--root", default="")
    ap.add_argument("--session", default="")
    ap.add_argument("--sessions", nargs="+", default=[], help="Multiple session paths")
    ap.add_argument("--out", required=True)
    ap.add_argument("--stride", type=int, default=10)
    ap.add_argument("--limit-per-session", type=int, default=120)
    ap.add_argument("--eyes", choices=["both", "left", "right"], default="both")
    args = ap.parse_args()

    root = Path(args.root) if args.root else None
    session = Path(args.session) if args.session else None
    sessions = [Path(s) for s in args.sessions]
    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)

    session_dirs = _iter_sessions(root, session, sessions)
    fm = FaceMeshEyeROI()
    manifest_rows: list[dict[str, Any]] = []

    try:
        for session_dir in session_dirs:
            frames_path = session_dir / "frames.csv"
            video_path = session_dir / "video.mp4"
            targets_path = session_dir / "targets.csv"
            pupil_path = session_dir / "pupil.csv"

            frames_df = pd.read_csv(frames_path)
            targets_df = ensure_targets_phase(pd.read_csv(targets_path)) if targets_path.exists() else None
            pupil_df = pd.read_csv(pupil_path) if pupil_path.exists() else None
            sample_df = annotate_samples_with_targets(frames_df, targets_df, time_col="t_capture_s")

            cap = cv2.VideoCapture(str(video_path))
            if not cap.isOpened():
                print(f"[ROI] Skipping {session_dir.name}: cannot open video")
                continue

            exported = 0
            frame_idx = 0
            while exported < args.limit_per_session:
                ret, frame = cap.read()
                if not ret or frame is None:
                    break

                if frame_idx % max(int(args.stride), 1) != 0:
                    frame_idx += 1
                    continue

                left_roi, right_roi = fm.extract_eyes(frame)
                rois = []
                if args.eyes in ("both", "left") and left_roi is not None:
                    rois.append(left_roi)
                if args.eyes in ("both", "right") and right_roi is not None:
                    rois.append(right_roi)

                if not rois:
                    frame_idx += 1
                    continue

                sample_row = sample_df.iloc[frame_idx] if frame_idx < len(sample_df) else None
                pupil_row = pupil_df.iloc[frame_idx] if pupil_df is not None and frame_idx < len(pupil_df) else None

                for eye_roi in rois:
                    image_path, roi_w, roi_h = _save_roi(
                        out_root=out_root,
                        session_id=session_dir.name,
                        eye=eye_roi.eye,
                        frame_id=int(frame_idx),
                        roi_bgr=eye_roi.roi_bgr,
                    )

                    pseudo_u = None
                    pseudo_v = None
                    pseudo_conf = None
                    if pupil_row is not None and str(pupil_row.get("eye", "")) == eye_roi.eye and int(pupil_row.get("ok", 0)) == 1:
                        pseudo_u = pupil_row.get("pupil_u")
                        pseudo_v = pupil_row.get("pupil_v")
                        pseudo_conf = pupil_row.get("conf")

                    manifest_rows.append(
                        {
                            "session": session_dir.name,
                            "frame_id": int(frame_idx),
                            "t_capture_s": None if sample_row is None else float(sample_row["t_capture_s"]),
                            "eye": eye_roi.eye,
                            "image_path": str(image_path.relative_to(out_root)),
                            "roi_x0": int(eye_roi.x0),
                            "roi_y0": int(eye_roi.y0),
                            "roi_w": int(roi_w),
                            "roi_h": int(roi_h),
                            "target_active": None if sample_row is None else int(sample_row["target_active"]),
                            "target_id": None if sample_row is None or pd.isna(sample_row["target_id"]) else int(sample_row["target_id"]),
                            "target_phase": None if sample_row is None or pd.isna(sample_row["target_phase"]) else str(sample_row["target_phase"]),
                            "target_x": None if sample_row is None or pd.isna(sample_row["target_x"]) else float(sample_row["target_x"]),
                            "target_y": None if sample_row is None or pd.isna(sample_row["target_y"]) else float(sample_row["target_y"]),
                            "pseudo_pupil_u": None if pseudo_u is None or pd.isna(pseudo_u) else float(pseudo_u),
                            "pseudo_pupil_v": None if pseudo_v is None or pd.isna(pseudo_v) else float(pseudo_v),
                            "pseudo_conf": None if pseudo_conf is None or pd.isna(pseudo_conf) else float(pseudo_conf),
                        }
                    )
                    exported += 1
                    if exported >= args.limit_per_session:
                        break

                frame_idx += 1

            cap.release()
            print(f"[ROI] {session_dir.name}: exported {exported} crops")
    finally:
        fm.close()

    manifest_df = pd.DataFrame(manifest_rows)
    manifest_path = out_root / "manifest.csv"
    manifest_df.to_csv(manifest_path, index=False)

    summary = {
        "n_sessions": len(session_dirs),
        "n_crops": int(len(manifest_df)),
        "eyes": args.eyes,
        "stride": int(args.stride),
        "limit_per_session": int(args.limit_per_session),
    }
    summary_path = out_root / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"[ROI] Wrote {manifest_path}")
    print(f"[ROI] Wrote {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
