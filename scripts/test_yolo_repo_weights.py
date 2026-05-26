from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np

from ultralytics import YOLO

from eye_tracker.vision.eye_roi import FaceMeshEyeROI


def _find_best_pt(repo_dir: Path) -> Path:
    # Prefer segmentation weights if present
    pts = sorted(repo_dir.rglob("*.pt"))
    if not pts:
        raise FileNotFoundError(f"No .pt weights found under: {repo_dir}")

    # Heuristic preference order
    prefer = [
        "seg",
        "mask",
        "pupil",
        "iris",
    ]

    def score(p: Path) -> int:
        name = p.name.lower()
        s = 0
        for i, key in enumerate(prefer):
            if key in name:
                s += 10 * (len(prefer) - i)
        # Prefer smaller models first (n/s) for quick test
        if "yolov8n" in name:
            s += 5
        if "yolov8s" in name:
            s += 3
        return s

    pts_sorted = sorted(pts, key=score, reverse=True)
    return pts_sorted[0]


def _mask_to_center(mask01: np.ndarray) -> Optional[Tuple[float, float]]:
    # mask01: HxW float/bool
    m = mask01
    if m.dtype != np.uint8:
        m = (m > 0.5).astype(np.uint8)
    area = int(m.sum())
    if area < 10:
        return None
    ys, xs = np.nonzero(m)
    return float(xs.mean()), float(ys.mean())


def _overlay_seg_on_roi(
    roi_bgr: np.ndarray,
    mask01: Optional[np.ndarray],
    center_xy: Optional[Tuple[float, float]],
    conf: Optional[float],
) -> np.ndarray:
    out = roi_bgr.copy()

    if mask01 is not None:
        # Make a red overlay where mask is 1
        m = (mask01 > 0.5).astype(np.uint8)
        red = np.zeros_like(out)
        red[:, :, 2] = 255
        out = np.where(m[:, :, None].astype(bool), cv2.addWeighted(out, 0.4, red, 0.6, 0), out)

    if center_xy is not None:
        cx, cy = int(center_xy[0]), int(center_xy[1])
        cv2.circle(out, (cx, cy), 6, (0, 255, 255), -1)  # yellow dot
        cv2.circle(out, (cx, cy), 12, (0, 0, 0), 2)

    if conf is not None:
        cv2.putText(
            out,
            f"conf={conf:.2f}",
            (8, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

    return out


def _run_on_roi(model: YOLO, roi_bgr: np.ndarray, imgsz: int, conf_th: float, device: str) -> Tuple[Optional[np.ndarray], Optional[float]]:
    """
    Returns best_mask(HxW float) and best_conf or (None, None)
    Works for seg models; for detect-only models masks will be None.
    """
    roi_rgb = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2RGB)

    res_list = model.predict(
        roi_rgb,
        imgsz=imgsz,
        conf=conf_th,
        device=device,
        verbose=False,
    )

    if not res_list:
        return None, None

    r = res_list[0]
    if r.boxes is None or len(r.boxes) == 0:
        return None, None

    # confidence for detections
    confs = r.boxes.conf.detach().cpu().numpy()
    best_i = int(np.argmax(confs))
    best_conf = float(confs[best_i])

    if r.masks is None:
        # detect-only model
        return None, best_conf

    masks = r.masks.data.detach().cpu().numpy()  # [N,H,W]
    best_mask = masks[best_i]
    return best_mask, best_conf


def main() -> int:
    ap = argparse.ArgumentParser(description="Test YOLO weights from a local repo on FaceMesh eye ROI")
    ap.add_argument("--session", required=True, help="Session folder containing video.mp4")
    ap.add_argument("--repo", required=True, help="Path to local Eye-pupil-segmentation repo folder")
    ap.add_argument("--weights", default="", help="Optional explicit path to .pt weights (overrides auto-search)")
    ap.add_argument("--frame", type=int, default=30, help="Frame index to test (default 30)")
    ap.add_argument("--imgsz", type=int, default=256, help="YOLO imgsz (default 256)")
    ap.add_argument("--conf", type=float, default=0.25, help="YOLO confidence threshold")
    ap.add_argument("--device", default="0", help="YOLO device, e.g. '0' for GPU0 or 'cpu'")
    ap.add_argument("--save-full", action="store_true", help="Save full frame with ROI boxes")
    args = ap.parse_args()

    session_dir = Path(args.session)
    video_path = session_dir / "video.mp4"
    if not video_path.exists():
        raise FileNotFoundError(video_path)

    repo_dir = Path(args.repo)
    if not repo_dir.exists():
        raise FileNotFoundError(repo_dir)

    if args.weights:
        weights_path = Path(args.weights)
        if not weights_path.exists():
            raise FileNotFoundError(weights_path)
    else:
        weights_path = _find_best_pt(repo_dir)

    print(f"[INFO] Using weights: {weights_path}")

    model = YOLO(str(weights_path))

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    # jump to frame
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(args.frame))
    ret, frame = cap.read()
    cap.release()

    if not ret or frame is None:
        raise RuntimeError(f"Failed to read frame {args.frame} from {video_path}")

    fm = FaceMeshEyeROI()
    left, right = fm.extract_eyes(frame)
    fm.close()

    if left is None and right is None:
        raise RuntimeError("FaceMesh failed to extract any eye ROI on this frame. Try another frame (--frame).")

    # optionally save full frame with ROI boxes
    if args.save_full:
        full = frame.copy()
        if left is not None:
            cv2.rectangle(full, (left.x0, left.y0), (left.x1, left.y1), (0, 255, 0), 2)
        if right is not None:
            cv2.rectangle(full, (right.x0, right.y0), (right.x1, right.y1), (0, 255, 0), 2)
        out_full = session_dir / "yolo_repo_fullframe.png"
        cv2.imwrite(str(out_full), full)
        print(f"[OK] Saved {out_full}")

    def process_eye(tag: str, roi_bgr: np.ndarray) -> None:
        mask, best_conf = _run_on_roi(model, roi_bgr, imgsz=args.imgsz, conf_th=args.conf, device=args.device)
        if mask is None:
            # could be detect-only, or no masks
            if best_conf is None:
                print(f"[{tag}] No detections.")
            else:
                print(f"[{tag}] Detected something (conf={best_conf:.2f}) but NO MASKS (likely detect-only weights).")
            overlay = _overlay_seg_on_roi(roi_bgr, None, None, best_conf)
        else:
            center = _mask_to_center(mask)
            if center is None:
                print(f"[{tag}] Got mask but area too small -> ignore (conf={best_conf:.2f}).")
                overlay = _overlay_seg_on_roi(roi_bgr, mask, None, best_conf)
            else:
                print(f"[{tag}] mask OK | conf={best_conf:.2f} | center(px)={center}")
                overlay = _overlay_seg_on_roi(roi_bgr, mask, center, best_conf)

        out_path = session_dir / f"yolo_repo_{tag}.png"
        cv2.imwrite(str(out_path), overlay)
        print(f"[OK] Saved {out_path}")

    if left is not None:
        process_eye("left", left.roi_bgr)
    else:
        print("[left] ROI not available on this frame.")

    if right is not None:
        process_eye("right", right.roi_bgr)
    else:
        print("[right] ROI not available on this frame.")

    print("[DONE]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())