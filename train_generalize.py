"""
Retrain YOLO pupil segmentation with augmentation tuned for:
  - generalizing to new people (hsv_h, hsv_s, mixup, copy_paste)
  - fixing edge/corner detection (higher translate)
  - fixing top-right gaze angle (pupils near edge of ROI)

Run from project root:
    .venv\Scripts\python train_generalize.py
"""
from ultralytics import YOLO

BASE_WEIGHTS = "runs/segment/pupil_seg_yolo11n_finetune/weights/best.pt"
DATA         = "TFM_seg.v2-new.yolov8/dataset.yaml"
RUN_NAME     = "pupil_seg_v2_multiuser"

if __name__ == "__main__":
    model = YOLO(BASE_WEIGHTS)

    model.train(
        data=DATA,
        epochs=60,
        batch=8,
        imgsz=640,
        device=0,
        name=RUN_NAME,
        patience=20,
        seed=42,

        # Colour — simulate different iris / skin colours
        hsv_h=0.15,
        hsv_s=0.9,
        hsv_v=0.4,

        # Geometry — simulate different head angles and camera positions
        degrees=10.0,
        shear=5.0,
        translate=0.25,   # push pupil toward ROI edges (fixes corner problem)
        scale=0.6,

        # Mix augmentation — helps generalise to unseen people
        copy_paste=0.3,
        mixup=0.1,

        # Keep existing settings
        fliplr=0.5,
        mosaic=1.0,
        auto_augment="randaugment",
        erasing=0.4,
        flipud=0.0,

        # Training stability
        lr0=0.0005,
        lrf=0.01,
        warmup_epochs=3,
        cos_lr=True,
        amp=True,
    )

    print(f"\nDone. Weights: runs/segment/{RUN_NAME}/weights/best.pt")
