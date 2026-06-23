"""
Re-export eye ROIs sampled uniformly across gaze targets (not uniformly in time).
For each target position, picks N random frames — guarantees coverage of all
gaze directions including corners and edges.

Run from project root:
    .venv\Scripts\python resample_roi_by_target.py
"""
import shutil
import pandas as pd
import numpy as np
from pathlib import Path

MANIFEST   = Path("roi_export_me/manifest.csv")
SOURCE_DIR = Path("roi_export_me")
OUT_DIR    = Path("roi_export_me_balanced")
N_PER_TARGET = 6   # frames per target position per eye

rng = np.random.default_rng(42)

df = pd.read_csv(MANIFEST)
print(f"Total crops in manifest: {len(df)}")
print(f"Unique targets: {sorted(df['target_id'].dropna().unique())}")
print(f"Frames without target (between targets): {df['target_id'].isna().sum()}")

OUT_DIR.mkdir(exist_ok=True)

selected_rows = []

for eye in ["left", "right"]:
    eye_df = df[df["eye"] == eye]

    # Sample from each target position
    for tid, group in eye_df.groupby("target_id", dropna=False):
        n = min(N_PER_TARGET, len(group))
        sampled = group.sample(n=n, random_state=int(rng.integers(9999)))
        selected_rows.append(sampled)
        label = f"target {int(tid)}" if pd.notna(tid) else "no-target"
        print(f"  {eye} | {label}: {n}/{len(group)} frames selected")

selected_df = pd.concat(selected_rows).sort_values(["eye", "target_id", "frame_id"])

# Copy selected images to new directory
copied = 0
for _, row in selected_df.iterrows():
    src = SOURCE_DIR / row["image_path"]
    dst = OUT_DIR / row["image_path"]
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    copied += 1

selected_df.to_csv(OUT_DIR / "manifest.csv", index=False)
print(f"\nSelected {len(selected_df)} crops -> {OUT_DIR}/")
print(f"Copied {copied} images")

# Show coverage
print("\nGaze coverage (target positions):")
targets = selected_df.dropna(subset=["target_x"]).drop_duplicates("target_id")[["target_id","target_x","target_y","target_phase"]].sort_values("target_id")
print(targets.to_string(index=False))
