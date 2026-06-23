"""
Blink detection from pupil.csv eye aspect ratio columns.
Used for sessions where FaceMesh fails on the raw video
(face not fully visible in the 1440x480 crop).
"""
import sys, os
sys.path.insert(0, 'src')
import pandas as pd
import numpy as np
from eye_tracker.vision.blink import detect_blinks_from_ear

# Use the average of left+right eye aspect ratio as EAR proxy.
# Threshold calibrated to match FaceMesh EAR=0.20 for S2:
#   FaceMesh EAR mean ~0.255, left_eye_aspect_ratio mean ~0.297
#   → scale threshold proportionally: 0.20 * (0.297/0.255) = 0.233
EAR_THRESHOLD = 0.23
MIN_FRAMES = 6
MERGE_GAP_S = 0.05
MIN_DUR_MS = 80.0
MAX_DUR_MS = 800.0

sessions = [
    ('S1', 'scripts/sessions/2026-06-12_12-42-33_TOP1'),
    ('S2', 'scripts/sessions/2026-06-10_22-27-56_TOP2'),
    ('S3', 'scripts/sessions/2026-06-13_01-55-24_TOP3'),
    ('S4', 'scripts/sessions/2026-06-12_13-13-32_TOP4'),
    ('S5', 'scripts/sessions/2026-06-15_20-36-27_TOP5'),
]

for label, sess in sessions:
    pp = pd.read_csv(sess + '/pupil.csv',
                     usecols=['t_capture_s', 'left_eye_aspect_ratio', 'right_eye_aspect_ratio'],
                     low_memory=False)

    t = pd.to_numeric(pp['t_capture_s'], errors='coerce').tolist()
    left  = pd.to_numeric(pp['left_eye_aspect_ratio'],  errors='coerce')
    right = pd.to_numeric(pp['right_eye_aspect_ratio'], errors='coerce')
    # average available eyes
    ear_proxy = left.combine(right, lambda l, r: (
        (l + r) / 2 if pd.notna(l) and pd.notna(r)
        else l if pd.notna(l)
        else r if pd.notna(r)
        else None
    )).tolist()

    blinks = detect_blinks_from_ear(
        t=t,
        ear=ear_proxy,
        ear_threshold=EAR_THRESHOLD,
        min_frames=MIN_FRAMES,
        merge_gap_s=MERGE_GAP_S,
        min_duration_ms=MIN_DUR_MS,
        max_duration_ms=MAX_DUR_MS,
    )

    # estimate session duration
    import json
    mp = sess + '/metadata.json'
    if os.path.exists(mp):
        with open(mp) as f:
            meta = json.load(f)
        dur_min = meta['capture']['duration_s'] / 60.0
    else:
        dur_min = (max(t) - min(t)) / 60.0

    rate = len(blinks) / dur_min if dur_min > 0 else 0
    durs = [round(b.duration_ms) for b in blinks]

    print('{}: {} blinks ({:.1f}/min)  dur_min={:.1f}'.format(
        label, len(blinks), rate, dur_min))
    if blinks:
        print('  durations (ms):', durs)

    # overwrite events_blinks.csv for sessions that had FaceMesh failure
    # (S1, S3, S4 — S2 and S5 already have correct data from FaceMesh)
    if label in ('S1', 'S3', 'S4'):
        out = sess + '/events_blinks.csv'
        rows = [{'type': 'blink', 't_start_s': b.t_start, 't_end_s': b.t_end,
                 'duration_ms': b.duration_ms} for b in blinks]
        pd.DataFrame(rows).to_csv(out, index=False)
        print('  -> saved {} events to {}'.format(len(rows), out))
