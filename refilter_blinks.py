"""Re-apply physiological duration filter to existing blink CSVs."""
import sys, os
sys.path.insert(0, 'src')
import pandas as pd
from eye_tracker.vision.blink import BlinkEvent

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
    bp = sess + '/events_blinks.csv'
    if not os.path.exists(bp):
        print(label + ': no file')
        continue
    try:
        b = pd.read_csv(bp)
    except Exception:
        # empty file = 0 blinks
        print(label + ': 0 blinks (empty file, unchanged)')
        continue

    if len(b) == 0:
        print(label + ': 0 blinks (empty dataframe, unchanged)')
        continue

    raw_n = len(b)
    b_filtered = b[
        (b['duration_ms'] >= MIN_DUR_MS) &
        (b['duration_ms'] <= MAX_DUR_MS)
    ].copy()
    filtered_n = len(b_filtered)

    # Save filtered version back
    b_filtered.to_csv(bp, index=False)
    print(label + ': {} -> {} blinks (filter {}-{} ms)'.format(
        raw_n, filtered_n, int(MIN_DUR_MS), int(MAX_DUR_MS)))
    if filtered_n > 0:
        print('  durations: ' + ', '.join('{:.0f}'.format(d) for d in b_filtered['duration_ms']))
