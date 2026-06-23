import sys, os
sys.path.insert(0, 'src')
import pandas as pd, json

sessions = [
    ('S1', 'scripts/sessions/2026-06-12_12-42-33_TOP1'),
    ('S2', 'scripts/sessions/2026-06-10_22-27-56_TOP2'),
    ('S3', 'scripts/sessions/2026-06-13_01-55-24_TOP3'),
    ('S4', 'scripts/sessions/2026-06-12_13-13-32_TOP4'),
    ('S5', 'scripts/sessions/2026-06-15_20-36-27_TOP5'),
]

for label, sess in sessions:
    meta_path = sess + '/metadata.json'
    fps = 30.0
    if os.path.exists(meta_path):
        with open(meta_path) as f:
            meta = json.load(f)
        fps = meta.get('capture', {}).get('measured_fps_mean', 30.0)

    bp = sess + '/events_blinks.csv'
    if not os.path.exists(bp):
        print(label + ': no blinks file  fps={:.0f}'.format(fps))
        continue

    try:
        b = pd.read_csv(bp)
    except Exception as e:
        print(label + ': empty/error  fps={:.0f}  ({})'.format(fps, e))
        continue

    if len(b) == 0:
        print(label + ': 0 blinks  fps={:.0f}'.format(fps))
        continue

    print(label + ' fps={:.0f}  n={}  cols={}'.format(fps, len(b), list(b.columns)))

    # find duration column
    dur_col = None
    for c in b.columns:
        if 'dur' in c.lower() or 'ms' in c.lower():
            dur_col = c
            break
    if dur_col:
        vals = pd.to_numeric(b[dur_col], errors='coerce').dropna()
        if len(vals):
            print('  {} min/mean/max: {:.1f}/{:.1f}/{:.1f}'.format(
                dur_col, vals.min(), vals.mean(), vals.max()))

    # show all rows
    print(b.to_string())
    print()
