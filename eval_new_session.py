import sys
sys.path.insert(0, 'src')
import pandas as pd
from eye_tracker.pipelines.calibration import evaluate_calibration
from eye_tracker.analysis.gaze_features import resolve_effective_degree, get_calibration_feature_columns

SESSION = 'scripts/sessions/2026-06-15_20-36-27'

t = pd.read_csv(SESSION + '/targets.csv')
pp = pd.read_csv(SESSION + '/pupil.csv', nrows=1)
n_calib = int((t['phase'] == 'calib').sum())
has_l2cs = 'l2cs_gaze_yaw' in pp.columns
print('Session:', SESSION.split('/')[-1])
print('Targets: {} calib + {} val  l2cs={}'.format(n_calib, int((t['phase']=='val').sum()), has_l2cs))
print()

feature_sets = ['hybrid', 'hybrid_head', 'landmark', 'geometry']
if has_l2cs:
    feature_sets += ['l2cs_hybrid', 'l2cs_hybrid_head']

print('=== Feature-set ablation ===')
for fs in feature_sets:
    cols = get_calibration_feature_columns(fs)
    eff_deg = resolve_effective_degree(cols, 2, n_calib_targets=n_calib)
    try:
        r = evaluate_calibration(SESSION, feature_set=fs, degree=eff_deg)
        vm = r['val_metrics']
        med = vm['validation_error_median_px']
        p95 = vm['validation_error_p95_px']
        print('  {:22s}  deg{}  med={:.1f}  p95={:.1f}'.format(fs, eff_deg, med, p95))
    except Exception as e:
        print('  {:22s}  ERROR: {}'.format(fs, e))

print()
try:
    r = evaluate_calibration(SESSION, feature_set='auto')
    vm = r['val_metrics']
    sel = r.get('selection_summary', {}).get('selected_feature_set', '?')
    med = vm['validation_error_median_px']
    p95 = vm['validation_error_p95_px']
    print('AUTO={}  med={:.1f}  p95={:.1f}'.format(sel, med, p95))
except Exception as e:
    print('AUTO ERROR: {}'.format(e))

# Gaze events stats from already-computed file
print()
print('=== Gaze events (from existing events_gaze.csv) ===')
import json
with open(SESSION + '/metadata.json') as f:
    meta = json.load(f)
dur_s = meta['capture']['duration_s']
dur_min = dur_s / 60.0

ev = pd.read_csv(SESSION + '/events_gaze.csv')
fix = ev[ev['type'] == 'fixation']
sac = ev[ev['type'] == 'saccade']
mic = ev[ev['type'] == 'microsaccade']

import os
bli_path = SESSION + '/events_blinks.csv'
bli = pd.read_csv(bli_path) if os.path.exists(bli_path) else pd.DataFrame()

n_fix = len(fix); med_fix = fix['duration_ms'].median() if n_fix else 0
n_sac = len(sac); amp_sac = sac['amplitude_px'].median() if n_sac else 0
n_mic = len(mic)
med_mic = mic['duration_ms'].median() if n_mic else 0
mean_mic = mic['duration_ms'].mean() if n_mic else 0
rate_mic = n_mic / dur_min
n_bli = len(bli); rate_bli = n_bli / dur_min

print('dur={:.1f}min fix={}(med={:.0f}ms) sac={}(amp_med={:.0f}px) micro={}(med={:.1f}ms,mean={:.1f}ms,rate={:.1f}/min) blinks={}({:.1f}/min)'.format(
    dur_min, n_fix, med_fix, n_sac, amp_sac, n_mic, med_mic, mean_mic, rate_mic, n_bli, rate_bli
))
