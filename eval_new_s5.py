import sys
sys.path.insert(0, 'src')
import pandas as pd
from eye_tracker.pipelines.calibration import evaluate_calibration
from eye_tracker.analysis.gaze_features import resolve_effective_degree, get_calibration_feature_columns
from eye_tracker.events.gaze_events import extract_gaze_events

SESSION = 'scripts/sessions/2026-06-10_15-17-50_TOP5'

t = pd.read_csv(SESSION + '/targets.csv')
pp = pd.read_csv(SESSION + '/pupil.csv', nrows=1)
n_calib = int((t['phase'] == 'calib').sum())
n_val   = int((t['phase'] == 'val').sum())
has_l2cs = 'l2cs_gaze_yaw' in pp.columns
print('S5 (new): ' + SESSION.split('/')[-1])
print('Targets: {} calib + {} val  l2cs={}'.format(n_calib, n_val, has_l2cs))
print()

# --- Feature-set ablation ---
print('=== Feature-set ablation ===')
feature_sets = ['hybrid', 'hybrid_head', 'landmark', 'geometry']
if has_l2cs:
    feature_sets += ['l2cs_hybrid', 'l2cs_hybrid_head']

for fs in feature_sets:
    cols = get_calibration_feature_columns(fs)
    eff_deg = resolve_effective_degree(cols, 2, n_calib_targets=n_calib)
    try:
        r = evaluate_calibration(SESSION, feature_set=fs, degree=eff_deg)
        vm = r['val_metrics']
        med = vm['validation_error_median_px']
        p95 = vm['validation_error_p95_px']
        print('S5  {:22s}  deg{}  med={:.1f}  p95={:.1f}'.format(fs, eff_deg, med, p95))
    except Exception as e:
        print('S5  {:22s}  ERROR: {}'.format(fs, e))

try:
    r = evaluate_calibration(SESSION, feature_set='auto')
    vm = r['val_metrics']
    sel = r.get('selection_summary', {}).get('selected_feature_set', '?')
    med = vm['validation_error_median_px']
    p95 = vm['validation_error_p95_px']
    print('S5  AUTO={}  med={:.1f}  p95={:.1f}'.format(sel, med, p95))
except Exception as e:
    print('S5  AUTO ERROR: {}'.format(e))

# --- Gaze events ---
print()
print('=== Gaze events ===')
try:
    ev_path = extract_gaze_events(SESSION)
    ev = pd.read_csv(ev_path)
    q = pd.read_csv(SESSION + '/quality.csv')
    # estimate duration from quality.csv rows (assume ~30 fps)
    dur_min = len(q) / 30.0 / 60.0

    fix = ev[ev['type'] == 'fixation']
    sac = ev[ev['type'] == 'saccade']
    mic = ev[ev['type'] == 'microsaccade']

    # blinks from separate file
    import os
    bli_path = SESSION + '/events_blinks.csv'
    if os.path.exists(bli_path):
        bli = pd.read_csv(bli_path)
    else:
        bli = pd.DataFrame()

    n_fix = len(fix)
    med_fix = fix['duration_ms'].median() if n_fix > 0 else 0
    n_sac = len(sac)
    amp_sac = sac['amplitude_px'].median() if n_sac > 0 else 0
    n_mic = len(mic)
    med_mic = mic['duration_ms'].median() if n_mic > 0 else 0
    mean_mic = mic['duration_ms'].mean() if n_mic > 0 else 0
    rate_mic = n_mic / dur_min if dur_min > 0 else 0
    n_bli = len(bli)
    rate_bli = n_bli / dur_min if dur_min > 0 else 0

    print('S5 dur={:.1f}min fix={}(med={:.0f}ms) sac={}(amp_med={:.0f}px) micro={}(med={:.1f}ms,mean={:.1f}ms,rate={:.1f}/min) blinks={}({:.1f}/min)'.format(
        dur_min, n_fix, med_fix, n_sac, amp_sac, n_mic, med_mic, mean_mic, rate_mic, n_bli, rate_bli
    ))
except Exception as e:
    print('Gaze events ERROR: {}'.format(e))
    import traceback; traceback.print_exc()
