import sys
sys.path.insert(0, 'src')
import pandas as pd
from eye_tracker.pipelines.calibration import evaluate_calibration
from eye_tracker.analysis.gaze_features import resolve_effective_degree, get_calibration_feature_columns

candidates = [
    'scripts/sessions/2026-06-10_14-07-34',
    'scripts/sessions/2026-06-10_15-17-50',
]

for SESSION in candidates:
    name = SESSION.split('/')[-1]
    t = pd.read_csv(SESSION + '/targets.csv')
    pp = pd.read_csv(SESSION + '/pupil.csv', nrows=1)
    n_calib = int((t['phase'] == 'calib').sum())
    has_l2cs = 'l2cs_gaze_yaw' in pp.columns
    print('=== ' + name + '  calib=' + str(n_calib) + '  l2cs=' + str(has_l2cs) + ' ===')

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
            print('  {:22s}  deg{}  med={:.1f}  p95={:.1f}'.format(fs, eff_deg, med, p95))
        except Exception as e:
            print('  {:22s}  ERROR: {}'.format(fs, e))

    try:
        r = evaluate_calibration(SESSION, feature_set='auto')
        vm = r['val_metrics']
        sel = r.get('selection_summary', {}).get('selected_feature_set', '?')
        med = vm['validation_error_median_px']
        p95 = vm['validation_error_p95_px']
        print('  AUTO={}  med={:.1f}  p95={:.1f}'.format(sel, med, p95))
    except Exception as e:
        print('  AUTO ERROR: {}'.format(e))
    print()
