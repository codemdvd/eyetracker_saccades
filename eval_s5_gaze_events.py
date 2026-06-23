import sys, os
sys.path.insert(0, 'src')
import pandas as pd
from eye_tracker.events.gaze_events import extract_gaze_events

SESSION = 'scripts/sessions/2026-06-10_15-17-50_TOP5'

print('Extracting gaze events for new S5...')
ev_path = extract_gaze_events(SESSION)
ev = pd.read_csv(ev_path)

q = pd.read_csv(SESSION + '/quality.csv')
dur_min = len(q) / 30.0 / 60.0

fix = ev[ev['type'] == 'fixation']
sac = ev[ev['type'] == 'saccade']
mic = ev[ev['type'] == 'microsaccade']

bli_path = SESSION + '/events_blinks.csv'
bli = pd.read_csv(bli_path) if os.path.exists(bli_path) else pd.DataFrame()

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
