import sys
sys.path.insert(0, 'src')
import cv2
import numpy as np
from eye_tracker.vision.facemesh import FaceMeshEar

sessions = [
    ('S1', 'scripts/sessions/2026-06-12_12-42-33_TOP1'),
    ('S3', 'scripts/sessions/2026-06-13_01-55-24_TOP3'),
    ('S4', 'scripts/sessions/2026-06-12_13-13-32_TOP4'),
    ('S2', 'scripts/sessions/2026-06-10_22-27-56_TOP2'),
]

EAR_THRESHOLD = 0.20
SAMPLE_EVERY = 50   # check every 50th frame to keep it fast
N_SAMPLE = 200      # max samples per session

for label, sess in sessions:
    vp = sess + '/video.mp4'
    cap = cv2.VideoCapture(vp)
    fm = FaceMeshEar()

    ear_vals = []
    face_ok_count = 0
    total = 0
    below_thresh = 0

    while len(ear_vals) < N_SAMPLE:
        ret, frame = cap.read()
        if not ret:
            break
        total += 1
        if total % SAMPLE_EVERY != 0:
            continue
        res = fm.compute_ear(frame)
        if res is not None:
            face_ok_count += 1
            ear_vals.append(res.ear)
            if res.ear < EAR_THRESHOLD:
                below_thresh += 1

    cap.release()
    fm.close()

    if ear_vals:
        arr = ear_vals
        print('{} face_ok={}/{} ear_min={:.3f} ear_mean={:.3f} ear_max={:.3f} below_thresh={}/{} ({:.1f}%)'.format(
            label, face_ok_count, len(ear_vals),
            min(arr), sum(arr)/len(arr), max(arr),
            below_thresh, len(arr), 100*below_thresh/len(arr)
        ))
    else:
        print('{}: no EAR values (face not detected)'.format(label))
