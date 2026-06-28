# Eyetracker Saccades — Codebase Guide

A remote eye-tracking system built for a Master's thesis. It captures eye video at ~200 fps from a Daheng industrial camera (or any UVC webcam), detects the pupil and iris, optionally enriches the signal with L2CS-Net gaze predictions, fits a polynomial regression calibration model, and produces gaze-event timelines (fixations, saccades, microsaccades, blinks).

---

## How the data flows end-to-end

```
Camera  →  video.mp4+ frames.csv   (recorded live)
         ↓
      extract_pupil()              pupil.csv
         ↓
      add_gaze_extras.py           head_yaw, head_pitch, l2cs columns appended to pupil.csv
         ↓
      calibrate_pog()              pog.csv + calibration.json
         ↓
      extract_blinks()             events_blinks.csv
         ↓
      extract_gaze_events()        events_gaze.csv
         ↓
      generate_session_report()    report/session_report.json + PNG plots
```

---

## Top-level directory layout

```
eyetracker_saccades/
├── src/eye_tracker/       Core library (importable package)
├── scripts/               CLI entry points and GUI tools
├── gxipy/                 Daheng camera SDK (third-party, gitignored)
├── models/                L2CS-Net weights (gitignored)
├── scripts/sessions/      Recorded sessions (gitignored)
├── add_gaze_extras.py     Batch: add head pose + L2CS columns to pupil.csv
├── eval_candidates.py     Ad-hoc: compare feature-sets on candidate sessions
├── eval_new_s5.py         Ad-hoc: feature-set ablation for session S5
├── generate_thesis_figures.py  Batch: produce publication-ready figures
├── recompute_blinks_from_pupil.py  Fix blinks for sessions where FaceMesh fails
├── refilter_blinks.py     Re-apply physiological duration filter to existing CSVs
└── train_generalize.py    Fine-tune YOLO pupil segmentation model
```

---

## Session folder structure

Every recorded session lives in `scripts/sessions/<YYYY-MM-DD_HH-MM-SS_TOPN>/` and contains:

| File | Produced by | Contents |
|------|-------------|----------|
| `video.mp4` | `SessionRecorder` | Raw eye video |
| `frames.csv` | `SessionRecorder` | Per-frame wall-clock timestamps (`frame_id`, `t_capture_s`, `t_wall_iso`, `dropped_est`) |
| `metadata.json` | `SessionRecorder.write_metadata()` | Camera config, resolution, FPS summary, session notes |
| `targets.csv` | `run_targets_task()` | Calibration target positions and timing (`target_id`, `x_px`, `y_px`, `t_start_s`, `t_end_s`, `phase`) |
| `pupil.csv` | `extract_pupil()` | Per-frame pupil/iris measurements (see below) |
| `pog.csv` | `calibrate_pog()` | Per-frame point-of-gaze in screen pixels (`t_capture_s`, `pog_x`, `pog_y`, `ok`) |
| `calibration.json` | `calibrate_pog()` | Fitted model coefficients, feature set, validation error |
| `events_blinks.csv` | `extract_blinks()` | Blink events (`type`, `t_start_s`, `t_end_s`, `duration_ms`) |
| `events_gaze.csv` | `extract_gaze_events()` | Fixations, saccades, microsaccades (`type`, `t_start_s`, `t_end_s`, ...) |
| `report/` | `generate_session_report()` | `session_report.json` + PNG plots |

### Key columns in `pupil.csv`

| Column | What it is |
|--------|-----------|
| `t_capture_s` | Frame timestamp from `perf_counter` |
| `frame_id` | Integer frame index matching `frames.csv` |
| `pupil_u`, `pupil_v` | Pupil centre in normalised frame coordinates [0–1] |
| `pupil_conf` | Detector confidence (0–1) |
| `selected_iris_rel_x`, `selected_iris_rel_y` | Iris centre position relative to eye corners [-1, 1] |
| `left_eye_aspect_ratio`, `right_eye_aspect_ratio` | EAR computed by the pupil pipeline from MediaPipe landmarks |
| `head_yaw_norm`, `head_pitch_norm` | Head pose from MediaPipe nasion offset (added by `add_gaze_extras.py`) |
| `l2cs_gaze_yaw`, `l2cs_gaze_pitch` | Gaze direction from L2CS-Net, in radians (added by `add_gaze_extras.py`) |

---

## `src/eye_tracker/` — module reference

### `capture/` — camera abstraction and recording

#### `camera_source.py`

Defines a backend-agnostic camera interface so the rest of the code never talks to hardware directly.

**`CameraSource` (ABC)**
Abstract base class. Every concrete camera must implement `open()`, `read()`, `close()`, `actual_width`, `actual_height`, `reported_fps`, and `backend_name`. `read()` always returns a BGR numpy array (or `None` on a dropped frame).

**`OpenCVCameraSource(CameraSource)`**
Wraps `cv2.VideoCapture`. Opens with `CAP_DSHOW` on Windows first, falls back to the default backend. Sets requested width/height/fps via `CAP_PROP_*`.
- Constructor: `camera_index`, `width`, `height`, `fps`
- `open()` — opens the device and reads actual resolution from the driver
- `read()` — grabs the next BGR frame
- `close()` — releases `VideoCapture`

**`DahengCameraSource(CameraSource)`**
Wraps `gxipy` (Daheng Galaxy SDK). Configures sensor ROI, exposure, gain, and pixel format (`MONO8`). Converts each frame `MONO8 → BGR` internally so downstream code sees the same format as OpenCV.
- Constructor: `device_index` (1-based), `exposure`, `gain`, `roi_width`, `roi_height`, `roi_offset_x`, `roi_offset_y`
- `open()` — opens device, sets ROI, calls `stream_on()`
- `read()` — fetches one frame from the Daheng stream, converts to BGR
- `close()` — calls `stream_off()` then `close_device()`
- `reported_fps` returns `0.0` (gxipy does not expose FPS; measure from `frames.csv`)

**`create_camera_source(backend, ...)`**
Factory function. `backend='opencv'` → `OpenCVCameraSource`, `backend='daheng'` → `DahengCameraSource`. This is the only function scripts need to call.

---

#### `recorder.py`

Captures video and timestamps in a background thread.

**`RecorderMetadata` (dataclass)**
All session metadata (session ID, timestamps, camera config, codec, paths). Serialised to `metadata.json`.

**`SessionRecorder`**
Runs camera capture in a daemon thread. Writes video to `video.mp4` (or `.avi` fallback) and timestamps to `frames.csv`.
- Constructor: `session_id`, `video_path`, `frames_csv_path`, `camera_source` (optional — if `None`, creates `OpenCVCameraSource` from index/width/height/fps)
- `start()` — opens camera, starts background thread
- `stop()` — signals thread to stop, waits for join
- `write_metadata(metadata_path, extra)` — serialises `RecorderMetadata` to JSON, adds capture timing stats from `frames.csv`

---

### `vision/` — per-frame computer vision

#### `eye_roi.py`

Extracts eye regions and landmark features from a full frame using MediaPipe FaceMesh.

**`EyeROI` (frozen dataclass)**
Carries everything computed for one eye in one frame:
- `roi_bgr` — cropped BGR image of the eye region
- `iris_rel_x`, `iris_rel_y` — iris centre in eye-local coordinates (−1 to +1 relative to width/height)
- `eye_open_ratio` — eye height / eye width (used as EAR proxy)
- `corner_*_norm`, `iris_center_*_norm` — absolute positions normalised to frame size
- `eye_angle_rad` — horizontal tilt of the eye axis

**`FaceMeshEyeROI`**
Runs MediaPipe FaceMesh on each frame and extracts both eye ROIs.
- `extract_eyes(bgr_frame, margin=0.35)` → `(left: EyeROI | None, right: EyeROI | None)` — main per-frame call; returns `None` for each eye if FaceMesh cannot detect a face
- `get_head_pose_features()` → `{'head_yaw_norm': float, 'head_pitch_norm': float} | None` — must be called after `extract_eyes()`; computes head rotation from nose tip vs inner eye corner positions, normalised by inter-canthus distance
- `get_face_crop(bgr_frame, margin=0.15)` → `np.ndarray | None` — returns the face bounding-box crop; used to feed L2CS-Net
- `close()` — releases MediaPipe resources

> **Limitation**: FaceMesh requires a face with nose visible. The Daheng camera crops to 1440×480 (eyes + forehead only), so FaceMesh fails for sessions recorded with it. The pupil pipeline handles this gracefully by falling back to iris landmarks only.

---

#### `facemesh.py`

Standalone EAR (Eye Aspect Ratio) computation, used by the blink extraction pipeline.

**`EarResult` (frozen dataclass)**
`ear` (average), `ear_left`, `ear_right`.

**`_ear_from_points(p1..p6)`**
Computes EAR = `(||p2−p6|| + ||p3−p5||) / (2·||p1−p4||)` from six 2-D landmark points.

**`FaceMeshEar`**
Opens a second FaceMesh instance (separate from `FaceMeshEyeROI`, higher confidence thresholds).
- `compute_ear(bgr_frame)` → `EarResult | None` — runs FaceMesh, computes EAR for both eyes; returns `None` if no face detected

---

#### `blink.py`

Detects blinks from a sequence of EAR values.

**`BlinkEvent` (frozen dataclass)**
`t_start`, `t_end`, `duration_ms`.

**`detect_blinks_from_ear(t, ear, ear_threshold, min_frames, merge_gap_s, min_duration_ms, max_duration_ms)`**
State-machine detector:
1. A "blink region" starts when `ear < ear_threshold` for at least `min_frames` consecutive frames.
2. Adjacent blink regions separated by ≤ `merge_gap_s` are merged into one.
3. Only events within `[min_duration_ms, max_duration_ms]` survive (physiological filter: 80–800 ms).

The `min_frames` guard was calibrated for 30 fps (6 frames ≈ 200 ms). At 200 fps it admits 28 ms events — hence the explicit duration floor.

---

#### `l2cs_predictor.py`

Runs L2CS-Net gaze estimation on face crops.

**`L2CSPredictor`**
Loads a pretrained ResNet-50 L2CS-Net checkpoint (from Gaze360 dataset).
- Constructor: `weights_path`, `device` (`'cpu'` or `'cuda'`)
- `predict(face_bgr)` → `(gaze_yaw_rad, gaze_pitch_rad) | None` — single-frame convenience wrapper
- `predict_batch(faces_bgr, batch_size=64)` → `list[(yaw, pitch) | None]` — processes a list of crops in batches; crops are resized to 448×448 internally. Yaw > 0 means looking right; pitch > 0 means looking down.

---

### `pupil/` — pupil detection

#### `detector_base.py`

Defines the `PupilDetection` result type and two concrete detector classes.

**`PupilDetection` (frozen dataclass)**
`cx`, `cy` (centre in ROI pixels), `conf` (0–1), `method` (string tag), `area_px` (optional).

**`PupilDetector` (Protocol)**
`detect(roi_bgr) → PupilDetection | None`. Any object matching this signature can be used as a detector.

**`BaselinePupilDetector`**
Delegates to `detect_pupil_center()` from `pupil_baseline.py`.

**`YoloSegPupilDetector`**
Delegates to `PupilDetectorYoloSeg` from `detector_yolo.py`.

**`create_pupil_detector(detector_name, yolo_weights_path, ...)`**
Factory. `detector_name='baseline'` or `'yolo'`.

---

#### `pupil_baseline.py`

Classical (non-ML) pupil detector.

**`PupilResult` (dataclass)**
`cx`, `cy`, `conf`, `method`.

**`_remove_glints(gray)`**
Inpaints bright specular reflections (glints) before thresholding, to avoid false pupils.

**`find_glint_center(roi_bgr)`** → `(x, y) | None`
Finds the brightest local maximum — typically the IR LED reflection. Not currently used for calibration features (removed from the feature set), but available for diagnostics.

**`detect_pupil_center(roi_bgr)`** → `PupilResult | None`
Main detector:
1. Converts to grayscale, removes glints
2. Applies adaptive threshold + morphological opening
3. Filters contours by circularity and area
4. Returns the best candidate's centroid

---

#### `detector_yolo.py`

YOLO-based pupil segmentation detector.

**`YoloPupilOut` (dataclass)**
`cx`, `cy`, `conf`, `area`.

**`PupilDetectorYoloSeg`**
Loads a fine-tuned YOLO segmentation model (trained on exported ROI crops from this project).
- `detect(roi_bgr)` → `YoloPupilOut | None` — runs inference, extracts mask centroid from the highest-confidence detection

---

### `pipelines/` — offline processing pipelines

#### `pipelines/pupil.py`

Produces `pupil.csv` from `video.mp4` + `frames.csv`.

**`extract_pupil(session_dir, ...)`**
Main entry point. For each video frame:
1. Runs `FaceMeshEyeROI.extract_eyes()` to get left/right ROIs
2. Runs the pupil detector on each ROI
3. Picks the "selected" eye (fixed side or best confidence per sliding window)
4. Records pupil position, iris position, EAR, and quality flags

Key parameters:
- `detector_name` — `'baseline'` or `'yolo'`
- `eye_mode` — `'fixed'` (always use the eye picked at startup) or `'best'` (re-evaluate every N frames)
- `min_conf` — minimum pupil detection confidence to mark a frame as valid
- `pick_window_frames` — how often to re-evaluate the best eye (used in `'best'` mode)

Supports parallel processing (`_run_pupil_parallel`): splits the video into chunks and uses `multiprocessing` for speed.

**`_iris_expected_pupil(eye_roi, frame_w, frame_h)`**
Converts iris landmark coordinates to a pupil position prior — used to score baseline detector candidates when multiple contours compete.

**`_score_detection_candidate(...)`**
Ranks a pupil candidate by combining: iris prior proximity, circularity, contrast, area.

**`_select_fixed_eye(session_dir, ...)`**
Analyses the first N frames to decide which eye (left/right) to track for the whole session.

---

#### `pipelines/calibration.py`

Fits the gaze calibration model and produces `pog.csv` + `calibration.json`.

**Mapping model classes**

| Class | Algorithm |
|-------|-----------|
| `PolynomialRidgeMapping` | Polynomial features + Ridge regression: `W = (ΦᵀΦ + αI)⁻¹ΦᵀY` |
| `RBFKernelMapping` | Radial basis function kernel regression |
| `TPSMapping` | Thin-plate spline interpolation |
| `MLPMapping` | Small MLP (Pytorch), used in experiments only |

`PolynomialRidgeMapping` is the default and the one evaluated in the thesis.

**`_polynomial_design_matrix(x, degree)`**
Builds the polynomial feature matrix Φ from input `x` (n_samples × n_features) up to degree `degree` (cross-terms included).

**`_fit_mapping(df, feature_cols, x_col, y_col, degree, alpha)`**
Fits a `PolynomialRidgeMapping`: extracts features + targets, builds Φ, solves the ridge normal equations.

**`_resolve_feature_set(session_dir, feature_set, ...)`**
Implements the `AUTO` selection logic:
- Tries each predefined feature subset independently (e.g., `'basic'`, `'geometry'`, `'rich'`, `'landmark'`, `'hybrid'`)
- Fits each on calibration targets and measures validation error
- Returns the subset with the lowest validation error

**`calibrate_pog(session_dir, ...)`**
Top-level function. Reads `pupil.csv` + `targets.csv`, calls `_resolve_feature_set`, fits the best model, applies it to all frames to produce `pog_x`/`pog_y`, applies exponential display smoothing, writes `pog.csv` and `calibration.json`.

**`evaluate_calibration(session_dir, ...)`**
Evaluates an existing calibration without refitting: loads `calibration.json`, applies the model, computes error metrics (mean error, precision, RMS).

**`load_calibration(session_dir)`**
Loads a saved `calibration.json` back into a `PolynomialRidgeMapping` object so it can be used in the real-time tracker.

**`_apply_display_smoothing(pog, tau_s, reset_gap_s, t)`**
Exponential moving average with gap detection: if a gap > `reset_gap_s` seconds occurs (e.g., blink), the smoother resets to avoid smearing across the gap.

---

#### `pipelines/blinks.py`

Produces `events_blinks.csv` by running `FaceMeshEar` frame-by-frame on the recorded video.

**`extract_blinks(session_dir, ear_threshold, min_frames, merge_gap_s, save_ear, log)`**
Reads `video.mp4` + `frames.csv`, runs `FaceMeshEar.compute_ear()` on every frame, collects the EAR time series, calls `detect_blinks_from_ear()`, writes `events_blinks.csv`.

Supports parallel processing (`_run_blinks_parallel`): splits video into chunks.

> **Note**: FaceMesh requires the full face. For sessions recorded with the Daheng camera crop (eyes + forehead only), use `recompute_blinks_from_pupil.py` instead, which reads the EAR proxy columns already in `pupil.csv`.

---

### `events/` — gaze event detection

#### `gaze_events.py`

Segments `pog.csv` into fixations, saccades, and microsaccades.

**`extract_gaze_events(session_dir, velocity_threshold_px_s, min_fixation_ms, min_saccade_ms, microsaccade_lambda, ...)`**
Reads `pog.csv`, calls `_segment_pog_events()` and `_segment_microsaccades()`, writes `events_gaze.csv`.

**`_segment_pog_events(df_pog, velocity_threshold_px_s, ...)`**
Velocity-based segmentation:
1. Computes per-sample gaze velocity (px/s) after median smoothing
2. Frames above `velocity_threshold_px_s` → saccade candidates
3. Remaining contiguous blocks long enough → fixation candidates
4. Filters by minimum duration

**`_savgol_velocity(x, y, t)`**
Computes velocity using a Savitzky–Golay derivative (smoother than finite differences for noisy data).

**`_segment_microsaccades(fixation_samples, microsaccade_lambda, ...)`**
Detects microsaccades within fixation periods using the Engbert–Kliegl λ threshold: event if velocity > λ · median(velocity).

---

### `analysis/` — feature engineering

#### `gaze_features.py`

Defines which input features go into the calibration model and builds the feature matrix.

**`get_calibration_feature_columns(feature_set)`** → `list[str]`
Returns the column names for a named feature set:

| Name | Features |
|------|---------|
| `'basic'` | `pupil_u`, `pupil_v` |
| `'geometry'` | Basic + iris relative position |
| `'rich'` | Geometry + eye open ratio, eye width/height |
| `'landmark'` | Rich + head yaw/pitch from MediaPipe |
| `'hybrid'` | Landmark + L2CS gaze yaw/pitch |
| `'l2cs_only'` | Only L2CS yaw/pitch |
| `'auto'` | Triggers `_resolve_feature_set()` at calibration time |

**`resolve_effective_degree(n_features, requested_degree)`**
Returns degree 1 if `n_features > 2` (to avoid combinatorial explosion of cross-terms), otherwise uses the requested degree.

**`add_geometry_feature_columns(df)`**
Computes derived geometric features (e.g., inter-pupil distance, gaze angle) and appends them to a DataFrame in place.

**`build_feature_matrix(df, feature_columns)`** → `np.ndarray`
Extracts the listed columns from a DataFrame and returns a (n_samples × n_features) float array.

**`extract_frame_geometry_features(eye_roi_left, eye_roi_right, pupil_left, pupil_right, ...)`** → `dict`
Per-frame version: computes all geometry features from one pair of `EyeROI` objects + pupil detections. Used by the real-time tracker.

---

#### `session_analysis.py`

Utilities that operate on full session DataFrames.

**`ensure_targets_phase(df_targets)`**
Normalises the `phase` column to `'calib'` / `'val'` — fills in the default split (first 9 targets = calibration, rest = validation) if the column is missing or corrupt.

**`annotate_samples_with_targets(df_samples, df_targets, time_col)`**
Joins every pupil/pog sample to the target that was active at that timestamp. Adds columns: `target_active`, `target_id`, `target_x`, `target_y`, `target_phase`.

**`build_quality_table(df_pupil, df_targets, min_conf)`**
Merges pupil and target data, adds quality flags (`pupil_ok`, `roi_ok`, `conf_ok`, `blink`) per frame. Used by the report generator and diagnostic tools.

**`summarize_capture_timing(df_frames)`**
Computes FPS statistics (mean, std, drop rate) from `frames.csv`. Embedded in `metadata.json`.

---

### `io/` — session file management

#### `session_layout.py`

**`SessionPaths` (dataclass)**
Holds all file paths for a session: `session_dir`, `video_path`, `frames_csv_path`, `metadata_path`, etc.

**`make_session_id()`**
Returns a timestamp string like `2026-06-12_12-42-33`.

**`create_session(out_root)`** → `SessionPaths`
Creates the session directory and returns a `SessionPaths` object. The session directory name includes the timestamp.

---

### `protocol/` — calibration target presentation

#### `targets.py`

**`TargetPoint` (dataclass)**
`x_px`, `y_px`, `radius`, `color`.

**`thirteen_point_layout(screen_w, screen_h)`**, `twenty_five_point_layout`, `thirty_four_point_layout`, `fifty_eight_point_layout`
Return a list of `TargetPoint` objects distributed across the screen (grid + corners + centre). Higher point counts give more calibration data at the cost of subject fatigue.

**`run_targets_task(targets, hold_s, inter_s, on_target_start, on_target_end, log)`**
Drives the calibration sequence: displays each target for `hold_s` seconds with `inter_s` inter-stimulus interval, calls the provided callbacks at start/end of each target. Writes `targets.csv`.

---

### `reports/` — session report generation

#### `session_report.py`

**`generate_session_report(session_dir, min_conf, log)`**
Reads all session CSVs, computes summary statistics, generates:
- `report/session_report.json` — structured metrics (validation error, blink rate, saccade count, etc.)
- `report/validation_error.png` — per-target gaze error bar chart
- `report/validation_trace.png` — predicted vs actual gaze positions
- `report/pog_heatmap.png` — density map of all gaze estimates
- `report/quality.png` — pupil confidence and quality flags over time

Helper functions (all private):
- `_validation_frame_table` — aligns pog.csv with targets.csv on the validation phase
- `_validation_metrics` — computes mean/median/RMS error per target
- `_precision_metrics` — intra-target dispersion (spatial precision)
- `_blink_metrics` — blink count and rate
- `_event_metrics` — fixation/saccade counts and durations

---

## `scripts/` — user-facing entry points

### Primary workflow scripts

| Script | What it does |
|--------|-------------|
| `run_protocol.py` | All-in-one: opens camera, shows calibration targets, records session. Pass `--camera`, `--fps`, `--hold`, `--points` |
| `session_recorder.py` | Records camera only (no targets). Legacy standalone script |
| `extract_pupil.py` | Runs `extract_pupil()` on a session directory |
| `calibrate_pog.py` | Runs `calibrate_pog()` — fits calibration, writes `pog.csv` |
| `extract_blinks.py` | Runs `extract_blinks()` — writes `events_blinks.csv` |
| `extract_gaze_events.py` | Runs `extract_gaze_events()` — writes `events_gaze.csv` |
| `generate_report.py` | Runs `generate_session_report()` — writes `report/` folder |

### GUI and interactive tools

| Script | What it does |
|--------|-------------|
| `gui_main.py` | PySide6 GUI that wraps the entire pipeline: record → process → view. Designed for experiment use without a terminal |
| `realtime_tracker.py` | Live gaze display: loads a saved calibration from a session and shows where the subject is looking in real time. Requires calibration to have been run first |
| `session_viewer.py` | Offline playback: scrubs through video.mp4 frame by frame, overlays FaceMesh landmarks, shows calibration targets and PoG |

### Batch and diagnostic tools

| Script | What it does |
|--------|-------------|
| `evaluate_sessions.py` | Scans a sessions root folder, generates missing reports, prints a comparison table across all sessions |
| `sweep_calibration_params.py` | Grid search over calibration hyperparameters (feature set, degree, alpha, etc.); logs results to CSV |
| `diagnose_pupil_localization.py` | Computes per-target pupil dispersion and compares it to iris dispersion — helps diagnose whether the pupil detector is the bottleneck |
| `export_roi_dataset.py` | Exports eye ROI crops from video to PNG files for manual annotation or detector benchmarking (input to the YOLO fine-tuning pipeline) |

---

## Root-level analysis scripts

These are one-off research scripts not part of the core library.

| Script | Purpose |
|--------|---------|
| `add_gaze_extras.py` | Adds `head_yaw_norm`, `head_pitch_norm`, `l2cs_gaze_yaw`, `l2cs_gaze_pitch` columns to an existing `pupil.csv`. Uses a producer/consumer architecture: MediaPipe runs on the main thread; L2CS-Net GPU inference runs in a background thread to maximise throughput |
| `recompute_blinks_from_pupil.py` | Re-detects blinks for sessions where FaceMesh failed (Daheng camera crop). Reads `left_eye_aspect_ratio`/`right_eye_aspect_ratio` from `pupil.csv`, computes an adaptive threshold µ−2σ per session, calls `detect_blinks_from_ear()`, overwrites `events_blinks.csv` for S1/S3/S4 |
| `refilter_blinks.py` | Re-applies the 80–800 ms physiological filter to already-saved `events_blinks.csv` files without re-running the full pipeline |
| `eval_candidates.py` | Ad-hoc ablation: compares feature sets (`hybrid`, `landmark`, `geometry`, etc.) on a fixed list of candidate sessions |
| `eval_new_s5.py` | Same ablation focused on session S5 |
| `generate_thesis_figures.py` | Generates the three figures used in the thesis: cross-subject bar chart, feature-set comparison, per-target heatmap for S1 |
| `train_generalize.py` | Fine-tunes the YOLO pupil segmentation model with augmentation tuned for cross-subject generalisation |

---

## Typical usage sequence (command line)

```bash
# 1. Record a session (camera index 1 = Daheng, 200 fps)
python scripts/run_protocol.py --camera 1 --fps 200 --out scripts/sessions

# 2. Extract pupil signal
python scripts/extract_pupil.py --session scripts/sessions/2026-06-28_10-00-00_TOP1

# 3. Add L2CS gaze features (optional, needs GPU for speed)
python add_gaze_extras.py scripts/sessions/2026-06-28_10-00-00_TOP1 --device cuda

# 4. Fit calibration model
python scripts/calibrate_pog.py --session scripts/sessions/2026-06-28_10-00-00_TOP1 --feature-set auto

# 5. Detect blinks (FaceMesh available) or recompute from pupil.csv (Daheng crop)
python scripts/extract_blinks.py --session scripts/sessions/2026-06-28_10-00-00_TOP1
# or:
python recompute_blinks_from_pupil.py

# 6. Detect gaze events
python scripts/extract_gaze_events.py --session scripts/sessions/2026-06-28_10-00-00_TOP1

# 7. Generate report
python scripts/generate_report.py --session scripts/sessions/2026-06-28_10-00-00_TOP1

# 8. Compare sessions
python scripts/evaluate_sessions.py --root scripts/sessions
```
