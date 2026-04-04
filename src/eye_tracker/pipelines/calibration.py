from __future__ import annotations

from pathlib import Path
from typing import Callable, Optional

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import Pipeline


def _fit_mapping(X: np.ndarray, Y: np.ndarray, degree: int = 2, alpha: float = 1e-3):
    model = Pipeline([
        ("poly", PolynomialFeatures(degree=degree, include_bias=True)),
        ("ridge", Ridge(alpha=alpha)),
    ])
    model.fit(X, Y)
    return model


def calibrate_pog(
    session_dir: str | Path,
    degree: int = 2,
    alpha: float = 1e-3,
    min_conf: float = 0.30,
    use_last_seconds: float = 0.40,
    log: Optional[Callable[[str], None]] = None,
) -> Path:
    session_dir = Path(session_dir)
    targets_path = session_dir / "targets.csv"
    pupil_path = session_dir / "pupil.csv"

    if not targets_path.exists():
        raise FileNotFoundError(targets_path)
    if not pupil_path.exists():
        raise FileNotFoundError(pupil_path)

    def _log(s: str) -> None:
        if log:
            log(s)

    df_t = pd.read_csv(targets_path)
    df_all = pd.read_csv(pupil_path)

    df_p = df_all[(df_all["ok"] == 1) & (df_all["conf"] >= min_conf)].copy()
    if df_p.empty:
        raise RuntimeError("No valid pupil samples after filtering. Lower min_conf or check pupil extraction.")

    X_list = []
    Y_list = []

    used_targets = 0
    for _, row in df_t.iterrows():
        t_start = float(row["t_start_s"])
        t_end = float(row["t_end_s"])
        tx = float(row["x_px"])
        ty = float(row["y_px"])

        t0 = max(t_start, t_end - use_last_seconds)
        seg = df_p[(df_p["t_capture_s"] >= t0) & (df_p["t_capture_s"] <= t_end)]
        if len(seg) < 5:
            continue

        px = float(np.median(seg["pupil_u"]))
        py = float(np.median(seg["pupil_v"]))

        X_list.append([px, py])
        Y_list.append([tx, ty])
        used_targets += 1

    if len(X_list) < 6:
        raise RuntimeError(f"Not enough calibration points used ({len(X_list)}). Increase hold time or relax filters.")

    X = np.array(X_list, dtype=np.float32)
    Y = np.array(Y_list, dtype=np.float32)

    model = _fit_mapping(X, Y, degree=degree, alpha=alpha)

    X_all = df_all[["pupil_u", "pupil_v"]]
    ok_mask = (df_all["ok"].astype(int).to_numpy() == 1)

    pred = np.full((len(df_all), 2), np.nan, dtype=np.float32)
    pred[ok_mask] = model.predict(X_all[ok_mask])

    df_pog = pd.DataFrame({
        "frame_id": df_all["frame_id"],
        "t_capture_s": df_all["t_capture_s"],
        "pog_x": pred[:, 0],
        "pog_y": pred[:, 1],
        "conf": df_all.get("conf", 0.0),
        "ok": df_all["ok"],
    })

    out_pog = session_dir / "pog.csv"
    df_pog.to_csv(out_pog, index=False)

    pred_cal = model.predict(X)
    err = np.linalg.norm(pred_cal - Y, axis=1)
    _log(f"[Calib] targets_used={used_targets} | mean_err_px={err.mean():.2f} | median_err_px={np.median(err):.2f}")
    _log(f"[Calib] Wrote {out_pog.name}")
    return out_pog