from __future__ import annotations

import json
from itertools import combinations_with_replacement
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import pandas as pd

from eye_tracker.analysis import (
    CALIB_PHASE,
    DEFAULT_PUPIL_SMOOTH_WINDOW,
    DEFAULT_PUPIL_STABILITY_THRESHOLD,
    DEFAULT_PUPIL_STABILITY_Z,
    DEFAULT_PUPIL_VELOCITY_FLOOR,
    VALIDATION_PHASE,
    build_feature_matrix,
    build_quality_table,
    ensure_targets_phase,
    get_calibration_feature_columns,
    read_optional_csv,
    resolve_effective_degree,
    summarize_quality_table,
)

DEFAULT_DISPLAY_SMOOTHING_TAU_S = 0.10
DEFAULT_DISPLAY_RESET_GAP_S = 0.20


@dataclass
class PolynomialRidgeMapping:
    degree: int
    alpha: float
    feature_columns: list[str]
    weights: np.ndarray
    feature_mean: np.ndarray
    feature_scale: np.ndarray

    def predict(self, x: np.ndarray) -> np.ndarray:
        x_arr = np.asarray(x, dtype=np.float64)
        if x_arr.ndim != 2:
            raise ValueError("Expected X with shape (n_samples, n_features).")
        if x_arr.shape[1] != len(self.feature_columns):
            raise ValueError(
                f"Expected {len(self.feature_columns)} features, got {x_arr.shape[1]}."
            )
        scale = np.where(np.abs(self.feature_scale) > 1e-6, self.feature_scale, 1.0)
        x_norm = (x_arr - self.feature_mean) / scale
        return _polynomial_design_matrix(x_norm, self.degree) @ self.weights

    def to_dict(self) -> dict:
        return {
            "degree": int(self.degree),
            "alpha": float(self.alpha),
            "feature_columns": list(self.feature_columns),
            "weights": self.weights.tolist(),
            "feature_mean": self.feature_mean.tolist(),
            "feature_scale": self.feature_scale.tolist(),
        }

    @classmethod
    def from_dict(cls, payload: dict) -> "PolynomialRidgeMapping":
        feature_columns = [str(col) for col in payload.get("feature_columns", ["pupil_u_smooth", "pupil_v_smooth"])]
        n_features = len(feature_columns)
        feature_mean = np.asarray(payload.get("feature_mean", [0.0] * n_features), dtype=np.float64)
        feature_scale = np.asarray(payload.get("feature_scale", [1.0] * n_features), dtype=np.float64)
        if feature_mean.shape != (n_features,):
            feature_mean = np.zeros(n_features, dtype=np.float64)
        if feature_scale.shape != (n_features,):
            feature_scale = np.ones(n_features, dtype=np.float64)
        feature_scale = np.where(np.abs(feature_scale) > 1e-6, feature_scale, 1.0)
        return cls(
            degree=int(payload["degree"]),
            alpha=float(payload.get("alpha", 0.0)),
            feature_columns=feature_columns,
            weights=np.asarray(payload["weights"], dtype=np.float64),
            feature_mean=feature_mean,
            feature_scale=feature_scale,
        )


@dataclass
class RBFKernelMapping:
    feature_columns: list[str]
    feature_mean: np.ndarray
    feature_scale: np.ndarray
    X_fit: np.ndarray       # normalized training X, shape (n_train, n_features)
    dual_coef: np.ndarray   # shape (n_train, 2)
    gamma: float

    def predict(self, x: np.ndarray) -> np.ndarray:
        x_arr = np.asarray(x, dtype=np.float64)
        if x_arr.ndim != 2:
            raise ValueError("Expected X with shape (n_samples, n_features).")
        scale = np.where(np.abs(self.feature_scale) > 1e-6, self.feature_scale, 1.0)
        x_norm = (x_arr - self.feature_mean) / scale
        diff = x_norm[:, None, :] - self.X_fit[None, :, :]
        K = np.exp(-self.gamma * (diff ** 2).sum(axis=2))
        return K @ self.dual_coef

    def to_dict(self) -> dict:
        return {
            "model_type": "rbf_kernel",
            "feature_columns": list(self.feature_columns),
            "feature_mean": self.feature_mean.tolist(),
            "feature_scale": self.feature_scale.tolist(),
            "X_fit": self.X_fit.tolist(),
            "dual_coef": self.dual_coef.tolist(),
            "gamma": float(self.gamma),
        }

    @classmethod
    def from_dict(cls, payload: dict) -> "RBFKernelMapping":
        return cls(
            feature_columns=[str(c) for c in payload["feature_columns"]],
            feature_mean=np.asarray(payload["feature_mean"], dtype=np.float64),
            feature_scale=np.asarray(payload["feature_scale"], dtype=np.float64),
            X_fit=np.asarray(payload["X_fit"], dtype=np.float64),
            dual_coef=np.asarray(payload["dual_coef"], dtype=np.float64),
            gamma=float(payload["gamma"]),
        )


@dataclass
class TPSMapping:
    """Thin Plate Spline mapping via scipy RBFInterpolator (kernel='thin_plate_spline').

    Uses r²·log(r) kernel + degree-1 polynomial trend. Handles non-linear
    screen distortion without polynomial expansion — good for peripheral targets.
    smoothing=0 → exact interpolation; smoothing>0 → regularised approximation.
    """

    feature_columns: list[str]
    feature_mean: np.ndarray
    feature_scale: np.ndarray
    X_fit: np.ndarray    # normalised training X, shape (n_train, n_features)
    y_fit: np.ndarray    # screen targets, shape (n_train, 2)
    smoothing: float

    def __post_init__(self) -> None:
        self._build_interp()

    def _build_interp(self) -> None:
        from scipy.interpolate import RBFInterpolator
        self._interp = RBFInterpolator(
            self.X_fit, self.y_fit,
            kernel="thin_plate_spline",
            smoothing=self.smoothing,
        )

    def predict(self, x: np.ndarray) -> np.ndarray:
        x_arr = np.asarray(x, dtype=np.float64)
        if x_arr.ndim != 2:
            raise ValueError("Expected X with shape (n_samples, n_features).")
        scale = np.where(np.abs(self.feature_scale) > 1e-6, self.feature_scale, 1.0)
        x_norm = (x_arr - self.feature_mean) / scale
        return self._interp(x_norm)

    def to_dict(self) -> dict:
        return {
            "model_type": "tps",
            "feature_columns": list(self.feature_columns),
            "feature_mean": self.feature_mean.tolist(),
            "feature_scale": self.feature_scale.tolist(),
            "X_fit": self.X_fit.tolist(),
            "y_fit": self.y_fit.tolist(),
            "smoothing": float(self.smoothing),
        }

    @classmethod
    def from_dict(cls, payload: dict) -> "TPSMapping":
        return cls(
            feature_columns=[str(c) for c in payload["feature_columns"]],
            feature_mean=np.asarray(payload["feature_mean"], dtype=np.float64),
            feature_scale=np.asarray(payload["feature_scale"], dtype=np.float64),
            X_fit=np.asarray(payload["X_fit"], dtype=np.float64),
            y_fit=np.asarray(payload["y_fit"], dtype=np.float64),
            smoothing=float(payload["smoothing"]),
        )


def _polynomial_design_matrix(x: np.ndarray, degree: int) -> np.ndarray:
    if x.ndim != 2 or x.shape[1] < 1:
        raise ValueError("Expected X with shape (n_samples, n_features).")

    feats = [np.ones((len(x), 1), dtype=np.float64)]
    cols = [x[:, idx : idx + 1].astype(np.float64) for idx in range(x.shape[1])]
    for total_degree in range(1, degree + 1):
        for term_indices in combinations_with_replacement(range(x.shape[1]), total_degree):
            term = np.ones((len(x), 1), dtype=np.float64)
            for feat_idx in term_indices:
                term = term * cols[feat_idx]
            feats.append(term)
    return np.hstack(feats)


def _fit_mapping(
    x: np.ndarray,
    y: np.ndarray,
    *,
    degree: int = 2,
    alpha: float = 1e-3,
    feature_columns: list[str],
    sample_weight: Optional[np.ndarray] = None,
) -> PolynomialRidgeMapping:
    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    if x_arr.ndim != 2:
        raise ValueError("Expected X with shape (n_samples, n_features).")
    if y_arr.ndim != 2 or y_arr.shape[0] != x_arr.shape[0]:
        raise ValueError("Expected y with shape (n_samples, n_outputs).")

    feature_mean = np.zeros(x_arr.shape[1], dtype=np.float64)
    feature_scale = np.ones(x_arr.shape[1], dtype=np.float64)

    design = _polynomial_design_matrix(x_arr, degree)
    if sample_weight is not None:
        weight = np.asarray(sample_weight, dtype=np.float64).reshape(-1)
        if len(weight) != len(design):
            raise ValueError("sample_weight must have length equal to X rows.")
        weight = np.where(np.isfinite(weight) & (weight > 0.0), weight, 0.0)
        if not np.any(weight > 0.0):
            raise ValueError("sample_weight must contain at least one positive value.")
        weight = weight * (len(weight) / np.sum(weight))
        sqrt_w = np.sqrt(weight)[:, None]
        design = design * sqrt_w
        y_arr = y_arr * sqrt_w
    reg = np.eye(design.shape[1], dtype=np.float64)
    reg[0, 0] = 0.0
    lhs = design.T @ design + (float(alpha) * reg)
    rhs = design.T @ y_arr
    weights = np.linalg.solve(lhs, rhs)
    return PolynomialRidgeMapping(
        degree=degree,
        alpha=float(alpha),
        feature_columns=list(feature_columns),
        weights=weights,
        feature_mean=feature_mean,
        feature_scale=feature_scale,
    )


def _fit_rbf_mapping(
    x: np.ndarray,
    y: np.ndarray,
    *,
    feature_columns: list[str],
    alpha: float = 0.1,
    gamma: Optional[float] = None,
) -> RBFKernelMapping:
    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    if x_arr.ndim != 2:
        raise ValueError("Expected X with shape (n_samples, n_features).")
    if y_arr.ndim != 2 or y_arr.shape[0] != x_arr.shape[0]:
        raise ValueError("Expected y with shape (n_samples, n_outputs).")

    feature_mean = x_arr.mean(axis=0)
    feature_std = x_arr.std(axis=0)
    feature_scale = np.where(feature_std > 1e-6, feature_std, 1.0)
    x_norm = (x_arr - feature_mean) / feature_scale

    if gamma is None:
        n_features = max(x_norm.shape[1], 1)
        total_var = float(x_norm.var())
        gamma_val = 1.0 / max(n_features * total_var, 1e-6)
    else:
        gamma_val = float(gamma)

    diff = x_norm[:, None, :] - x_norm[None, :, :]
    K = np.exp(-gamma_val * (diff ** 2).sum(axis=2))
    lhs = K + float(alpha) * np.eye(len(K), dtype=np.float64)
    dual_coef = np.linalg.solve(lhs, y_arr)

    return RBFKernelMapping(
        feature_columns=list(feature_columns),
        feature_mean=feature_mean,
        feature_scale=feature_scale,
        X_fit=x_norm,
        dual_coef=dual_coef,
        gamma=gamma_val,
    )


def _fit_tps_mapping(
    x: np.ndarray,
    y: np.ndarray,
    *,
    feature_columns: list[str],
    smoothing: float = 1.0,
) -> TPSMapping:
    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    feature_mean = x_arr.mean(axis=0)
    feature_std = x_arr.std(axis=0)
    feature_scale = np.where(feature_std > 1e-6, feature_std, 1.0)
    x_norm = (x_arr - feature_mean) / feature_scale
    return TPSMapping(
        feature_columns=list(feature_columns),
        feature_mean=feature_mean,
        feature_scale=feature_scale,
        X_fit=x_norm,
        y_fit=y_arr,
        smoothing=float(smoothing),
    )


@dataclass
class MLPMapping:
    """Small MLP (Tanh activations) for gaze-to-screen regression.

    Trained with PyTorch on all calibration-phase samples (not just per-target
    medians), giving ~8 000 training points vs 25 for RBF/TPS. Inference uses
    pure numpy — no PyTorch dependency at runtime.
    """

    feature_columns: list[str]
    feature_mean: np.ndarray
    feature_scale: np.ndarray
    output_mean: np.ndarray
    output_scale: np.ndarray
    layer_weights: list      # list of np.ndarray, each (in_dim, out_dim)
    layer_biases: list       # list of np.ndarray, each (out_dim,)

    def predict(self, x: np.ndarray) -> np.ndarray:
        x_arr = np.asarray(x, dtype=np.float64)
        if x_arr.ndim != 2:
            raise ValueError("Expected X with shape (n_samples, n_features).")
        scale_in = np.where(np.abs(self.feature_scale) > 1e-6, self.feature_scale, 1.0)
        h = (x_arr - self.feature_mean) / scale_in
        for i, (W, b) in enumerate(zip(self.layer_weights, self.layer_biases)):
            h = h @ W + b
            if i < len(self.layer_weights) - 1:
                h = np.tanh(h)
        scale_out = np.where(np.abs(self.output_scale) > 1e-6, self.output_scale, 1.0)
        return h * scale_out + self.output_mean

    def to_dict(self) -> dict:
        return {
            "model_type": "mlp",
            "feature_columns": list(self.feature_columns),
            "feature_mean": self.feature_mean.tolist(),
            "feature_scale": self.feature_scale.tolist(),
            "output_mean": self.output_mean.tolist(),
            "output_scale": self.output_scale.tolist(),
            "layer_weights": [w.tolist() for w in self.layer_weights],
            "layer_biases": [b.tolist() for b in self.layer_biases],
        }

    @classmethod
    def from_dict(cls, payload: dict) -> "MLPMapping":
        return cls(
            feature_columns=[str(c) for c in payload["feature_columns"]],
            feature_mean=np.asarray(payload["feature_mean"], dtype=np.float64),
            feature_scale=np.asarray(payload["feature_scale"], dtype=np.float64),
            output_mean=np.asarray(payload["output_mean"], dtype=np.float64),
            output_scale=np.asarray(payload["output_scale"], dtype=np.float64),
            layer_weights=[np.asarray(w, dtype=np.float64) for w in payload["layer_weights"]],
            layer_biases=[np.asarray(b, dtype=np.float64) for b in payload["layer_biases"]],
        )


def _fit_mlp_mapping(
    x: np.ndarray,
    y: np.ndarray,
    *,
    feature_columns: list[str],
    sample_weight: Optional[np.ndarray] = None,
    hidden_sizes: tuple = (64, 32),
    weight_decay: float = 1e-3,
    lr: float = 5e-3,
    n_epochs: int = 2000,
    batch_size: int = 256,
    seed: int = 42,
) -> "MLPMapping":
    import torch
    import torch.nn as nn

    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)

    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)

    feature_mean = x_arr.mean(axis=0)
    feature_std  = x_arr.std(axis=0)
    feature_scale = np.where(feature_std > 1e-6, feature_std, 1.0)
    x_norm = (x_arr - feature_mean) / feature_scale

    output_mean  = y_arr.mean(axis=0)
    output_std   = y_arr.std(axis=0)
    output_scale = np.where(output_std > 1e-6, output_std, 1.0)
    y_norm = (y_arr - output_mean) / output_scale

    # sample weights → row weights tensor (normalised to mean=1)
    if sample_weight is not None:
        w = np.asarray(sample_weight, dtype=np.float32)
        w = w / max(w.mean(), 1e-8)
    else:
        w = np.ones(len(x_norm), dtype=np.float32)

    # build small MLP
    layers: list[nn.Module] = []
    in_dim = x_norm.shape[1]
    for h in hidden_sizes:
        layers.append(nn.Linear(in_dim, h))
        layers.append(nn.Tanh())
        in_dim = h
    layers.append(nn.Linear(in_dim, 2))
    net = nn.Sequential(*layers)

    # initialise last layer near zero to start close to mean
    nn.init.zeros_(net[-1].bias)
    nn.init.normal_(net[-1].weight, std=0.01)

    X_t = torch.tensor(x_norm, dtype=torch.float32)
    y_t = torch.tensor(y_norm, dtype=torch.float32)
    w_t = torch.tensor(w,      dtype=torch.float32)

    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_epochs, eta_min=lr * 0.01)

    n = len(X_t)
    for _ in range(n_epochs):
        idx = rng.permutation(n)
        for start in range(0, n, batch_size):
            chunk = idx[start: start + batch_size]
            xb, yb, wb = X_t[chunk], y_t[chunk], w_t[chunk]
            opt.zero_grad()
            pred = net(xb)
            loss = ((pred - yb) ** 2 * wb.unsqueeze(1)).mean()
            loss.backward()
            opt.step()
        scheduler.step()

    # extract weights as numpy (inference needs no PyTorch)
    net.eval()
    layer_weights, layer_biases = [], []
    for m in net:
        if isinstance(m, nn.Linear):
            layer_weights.append(m.weight.detach().cpu().numpy().T.copy())  # (in, out)
            layer_biases.append(m.bias.detach().cpu().numpy().copy())

    return MLPMapping(
        feature_columns=list(feature_columns),
        feature_mean=feature_mean,
        feature_scale=feature_scale,
        output_mean=output_mean,
        output_scale=output_scale,
        layer_weights=layer_weights,
        layer_biases=layer_biases,
    )


def _validation_metrics(df_pog: pd.DataFrame, trim_lead_seconds: float = 0.5) -> dict:
    val_mask = (
        (pd.to_numeric(df_pog.get("ok"), errors="coerce").fillna(0).astype(int) == 1)
        & (pd.to_numeric(df_pog.get("target_active"), errors="coerce").fillna(0).astype(int) == 1)
        & (df_pog.get("target_phase", pd.Series(dtype="string")).astype("string") == VALIDATION_PHASE)
        & pd.to_numeric(df_pog.get("pog_x"), errors="coerce").notna()
        & pd.to_numeric(df_pog.get("pog_y"), errors="coerce").notna()
    )
    if not val_mask.any():
        return {"n_validation_samples": 0}

    df_val = df_pog.loc[val_mask].copy()

    # Skip the first trim_lead_seconds of each validation target window: the subject
    # is still executing a saccade toward the target and gaze has not yet settled.
    # Per-target early-frame p95 is 500–1100 px vs 110–230 px after settling.
    if trim_lead_seconds > 0:
        t = pd.to_numeric(df_val["t_capture_s"], errors="coerce")
        tid = df_val["target_id"]
        t_start_per_target = t.groupby(tid).transform("min")
        elapsed = t - t_start_per_target
        df_val = df_val[elapsed >= trim_lead_seconds]

    if df_val.empty:
        return {"n_validation_samples": 0}

    dx = pd.to_numeric(df_val["pog_x"], errors="coerce") - pd.to_numeric(
        df_val["target_x"], errors="coerce"
    )
    dy = pd.to_numeric(df_val["pog_y"], errors="coerce") - pd.to_numeric(
        df_val["target_y"], errors="coerce"
    )
    err = np.hypot(dx.to_numpy(dtype=np.float64), dy.to_numpy(dtype=np.float64))
    return {
        "n_validation_samples": int(len(err)),
        "validation_error_mean_px": float(np.mean(err)),
        "validation_error_median_px": float(np.median(err)),
        "validation_error_p95_px": float(np.percentile(err, 95)),
    }


def _apply_display_smoothing(
    df_pog: pd.DataFrame,
    *,
    tau_s: float = DEFAULT_DISPLAY_SMOOTHING_TAU_S,
    reset_gap_s: float = DEFAULT_DISPLAY_RESET_GAP_S,
) -> pd.DataFrame:
    out = df_pog.copy()
    x = pd.to_numeric(out.get("pog_x"), errors="coerce").to_numpy(dtype=np.float64)
    y = pd.to_numeric(out.get("pog_y"), errors="coerce").to_numpy(dtype=np.float64)
    t = pd.to_numeric(out.get("t_capture_s"), errors="coerce").to_numpy(dtype=np.float64)
    ok = pd.to_numeric(out.get("ok"), errors="coerce").fillna(0).astype(int).to_numpy() == 1

    x_display = np.full(len(out), np.nan, dtype=np.float64)
    y_display = np.full(len(out), np.nan, dtype=np.float64)

    prev_x = np.nan
    prev_y = np.nan
    prev_t = np.nan
    tau_s = float(max(tau_s, 1e-6))
    reset_gap_s = float(max(reset_gap_s, 0.0))

    for idx in range(len(out)):
        if not ok[idx] or not np.isfinite(x[idx]) or not np.isfinite(y[idx]):
            prev_x = np.nan
            prev_y = np.nan
            prev_t = np.nan
            continue

        if not np.isfinite(prev_x) or not np.isfinite(prev_y) or not np.isfinite(prev_t):
            cur_x = x[idx]
            cur_y = y[idx]
        else:
            dt = t[idx] - prev_t if np.isfinite(t[idx]) else np.nan
            if not np.isfinite(dt) or dt <= 1e-6 or dt > reset_gap_s:
                cur_x = x[idx]
                cur_y = y[idx]
            else:
                alpha = 1.0 - np.exp(-dt / tau_s)
                cur_x = prev_x + alpha * (x[idx] - prev_x)
                cur_y = prev_y + alpha * (y[idx] - prev_y)

        x_display[idx] = cur_x
        y_display[idx] = cur_y
        prev_x = cur_x
        prev_y = cur_y
        prev_t = t[idx]

    out["pog_x_display"] = x_display
    out["pog_y_display"] = y_display
    return out


def _trim_segment_features(seg: pd.DataFrame, feature_columns: list[str]) -> tuple[pd.DataFrame, np.ndarray]:
    feat_df = seg.reindex(columns=feature_columns).apply(pd.to_numeric, errors="coerce")
    if feat_df.empty:
        return seg.iloc[0:0].copy(), np.empty((0, len(feature_columns)), dtype=np.float64)

    mask = feat_df.notna().all(axis=1)
    trimmed = seg.loc[mask].copy()
    if trimmed.empty:
        return trimmed, np.empty((0, len(feature_columns)), dtype=np.float64)

    matrix = build_feature_matrix(trimmed, feature_columns)
    center = np.nanmedian(matrix, axis=0)
    dist = np.linalg.norm(matrix - center, axis=1)
    keep_limit = float(max(0.01, np.percentile(dist, 75))) if len(dist) > 1 else 0.01
    keep = dist <= keep_limit
    if np.any(keep):
        trimmed = trimmed.loc[keep].copy()
        matrix = matrix[keep]
    else:
        trimmed = trimmed.iloc[0:0].copy()
        matrix = np.empty((0, len(feature_columns)), dtype=np.float64)
    return trimmed.reset_index(drop=True), matrix


def _collect_calibration_targets(
    *,
    df_quality: pd.DataFrame,
    df_targets: pd.DataFrame,
    feature_columns: list[str],
    use_last_seconds: float,
    min_samples_per_target: int,
) -> tuple[pd.DataFrame, pd.DataFrame, list[dict]]:
    sample_rows = []
    center_rows = []
    target_debug_rows = []

    df_calib_targets = df_targets[df_targets["phase"] == CALIB_PHASE].copy()
    for _, row in df_calib_targets.iterrows():
        t_start = float(row["t_start_s"])
        t_end = float(row["t_end_s"])
        t_window_start = max(t_start, t_end - float(use_last_seconds))

        seg = df_quality[
            (pd.to_numeric(df_quality["t_capture_s"], errors="coerce") >= t_window_start)
            & (pd.to_numeric(df_quality["t_capture_s"], errors="coerce") <= t_end)
            & (pd.to_numeric(df_quality["quality_ok"], errors="coerce").fillna(0).astype(int) == 1)
        ].copy()
        trimmed, matrix = _trim_segment_features(seg, feature_columns)
        feature_samples = int(len(matrix))

        target_debug_rows.append(
            {
                "target_id": int(row["target_id"]),
                "phase": str(row["phase"]),
                "x_px": float(row["x_px"]),
                "y_px": float(row["y_px"]),
                "samples": int(len(seg)),
                "feature_samples": feature_samples,
                "used": int(feature_samples >= int(min_samples_per_target)),
            }
        )
        if feature_samples < int(min_samples_per_target):
            continue

        target_id = int(row["target_id"])
        target_x = float(row["x_px"])
        target_y = float(row["y_px"])
        feature_median = np.median(matrix, axis=0)
        center_rows.append(
            {
                "target_id": target_id,
                "target_x": target_x,
                "target_y": target_y,
                "samples": feature_samples,
                **{
                    feature_name: float(feature_median[idx])
                    for idx, feature_name in enumerate(feature_columns)
                },
            }
        )

        sample_weight = 1.0 / max(feature_samples, 1)
        for sample_idx in range(feature_samples):
            sample_rows.append(
                {
                    "target_id": target_id,
                    "target_x": target_x,
                    "target_y": target_y,
                    "sample_weight": float(sample_weight),
                    "t_capture_s": float(pd.to_numeric(trimmed.iloc[sample_idx]["t_capture_s"], errors="coerce")),
                    **{
                        feature_name: float(matrix[sample_idx, idx])
                        for idx, feature_name in enumerate(feature_columns)
                    },
                }
            )

    df_samples = pd.DataFrame(sample_rows)
    df_centers = pd.DataFrame(center_rows)
    return df_samples, df_centers, target_debug_rows


def _calibration_cv_metrics(
    *,
    df_fit_samples: pd.DataFrame,
    df_fit_centers: pd.DataFrame,
    feature_columns: list[str],
    degree: int,
    alpha: float,
) -> dict:
    if df_fit_centers.empty:
        return {"n_targets": 0, "score": float("inf"), "per_target": []}

    per_target = []
    for target_id in df_fit_centers["target_id"].tolist():
        train_centers = df_fit_centers[df_fit_centers["target_id"] != target_id].copy()
        held_center = df_fit_centers[df_fit_centers["target_id"] == target_id].copy()
        if len(train_centers) < 6 or held_center.empty:
            continue

        x_train = build_feature_matrix(train_centers, feature_columns)
        y_train = train_centers[["target_x", "target_y"]].to_numpy(dtype=np.float64)
        model = _fit_mapping(
            x_train,
            y_train,
            degree=degree,
            alpha=alpha,
            feature_columns=feature_columns,
        )

        x_center = build_feature_matrix(held_center, feature_columns)
        y_center = held_center[["target_x", "target_y"]].to_numpy(dtype=np.float64)
        center_err = np.linalg.norm(model.predict(x_center) - y_center, axis=1)

        per_target.append(
            {
                "target_id": int(target_id),
                "samples": int(held_center["samples"].iloc[0]) if "samples" in held_center.columns else 1,
                "mean_px": float(center_err[0]),
                "median_px": float(center_err[0]),
                "p95_px": float(center_err[0]),
                "center_px": float(center_err[0]),
            }
        )

    if not per_target:
        return {"n_targets": 0, "score": float("inf"), "per_target": []}

    df_cv = pd.DataFrame(per_target)
    mean_px = float(df_cv["mean_px"].median())
    p95_px = float(df_cv["p95_px"].median())
    center_px = float(df_cv["center_px"].median())
    score = mean_px + (0.20 * p95_px) + (0.35 * center_px)
    return {
        "n_targets": int(len(df_cv)),
        "mean_px_median": mean_px,
        "p95_px_median": p95_px,
        "center_px_median": center_px,
        "score": float(score),
        "per_target": per_target,
    }


def _resolve_feature_set(
    *,
    requested_feature_set: str,
    df_quality: pd.DataFrame,
    df_targets: pd.DataFrame,
    degree: int,
    alpha: float,
    use_last_seconds: float,
    min_samples_per_target: int,
    display_smoothing_tau_s: float,
    display_reset_gap_s: float,
) -> tuple[str, dict]:
    requested = str(requested_feature_set)
    if requested != "auto":
        return requested, {"requested_feature_set": requested, "selected_feature_set": requested, "mode": "fixed"}

    candidate_feature_sets = ["glint", "glint_geometry", "basic", "geometry", "landmark", "hybrid"]
    candidates = []
    for feature_set in candidate_feature_sets:
        feature_columns = get_calibration_feature_columns(feature_set)
        effective_degree = resolve_effective_degree(feature_columns, degree)
        try:
            result = _build_calibration_result(
                df_quality=df_quality,
                df_targets=df_targets,
                degree=effective_degree,
                alpha=alpha,
                feature_columns=feature_columns,
                use_last_seconds=use_last_seconds,
                min_samples_per_target=min_samples_per_target,
                display_smoothing_tau_s=display_smoothing_tau_s,
                display_reset_gap_s=display_reset_gap_s,
            )
            val_metrics = result["val_metrics"]
            fit_err = result["fit_err"]
            if int(val_metrics.get("n_validation_samples", 0)) > 0:
                val_mean = float(val_metrics["validation_error_mean_px"])
                val_p95 = float(val_metrics["validation_error_p95_px"])
                fit_mean = float(np.mean(fit_err))
                score = val_mean + (0.15 * val_p95) + (0.10 * fit_mean)
                candidates.append(
                    {
                        "feature_set": feature_set,
                        "effective_degree": int(effective_degree),
                        "n_targets": int(len(result["df_fit"])),
                        "n_samples": int(len(result["df_fit_samples"])),
                        "mode": "validation",
                        "score": float(score),
                        "validation_mean_px": val_mean,
                        "validation_p95_px": val_p95,
                        "fit_mean_px": fit_mean,
                    }
                )
            else:
                cv_metrics = _calibration_cv_metrics(
                    df_fit_samples=result["df_fit_samples"],
                    df_fit_centers=result["df_fit"],
                    feature_columns=feature_columns,
                    degree=effective_degree,
                    alpha=alpha,
                )
                candidates.append(
                    {
                        "feature_set": feature_set,
                        "effective_degree": int(effective_degree),
                        "n_targets": int(len(result["df_fit"])),
                        "n_samples": int(len(result["df_fit_samples"])),
                        "mode": "calib_cv",
                        **cv_metrics,
                    }
                )
        except Exception as exc:
            candidates.append(
                {
                    "feature_set": feature_set,
                    "effective_degree": int(effective_degree),
                    "mode": "error",
                    "score": float("inf"),
                    "error": str(exc),
                }
            )

    valid_candidates = [item for item in candidates if np.isfinite(item.get("score", float("inf")))]
    if not valid_candidates:
        raise RuntimeError("Auto feature-set selection failed: no valid calibration candidates.")
    best = min(valid_candidates, key=lambda item: item["score"])
    return str(best["feature_set"]), {
        "requested_feature_set": requested,
        "selected_feature_set": str(best["feature_set"]),
        "mode": "auto",
        "candidates": candidates,
        "selected_score": float(best["score"]),
        "selection_mode": str(best.get("mode", "unknown")),
    }


def _build_calibration_result(
    *,
    df_quality: pd.DataFrame,
    df_targets: pd.DataFrame,
    degree: int,
    alpha: float,
    feature_columns: list[str],
    use_last_seconds: float,
    min_samples_per_target: int,
    display_smoothing_tau_s: float,
    display_reset_gap_s: float,
    model_type: str = "polynomial",
    n_calib_targets: int = 25,
) -> dict:
    df_fit_samples, df_fit, target_debug_rows = _collect_calibration_targets(
        df_quality=df_quality,
        df_targets=df_targets,
        feature_columns=feature_columns,
        use_last_seconds=use_last_seconds,
        min_samples_per_target=min_samples_per_target,
    )

    if len(df_fit) < 6:
        raise RuntimeError(
            f"Not enough calibration targets after quality gating ({len(df_fit)}). "
            "Relax filters or inspect quality.csv."
        )

    x_fit_samples = build_feature_matrix(df_fit_samples, feature_columns)
    y_fit_samples = df_fit_samples[["target_x", "target_y"]].to_numpy(dtype=np.float64)
    x_fit = build_feature_matrix(df_fit, feature_columns)
    y_fit = df_fit[["target_x", "target_y"]].to_numpy(dtype=np.float64)
    sample_weight = (
        df_fit_samples["sample_weight"].to_numpy(dtype=np.float64)
        if "sample_weight" in df_fit_samples.columns
        else None
    )
    if model_type == "tps":
        # TPS: fit on per-target medians with thin plate spline (r²·log r kernel)
        model = _fit_tps_mapping(x_fit, y_fit, feature_columns=feature_columns, smoothing=alpha)
    elif model_type == "rbf":
        # RBF: fit on per-target medians — keeps inference fast (kernel vs support set)
        model = _fit_rbf_mapping(x_fit, y_fit, alpha=alpha, feature_columns=feature_columns)
    elif model_type == "mlp":
        # MLP: trained on all calibration samples (~8 K frames), not just medians.
        # alpha is reused as weight_decay for L2 regularisation.
        model = _fit_mlp_mapping(
            x_fit_samples, y_fit_samples,
            feature_columns=feature_columns,
            sample_weight=sample_weight,
            weight_decay=float(alpha),
        )
    else:
        # Polynomial: fit on all samples with per-target equal weighting.
        model = _fit_mapping(
            x_fit_samples, y_fit_samples,
            degree=degree, alpha=alpha,
            feature_columns=feature_columns,
            sample_weight=sample_weight,
        )

    feature_df = df_quality.reindex(columns=feature_columns).apply(pd.to_numeric, errors="coerce")
    feature_mask = feature_df.notna().all(axis=1)
    raw_mask = feature_mask.to_numpy()
    predict_mask = raw_mask & (
        pd.to_numeric(df_quality["quality_ok"], errors="coerce").fillna(0).astype(int).to_numpy() == 1
    )

    pred_all = np.full((len(df_quality), 2), np.nan, dtype=np.float64)
    pred_raw = np.full((len(df_quality), 2), np.nan, dtype=np.float64)
    if raw_mask.any():
        x_all = build_feature_matrix(df_quality.loc[raw_mask], feature_columns)
        pred_raw[raw_mask] = model.predict(x_all)
    if predict_mask.any():
        pred_all[predict_mask] = pred_raw[predict_mask]

    selected_eye = None
    selected_eye_series = df_quality.get("selected_eye", pd.Series(dtype="string")).dropna()
    if not selected_eye_series.empty:
        selected_eye = str(selected_eye_series.mode().iloc[0])
    eye_series = df_quality.loc[df_quality["pupil_ok"] == 1, "eye"].dropna()
    if not eye_series.empty:
        selected_eye = str(eye_series.mode().iloc[0])

    df_pog = pd.DataFrame(
        {
            "frame_id": df_quality["frame_id"],
            "t_capture_s": df_quality["t_capture_s"],
            "eye": df_quality.get("eye"),
            "selected_eye": df_quality.get("selected_eye", selected_eye),
            "pupil_u": df_quality["pupil_u"],
            "pupil_v": df_quality["pupil_v"],
            "pupil_u_smooth": df_quality["pupil_u_smooth"],
            "pupil_v_smooth": df_quality["pupil_v_smooth"],
            "pupil_residual_roi": df_quality["pupil_residual_roi"],
            "pupil_velocity_roi_s": df_quality["pupil_velocity_roi_s"],
            **{
                feature_name: df_quality.get(feature_name)
                for feature_name in feature_columns
                if feature_name not in {"pupil_u_smooth", "pupil_v_smooth"}
            },
            "pog_x": pred_all[:, 0],
            "pog_y": pred_all[:, 1],
            "pog_x_raw": pred_raw[:, 0],
            "pog_y_raw": pred_raw[:, 1],
            "conf": df_quality.get("conf", 0.0),
            "pupil_ok": df_quality["pupil_ok"],
            "roi_ok": df_quality["roi_ok"],
            "conf_ok": df_quality["conf_ok"],
            "stable_ok": df_quality["stable_ok"],
            "feature_ok": df_quality["feature_ok"],
            "blink": df_quality["blink"],
            "quality_reason": df_quality["quality_reason"],
            "target_active": df_quality["target_active"],
            "target_id": df_quality["target_id"],
            "target_phase": df_quality["target_phase"],
            "target_x": df_quality["target_x"],
            "target_y": df_quality["target_y"],
            "ok": df_quality["quality_ok"],
        }
    )
    df_pog = _apply_display_smoothing(
        df_pog,
        tau_s=display_smoothing_tau_s,
        reset_gap_s=display_reset_gap_s,
    )

    fit_pred = model.predict(x_fit)
    fit_err = np.linalg.norm(fit_pred - y_fit, axis=1)
    val_metrics = _validation_metrics(df_pog)
    return {
        "model": model,
        "df_fit": df_fit,
        "df_fit_samples": df_fit_samples,
        "df_pog": df_pog,
        "selected_eye": selected_eye,
        "fit_err": fit_err,
        "val_metrics": val_metrics,
        "target_debug_rows": target_debug_rows,
    }


def _evaluate_calibration_candidate(
    *,
    df_targets: pd.DataFrame,
    df_pupil: pd.DataFrame,
    df_blinks: Optional[pd.DataFrame],
    degree: int,
    alpha: float,
    min_conf: float,
    use_last_seconds: float,
    min_samples_per_target: int,
    smooth_window: int,
    stability_threshold: float,
    stability_z: float,
    velocity_floor: float,
    feature_set: str,
    display_smoothing_tau_s: float,
    display_reset_gap_s: float,
    model_type: str = "polynomial",
) -> dict:
    feature_columns = get_calibration_feature_columns(feature_set)
    df_quality = build_quality_table(
        df_pupil=df_pupil,
        df_targets=df_targets,
        df_blinks=df_blinks,
        min_conf=min_conf,
        smooth_window=smooth_window,
        stability_threshold=stability_threshold,
        stability_z=stability_z,
        velocity_floor=velocity_floor,
        feature_columns=feature_columns,
    )
    n_calib = int(
        (df_targets["phase"].astype(str) == "calib").sum()
        if "phase" in df_targets.columns
        else 25
    )
    effective_degree = (
        0 if model_type in ("rbf", "tps", "mlp")
        else resolve_effective_degree(feature_columns, degree, n_calib_targets=n_calib)
    )
    quality_summary = summarize_quality_table(df_quality)
    calibration_result = _build_calibration_result(
        df_quality=df_quality,
        df_targets=df_targets,
        degree=effective_degree,
        alpha=alpha,
        feature_columns=feature_columns,
        use_last_seconds=use_last_seconds,
        min_samples_per_target=min_samples_per_target,
        display_smoothing_tau_s=display_smoothing_tau_s,
        display_reset_gap_s=display_reset_gap_s,
        model_type=model_type,
        n_calib_targets=n_calib,
    )
    calibration_result["df_quality"] = df_quality
    calibration_result["quality_summary"] = quality_summary
    calibration_result["feature_columns"] = feature_columns
    calibration_result["effective_degree"] = effective_degree
    calibration_result["feature_set"] = feature_set
    calibration_result["model_type"] = model_type
    calibration_result["display_smoothing_tau_s"] = float(display_smoothing_tau_s)
    calibration_result["display_reset_gap_s"] = float(display_reset_gap_s)
    calibration_result["candidate_params"] = {
        "degree": int(degree),
        "alpha": float(alpha),
        "min_conf": float(min_conf),
        "use_last_seconds": float(use_last_seconds),
        "min_samples_per_target": int(min_samples_per_target),
        "smooth_window": int(smooth_window),
        "stability_threshold": float(stability_threshold),
        "stability_z": float(stability_z),
        "velocity_floor": float(velocity_floor),
        "feature_set": str(feature_set),
        "model_type": str(model_type),
    }
    return calibration_result


def evaluate_calibration(
    session_dir: str | Path,
    degree: int = 2,
    alpha: float = 1e-3,
    min_conf: float = 0.30,
    use_last_seconds: float = 0.40,
    min_samples_per_target: int = 5,
    smooth_window: int = DEFAULT_PUPIL_SMOOTH_WINDOW,
    stability_threshold: float = DEFAULT_PUPIL_STABILITY_THRESHOLD,
    stability_z: float = DEFAULT_PUPIL_STABILITY_Z,
    velocity_floor: float = DEFAULT_PUPIL_VELOCITY_FLOOR,
    feature_set: str = "auto",
    display_smoothing_tau_s: float = DEFAULT_DISPLAY_SMOOTHING_TAU_S,
    display_reset_gap_s: float = DEFAULT_DISPLAY_RESET_GAP_S,
    model_type: str = "polynomial",
) -> dict:
    session_dir = Path(session_dir)
    targets_path = session_dir / "targets.csv"
    pupil_path = session_dir / "pupil.csv"
    blinks_path = session_dir / "events_blinks.csv"

    if not targets_path.exists():
        raise FileNotFoundError(targets_path)
    if not pupil_path.exists():
        raise FileNotFoundError(pupil_path)

    df_targets = ensure_targets_phase(pd.read_csv(targets_path))
    df_pupil = pd.read_csv(pupil_path)
    df_blinks = read_optional_csv(blinks_path)
    requested_feature_set = str(feature_set)

    if requested_feature_set != "auto":
        calibration_result = _evaluate_calibration_candidate(
            df_targets=df_targets,
            df_pupil=df_pupil,
            df_blinks=df_blinks,
            degree=degree,
            alpha=alpha,
            min_conf=min_conf,
            use_last_seconds=use_last_seconds,
            min_samples_per_target=min_samples_per_target,
            smooth_window=smooth_window,
            stability_threshold=stability_threshold,
            stability_z=stability_z,
            velocity_floor=velocity_floor,
            feature_set=requested_feature_set,
            display_smoothing_tau_s=display_smoothing_tau_s,
            display_reset_gap_s=display_reset_gap_s,
            model_type=model_type,
        )
        calibration_result["feature_set_requested"] = requested_feature_set
        calibration_result["selection_summary"] = {
            "requested_feature_set": requested_feature_set,
            "selected_feature_set": requested_feature_set,
            "mode": "fixed",
        }
        return calibration_result

    candidate_feature_sets = ["glint", "glint_geometry", "basic", "landmark", "hybrid", "hybrid_head", "l2cs_hybrid", "l2cs_hybrid_head", "l2cs_only", "l2cs_basic", "l2cs_compact", "geometry", "drift_robust", "pupil_iris", "head_robust"]
    use_last_candidates = sorted({round(max(0.2, use_last_seconds - 0.1), 2), round(use_last_seconds, 2), round(use_last_seconds + 0.1, 2)})
    smooth_candidates = sorted({max(1, int(smooth_window)), max(1, int(smooth_window - 2))})
    stability_candidates = sorted({round(max(0.01, stability_threshold), 3), round(max(0.01, stability_threshold + 0.005), 3)})
    velocity_candidates = sorted({round(max(0.5, velocity_floor), 2), 1.0})

    candidates = []
    best_result = None
    best_score = float("inf")

    for candidate_feature_set in candidate_feature_sets:
        for candidate_use_last in use_last_candidates:
                for candidate_smooth in smooth_candidates:
                    for candidate_stability in stability_candidates:
                        for candidate_velocity in velocity_candidates:
                            try:
                                result = _evaluate_calibration_candidate(
                                    df_targets=df_targets,
                                    df_pupil=df_pupil,
                                    df_blinks=df_blinks,
                                    degree=degree,
                                    alpha=alpha,
                                    min_conf=min_conf,
                                    use_last_seconds=candidate_use_last,
                                    min_samples_per_target=min_samples_per_target,
                                    smooth_window=candidate_smooth,
                                    stability_threshold=candidate_stability,
                                    stability_z=stability_z,
                                    velocity_floor=candidate_velocity,
                                    feature_set=candidate_feature_set,
                                    display_smoothing_tau_s=display_smoothing_tau_s,
                                    display_reset_gap_s=display_reset_gap_s,
                                )
                                val_metrics = result["val_metrics"]
                                fit_mean = float(np.mean(result["fit_err"]))
                                if int(val_metrics.get("n_validation_samples", 0)) > 0:
                                    val_mean = float(val_metrics["validation_error_mean_px"])
                                    val_p95 = float(val_metrics["validation_error_p95_px"])
                                    score = val_mean + (0.10 * val_p95) + (0.05 * fit_mean)
                                    mode = "validation"
                                else:
                                    cv_metrics = _calibration_cv_metrics(
                                        df_fit_samples=result["df_fit_samples"],
                                        df_fit_centers=result["df_fit"],
                                        feature_columns=result["feature_columns"],
                                        degree=result["effective_degree"],
                                        alpha=alpha,
                                    )
                                    score = float(cv_metrics["score"])
                                    val_mean = None
                                    val_p95 = None
                                    mode = "calib_cv"
                                candidate_info = {
                                    **result["candidate_params"],
                                    "effective_degree": int(result["effective_degree"]),
                                    "score": float(score),
                                    "selection_mode": mode,
                                    "validation_mean_px": val_mean,
                                    "validation_p95_px": val_p95,
                                    "fit_mean_px": fit_mean,
                                    "targets_used": int(len(result["df_fit"])),
                                    "fit_samples": int(len(result["df_fit_samples"])),
                                }
                                candidates.append(candidate_info)
                                if score < best_score:
                                    best_score = float(score)
                                    best_result = result
                            except Exception as exc:
                                candidates.append(
                                    {
                                        "feature_set": candidate_feature_set,
                                        "use_last_seconds": float(candidate_use_last),
                                        "smooth_window": int(candidate_smooth),
                                        "stability_threshold": float(candidate_stability),
                                        "velocity_floor": float(candidate_velocity),
                                        "score": float("inf"),
                                        "selection_mode": "error",
                                        "error": str(exc),
                                    }
                                )

    # degree=2 polynomial with multiple alpha values.
    # resolve_effective_degree() uses n_calib_targets to decide whether degree=2
    # is actually applied — with 25 targets only ≤6-feature sets qualify;
    # with 49 targets (7×7 grid) sets up to 11 features qualify.
    deg2_feature_sets = [
        "pupil_iris", "basic", "l2cs_only", "l2cs_basic", "l2cs_compact",  # ≤6 features
        "geometry", "landmark", "drift_robust",                              # 7–9 features (need ≥30 calib)
        "hybrid", "hybrid_head", "l2cs_hybrid", "l2cs_hybrid_head",         # 11–14 features (need ≥49 calib)
    ]
    deg2_alpha_candidates = [1e-4, 1e-3, 0.01, 0.1, 1.0, 10.0]

    for candidate_feature_set in deg2_feature_sets:
        for candidate_alpha in deg2_alpha_candidates:
            for candidate_use_last in use_last_candidates:
                for candidate_smooth in smooth_candidates:
                    try:
                        result = _evaluate_calibration_candidate(
                            df_targets=df_targets,
                            df_pupil=df_pupil,
                            df_blinks=df_blinks,
                            degree=2,
                            alpha=candidate_alpha,
                            min_conf=min_conf,
                            use_last_seconds=candidate_use_last,
                            min_samples_per_target=min_samples_per_target,
                            smooth_window=candidate_smooth,
                            stability_threshold=stability_threshold,
                            stability_z=stability_z,
                            velocity_floor=velocity_floor,
                            feature_set=candidate_feature_set,
                            display_smoothing_tau_s=display_smoothing_tau_s,
                            display_reset_gap_s=display_reset_gap_s,
                        )
                        val_metrics = result["val_metrics"]
                        fit_mean = float(np.mean(result["fit_err"]))
                        if int(val_metrics.get("n_validation_samples", 0)) > 0:
                            val_mean = float(val_metrics["validation_error_mean_px"])
                            val_p95 = float(val_metrics["validation_error_p95_px"])
                            score = val_mean + (0.10 * val_p95) + (0.05 * fit_mean)
                            mode = "validation"
                        else:
                            score = float("inf")
                            val_mean = None
                            val_p95 = None
                            mode = "calib_cv_skipped"
                        candidate_info = {
                            **result["candidate_params"],
                            "effective_degree": int(result["effective_degree"]),
                            "score": float(score),
                            "selection_mode": mode,
                            "validation_mean_px": val_mean,
                            "validation_p95_px": val_p95,
                            "fit_mean_px": fit_mean,
                            "targets_used": int(len(result["df_fit"])),
                            "fit_samples": int(len(result["df_fit_samples"])),
                        }
                        candidates.append(candidate_info)
                        if score < best_score:
                            best_score = float(score)
                            best_result = result
                    except Exception as exc:
                        candidates.append(
                            {
                                "feature_set": candidate_feature_set,
                                "alpha": float(candidate_alpha),
                                "use_last_seconds": float(candidate_use_last),
                                "smooth_window": int(candidate_smooth),
                                "score": float("inf"),
                                "selection_mode": "error",
                                "error": str(exc),
                            }
                        )

    # RBF kernel candidates — nonlinear, handles edge gaze without polynomial expansion
    rbf_feature_sets = ["geometry", "landmark", "hybrid", "drift_robust"]
    rbf_alpha_candidates = [0.01, 0.1, 1.0]

    for candidate_feature_set in rbf_feature_sets:
        for candidate_alpha in rbf_alpha_candidates:
            for candidate_use_last in use_last_candidates:
                for candidate_smooth in smooth_candidates:
                    try:
                        result = _evaluate_calibration_candidate(
                            df_targets=df_targets,
                            df_pupil=df_pupil,
                            df_blinks=df_blinks,
                            degree=degree,
                            alpha=candidate_alpha,
                            min_conf=min_conf,
                            use_last_seconds=candidate_use_last,
                            min_samples_per_target=min_samples_per_target,
                            smooth_window=candidate_smooth,
                            stability_threshold=stability_threshold,
                            stability_z=stability_z,
                            velocity_floor=velocity_floor,
                            feature_set=candidate_feature_set,
                            display_smoothing_tau_s=display_smoothing_tau_s,
                            display_reset_gap_s=display_reset_gap_s,
                            model_type="rbf",
                        )
                        val_metrics = result["val_metrics"]
                        fit_mean = float(np.mean(result["fit_err"]))
                        if int(val_metrics.get("n_validation_samples", 0)) > 0:
                            val_mean = float(val_metrics["validation_error_mean_px"])
                            val_p95 = float(val_metrics["validation_error_p95_px"])
                            score = val_mean + (0.10 * val_p95) + (0.05 * fit_mean)
                            mode = "validation"
                        else:
                            score = float("inf")
                            val_mean = None
                            val_p95 = None
                            mode = "calib_cv_skipped"
                        candidate_info = {
                            **result["candidate_params"],
                            "effective_degree": 0,
                            "score": float(score),
                            "selection_mode": mode,
                            "validation_mean_px": val_mean,
                            "validation_p95_px": val_p95,
                            "fit_mean_px": fit_mean,
                            "targets_used": int(len(result["df_fit"])),
                            "fit_samples": int(len(result["df_fit_samples"])),
                        }
                        candidates.append(candidate_info)
                        if score < best_score:
                            best_score = float(score)
                            best_result = result
                    except Exception as exc:
                        candidates.append(
                            {
                                "feature_set": candidate_feature_set,
                                "model_type": "rbf",
                                "alpha": float(candidate_alpha),
                                "use_last_seconds": float(candidate_use_last),
                                "smooth_window": int(candidate_smooth),
                                "score": float("inf"),
                                "selection_mode": "error",
                                "error": str(exc),
                            }
                        )

    if best_result is None:
        raise RuntimeError("Auto calibration selection failed: no valid candidates.")

    best_result["feature_set_requested"] = requested_feature_set
    best_result["selection_summary"] = {
        "requested_feature_set": requested_feature_set,
        "selected_feature_set": best_result["feature_set"],
        "mode": "auto_validation",
        "selected_score": float(best_score),
        "candidates": candidates,
    }
    return best_result


def calibrate_pog(
    session_dir: str | Path,
    degree: int = 2,
    alpha: float = 1e-3,
    min_conf: float = 0.30,
    use_last_seconds: float = 0.40,
    min_samples_per_target: int = 5,
    smooth_window: int = DEFAULT_PUPIL_SMOOTH_WINDOW,
    stability_threshold: float = DEFAULT_PUPIL_STABILITY_THRESHOLD,
    stability_z: float = DEFAULT_PUPIL_STABILITY_Z,
    velocity_floor: float = DEFAULT_PUPIL_VELOCITY_FLOOR,
    feature_set: str = "auto",
    display_smoothing_tau_s: float = DEFAULT_DISPLAY_SMOOTHING_TAU_S,
    display_reset_gap_s: float = DEFAULT_DISPLAY_RESET_GAP_S,
    model_type: str = "polynomial",
    log: Optional[Callable[[str], None]] = None,
) -> Path:
    session_dir = Path(session_dir)
    targets_path = session_dir / "targets.csv"
    pupil_path = session_dir / "pupil.csv"
    blinks_path = session_dir / "events_blinks.csv"

    if not targets_path.exists():
        raise FileNotFoundError(targets_path)
    if not pupil_path.exists():
        raise FileNotFoundError(pupil_path)

    def _log(msg: str) -> None:
        if log:
            log(msg)

    df_targets = ensure_targets_phase(pd.read_csv(targets_path))
    result = evaluate_calibration(
        session_dir=session_dir,
        degree=degree,
        alpha=alpha,
        min_conf=min_conf,
        use_last_seconds=use_last_seconds,
        min_samples_per_target=min_samples_per_target,
        smooth_window=smooth_window,
        stability_threshold=stability_threshold,
        stability_z=stability_z,
        velocity_floor=velocity_floor,
        feature_set=feature_set,
        model_type=model_type,
        display_smoothing_tau_s=display_smoothing_tau_s,
        display_reset_gap_s=display_reset_gap_s,
    )
    df_quality = result["df_quality"]
    quality_path = session_dir / "quality.csv"
    df_quality.to_csv(quality_path, index=False)

    quality_summary = result["quality_summary"]
    _log(
        "[Calib] quality_ok="
        f"{quality_summary['n_quality_ok']}/{quality_summary['n_frames']} "
        f"({quality_summary['quality_ok_ratio'] * 100.0:.1f}%)"
    )
    df_pog = result["df_pog"]
    out_pog = session_dir / "pog.csv"
    df_pog.to_csv(out_pog, index=False)

    fit_err = result["fit_err"]
    val_metrics = result["val_metrics"]
    df_fit = result["df_fit"]
    model = result["model"]
    selected_eye = result["selected_eye"]
    target_debug_rows = result["target_debug_rows"]
    feature_columns = result["feature_columns"]
    effective_degree = result["effective_degree"]
    selected_feature_set = result["feature_set"]
    selection_summary = result.get("selection_summary", {})

    selected_model_type = result.get("model_type", "polynomial")
    calibration_info = {
        "settings": {
            "degree_requested": int(degree),
            "degree": int(effective_degree),
            "model_type": str(selected_model_type),
            "alpha": float(alpha),
            "min_conf": float(min_conf),
            "use_last_seconds": float(use_last_seconds),
            "min_samples_per_target": int(min_samples_per_target),
            "smooth_window": int(smooth_window),
            "stability_threshold": float(stability_threshold),
            "stability_z": float(stability_z),
            "velocity_floor": float(velocity_floor),
            "feature_set_requested": str(feature_set),
            "feature_set": str(selected_feature_set),
            "feature_columns": list(feature_columns),
            "display_smoothing_tau_s": float(display_smoothing_tau_s),
            "display_reset_gap_s": float(display_reset_gap_s),
        },
        "selected_eye": selected_eye,
        "quality": quality_summary,
        "fit_metrics": {
            "targets_used": int(len(df_fit)),
            "fit_error_mean_px": float(np.mean(fit_err)),
            "fit_error_median_px": float(np.median(fit_err)),
        },
        "validation_metrics": val_metrics,
        "model_selection": selection_summary,
        "model": model.to_dict(),
        "targets": target_debug_rows,
    }
    calibration_json = session_dir / "calibration.json"
    calibration_json.write_text(json.dumps(calibration_info, indent=2), encoding="utf-8")

    _log(
        "[Calib] fit_targets="
        f"{len(df_fit)} | fit_mean={np.mean(fit_err):.2f}px | fit_median={np.median(fit_err):.2f}px"
    )
    if int(effective_degree) != int(degree):
        _log(
            f"[Calib] Requested degree={degree}, using degree={effective_degree} "
            f"for feature_set={selected_feature_set} ({len(feature_columns)} features)."
        )
    if str(selection_summary.get("mode", "")).startswith("auto"):
        _log(
            "[Calib] auto_selection="
            f"{selected_feature_set} score={selection_summary.get('selected_score', float('nan')):.2f}"
        )
    if val_metrics.get("n_validation_samples", 0) > 0:
        _log(
            "[Calib] val_mean="
            f"{val_metrics['validation_error_mean_px']:.2f}px | "
            f"val_median={val_metrics['validation_error_median_px']:.2f}px | "
            f"val_p95={val_metrics['validation_error_p95_px']:.2f}px"
        )
    else:
        _log("[Calib] No validation samples survived quality gating.")
    _log(f"[Calib] Wrote {quality_path.name}, {out_pog.name}, {calibration_json.name}")
    return out_pog


def load_calibration(session_dir: str | Path) -> tuple[PolynomialRidgeMapping | RBFKernelMapping, dict]:
    session_dir = Path(session_dir)
    calibration_json = session_dir / "calibration.json"
    if not calibration_json.exists():
        raise FileNotFoundError(calibration_json)

    payload = json.loads(calibration_json.read_text(encoding="utf-8"))
    model_payload = payload.get("model")
    if not model_payload:
        raise RuntimeError(f"Missing model in {calibration_json}")
    if model_payload.get("model_type") == "rbf_kernel":
        model = RBFKernelMapping.from_dict(model_payload)
    elif model_payload.get("model_type") == "tps":
        model = TPSMapping.from_dict(model_payload)
    elif model_payload.get("model_type") == "mlp":
        model = MLPMapping.from_dict(model_payload)
    else:
        model = PolynomialRidgeMapping.from_dict(model_payload)
    return model, payload
