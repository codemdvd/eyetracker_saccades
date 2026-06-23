"""
Generate thesis figures for the top-5 calibration sessions.

Produces:
  thesis_figures/fig_cross_subject.png       -- Figure 5.Z: 5-subject bar chart
  thesis_figures/fig_feature_sets_all.png    -- Figure 5.X: feature-set comparison all 5 subjects
  thesis_figures/fig_target_heatmap_s1.png   -- Figure 5.Y: per-target heatmap S1 hybrid vs l2cs_hybrid
"""

import sys
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.colors as mcolors
import pandas as pd

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "src"))

OUT_DIR = ROOT / "thesis_figures"
OUT_DIR.mkdir(exist_ok=True)

SESSIONS_DIR = ROOT / "scripts" / "sessions"

TOP5 = [
    ("2026-06-12_12-42-33_TOP1", "S1", "l2cs_hybrid"),
    ("2026-06-10_22-27-56_TOP2", "S2", "hybrid_head"),
    ("2026-06-13_01-55-24_TOP3", "S3", "l2cs_hybrid"),
    ("2026-06-12_13-13-32_TOP4", "S4", "l2cs_hybrid_head"),
    ("2026-06-15_20-36-27_TOP5", "S5", "geometry"),
]

# Results from our calibration run (AUTO, trim_lead=0.5s)
AUTO_RESULTS = {
    "S1": {"median": 77.4, "p95": 163.7, "feature_set": "l2cs_hybrid"},
    "S2": {"median": 81.8, "p95": 164.3, "feature_set": "hybrid_head"},
    "S3": {"median": 105.9, "p95": 210.9, "feature_set": "l2cs_hybrid"},
    "S4": {"median": 121.8, "p95": 258.7, "feature_set": "l2cs_hybrid_head"},
    "S5": {"median": 121.7, "p95": 244.6, "feature_set": "geometry"},
}

# Feature-set ablation — all 5 subjects (evaluated, None = columns not available)
# med values; AUTO row contains the selected feature set name
ALL_FS_DATA = {
    "S1": {
        "hybrid":           {"med": 94.1,  "p95": 179.4},
        "hybrid_head":      {"med": 110.2, "p95": 225.7},
        "landmark":         {"med": 113.6, "p95": 272.1},
        "geometry":         {"med": 109.5, "p95": 257.1},
        "l2cs_hybrid":      {"med": 80.4,  "p95": 169.0},
        "l2cs_hybrid_head": {"med": 80.7,  "p95": 167.0},
        "AUTO": {"med": 77.4, "p95": 163.7, "fs": "l2cs_hybrid"},
    },
    "S2": {
        "hybrid":      {"med": 89.9, "p95": 173.8},
        "hybrid_head": {"med": 82.4, "p95": 165.1},
        "landmark":    {"med": 105.7, "p95": 223.0},
        "geometry":    {"med": 91.5, "p95": 187.3},
        "AUTO": {"med": 81.8, "p95": 164.3, "fs": "hybrid_head"},
    },
    # S3: 49 calib targets (extended protocol), L2CS available
    "S3": {
        "hybrid":           {"med": 110.9, "p95": 218.8},
        "hybrid_head":      {"med": 111.3, "p95": 223.0},
        "landmark":         {"med": 139.3, "p95": 261.8},
        "geometry":         {"med": 133.2, "p95": 281.2},
        "l2cs_hybrid":      {"med": 107.1, "p95": 213.2},
        "l2cs_hybrid_head": {"med": 111.0, "p95": 214.6},
        "AUTO": {"med": 105.9, "p95": 210.9, "fs": "l2cs_hybrid"},
    },
    # S4: 25 calib targets, L2CS available
    "S4": {
        "hybrid":           {"med": 137.0, "p95": 287.6},
        "hybrid_head":      {"med": 133.3, "p95": 279.2},
        "landmark":         {"med": 112.3, "p95": 256.6},
        "geometry":         {"med": 135.9, "p95": 285.9},
        "l2cs_hybrid":      {"med": 136.1, "p95": 281.7},
        "l2cs_hybrid_head": {"med": 133.9, "p95": 277.4},
        "AUTO": {"med": 121.8, "p95": 258.7, "fs": "l2cs_hybrid_head"},
    },
    # S5: 25 calib targets, Daheng ~202 fps, no L2CS
    "S5": {
        "hybrid":      {"med": 155.4, "p95": 277.8},
        "hybrid_head": {"med": 151.0, "p95": 272.7},
        "landmark":    {"med": 207.8, "p95": 418.9},
        "geometry":    {"med": 158.4, "p95": 282.4},
        "AUTO": {"med": 121.7, "p95": 244.6, "fs": "geometry"},
    },
}

# ─── colour palette ───────────────────────────────────────────────────────────
BLUE   = "#2166AC"
ORANGE = "#D6604D"
GREY   = "#888888"
GREEN  = "#4DAC26"
PURPLE = "#762A83"
SUBJECT_COLORS = [BLUE, GREEN, ORANGE, PURPLE, GREY]

FS_COLORS = {
    "hybrid":           "#4393C3",
    "hybrid_head":      "#92C5DE",
    "l2cs_hybrid":      "#D6604D",
    "l2cs_hybrid_head": "#F4A582",
    "l2cs_only":        "#BABABA",
}

# ─── Figure 5.Z  Cross-subject bar chart ─────────────────────────────────────
def fig_cross_subject():
    subjects = list(AUTO_RESULTS.keys())
    medians = [AUTO_RESULTS[s]["median"] for s in subjects]
    p95s    = [AUTO_RESULTS[s]["p95"]    for s in subjects]
    fsets   = [AUTO_RESULTS[s]["feature_set"] for s in subjects]

    x = np.arange(len(subjects))
    w = 0.35

    fig, ax = plt.subplots(figsize=(8, 5))
    bars_med = ax.bar(x - w/2, medians, w, label="Median error (px)",
                      color=SUBJECT_COLORS, edgecolor="white", linewidth=0.7, zorder=3)
    bars_p95 = ax.bar(x + w/2, p95s,    w, label="P95 error (px)",
                      color=SUBJECT_COLORS, edgecolor="white", linewidth=0.7,
                      alpha=0.45, hatch="///", zorder=3)

    # value labels
    for bar, v in zip(bars_med, medians):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 3,
                f"{v:.0f}", ha="center", va="bottom", fontsize=9, fontweight="bold")
    for bar, v in zip(bars_p95, p95s):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 3,
                f"{v:.0f}", ha="center", va="bottom", fontsize=9)

    ax.set_xticks(x)
    # subject label + feature set on two lines
    ax.set_xticklabels(
        [f"{s}\n({fs})" for s, fs in zip(subjects, fsets)],
        fontsize=9,
    )
    ax.set_ylabel("Validation error (px)", fontsize=11)
    ax.set_title("Gaze calibration accuracy — 5 subjects (AUTO feature selection)",
                 fontsize=12, pad=12)
    ax.set_ylim(0, 320)
    fig.set_size_inches(8, 5)
    ax.yaxis.grid(True, linestyle="--", alpha=0.5, zorder=0)
    ax.set_axisbelow(True)

    mean_med = np.mean(medians)
    ax.axhline(mean_med, color=BLUE, linestyle="--", linewidth=1.2, alpha=0.6,
               label=f"Mean median = {mean_med:.0f} px")

    # custom legend
    patch_med = mpatches.Patch(facecolor="#888888", edgecolor="white", label="Median error")
    patch_p95 = mpatches.Patch(facecolor="#888888", edgecolor="white", alpha=0.45,
                                hatch="///", label="P95 error")
    line_mean = plt.Line2D([0], [0], color=BLUE, linestyle="--", linewidth=1.2,
                           label=f"Mean median = {mean_med:.0f} px")
    ax.legend(handles=[patch_med, patch_p95, line_mean], fontsize=9,
              loc="upper left", framealpha=0.85)

    fig.tight_layout()
    out = OUT_DIR / "fig_cross_subject.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {out}")


# ─── Figure 5.X  Feature-set comparison — all 5 subjects ────────────────────
FS_ORDER = ["hybrid", "hybrid_head", "landmark", "geometry", "l2cs_hybrid", "l2cs_hybrid_head"]
FS_COLORS_EXT = {
    "hybrid":           "#4393C3",
    "hybrid_head":      "#92C5DE",
    "landmark":         "#4DAC26",
    "geometry":         "#A6D854",
    "l2cs_hybrid":      "#D6604D",
    "l2cs_hybrid_head": "#F4A582",
    "AUTO":             "#333333",
}
AUTO_COLOR = "#333333"

def fig_feature_sets_all():
    subjects = list(ALL_FS_DATA.keys())  # S1..S5
    n_subj = len(subjects)

    fig, axes = plt.subplots(2, 3, figsize=(15, 8), sharey=False)
    axes_flat = axes.flatten()

    for idx, subj in enumerate(subjects):
        ax = axes_flat[idx]
        data = ALL_FS_DATA[subj]
        auto = data["AUTO"]

        # ordered feature sets available for this subject
        fsets = [f for f in FS_ORDER if f in data]
        meds  = [data[f]["med"] for f in fsets]
        colors = [FS_COLORS_EXT[f] for f in fsets]
        x = np.arange(len(fsets) + 1)  # +1 for AUTO

        # feature set bars
        bars = ax.bar(x[:-1], meds, 0.6, color=colors, edgecolor="white",
                      linewidth=0.6, zorder=3)
        # AUTO bar (last)
        ax.bar(x[-1], auto["med"], 0.6, color=AUTO_COLOR, edgecolor="white",
               linewidth=0.6, zorder=3)

        # value labels
        cap = 300
        for bar, v in zip(bars, meds):
            ax.text(bar.get_x() + bar.get_width()/2, min(v, cap) + 4,
                    f"{v:.0f}", ha="center", va="bottom", fontsize=7.5,
                    fontweight="bold", color="black")
        ax.text(x[-1], auto["med"] + 4, f"{auto['med']:.0f}",
                ha="center", va="bottom", fontsize=7.5,
                fontweight="bold", color="white" if False else "black")

        labels = [f.replace("_", "\n") for f in fsets] + [f"AUTO\n({auto['fs'].replace('_',chr(10))})"]
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=7)
        ax.set_title(f"{subj} — {AUTO_RESULTS[subj]['feature_set']} / AUTO={auto['med']:.0f} px",
                     fontsize=10, pad=6)
        ax.set_ylabel("Median error (px)", fontsize=9)
        ax.set_ylim(0, cap + 40)
        ax.yaxis.grid(True, linestyle="--", alpha=0.4, zorder=0)
        ax.set_axisbelow(True)

    # hide unused 6th subplot, use it for legend
    ax_leg = axes_flat[5]
    ax_leg.axis("off")
    handles = [mpatches.Patch(facecolor=FS_COLORS_EXT[f], label=f) for f in FS_ORDER]
    handles.append(mpatches.Patch(facecolor=AUTO_COLOR, label="AUTO (best cross-val)"))
    ax_leg.legend(handles=handles, title="Feature set", fontsize=9,
                  loc="center", framealpha=0.9, title_fontsize=10)

    fig.suptitle("Calibration accuracy by feature set — all 5 subjects", fontsize=13, y=1.01)
    fig.tight_layout()
    out = OUT_DIR / "fig_feature_sets_all.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {out}")


# ─── Figure 5.Y  Per-target error heatmap  S1  hybrid vs l2cs_hybrid ─────────
def _per_target_errors(session_dir: Path, feature_set: str) -> pd.DataFrame:
    from eye_tracker.pipelines.calibration import evaluate_calibration, VALIDATION_PHASE
    result = evaluate_calibration(str(session_dir), feature_set=feature_set)
    df_pog = result["df_pog"]

    val_mask = (
        (pd.to_numeric(df_pog.get("ok"), errors="coerce").fillna(0).astype(int) == 1)
        & (pd.to_numeric(df_pog.get("target_active"), errors="coerce").fillna(0).astype(int) == 1)
        & (df_pog.get("target_phase", pd.Series(dtype="string")).astype("string") == str(VALIDATION_PHASE))
        & pd.to_numeric(df_pog.get("pog_x"), errors="coerce").notna()
        & pd.to_numeric(df_pog.get("pog_y"), errors="coerce").notna()
    )
    df_val = df_pog.loc[val_mask].copy()

    # trim lead
    t = pd.to_numeric(df_val["t_capture_s"], errors="coerce")
    tid = df_val["target_id"]
    t_start = t.groupby(tid).transform("min")
    df_val = df_val[t - t_start >= 0.5]

    df_val["err"] = np.hypot(
        pd.to_numeric(df_val["pog_x"], errors="coerce") - pd.to_numeric(df_val["target_x"], errors="coerce"),
        pd.to_numeric(df_val["pog_y"], errors="coerce") - pd.to_numeric(df_val["target_y"], errors="coerce"),
    )

    per_target = (
        df_val.groupby("target_id")
        .agg(
            target_x=("target_x", "first"),
            target_y=("target_y", "first"),
            median_err=("err", "median"),
            p95_err=("err", lambda x: np.percentile(x, 95)),
            n=("err", "count"),
        )
        .reset_index()
    )
    return per_target


def fig_target_heatmap_s1():
    s1_dir = SESSIONS_DIR / "2026-06-12_12-42-33_TOP1"
    print("  running calibration for S1 hybrid …")
    df_hybrid    = _per_target_errors(s1_dir, "hybrid")
    print("  running calibration for S1 l2cs_hybrid …")
    df_l2cs      = _per_target_errors(s1_dir, "l2cs_hybrid")

    merged = df_hybrid.merge(df_l2cs, on="target_id", suffixes=("_hyb", "_l2cs"))
    merged["delta"] = merged["median_err_hyb"] - merged["median_err_l2cs"]  # positive = l2cs better

    W, H = 2560, 1600
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    def _scatter(ax, df_x, df_y, vals, title, cmap, vmin, vmax, label):
        sc = ax.scatter(df_x, df_y, c=vals, cmap=cmap, vmin=vmin, vmax=vmax,
                        s=350, edgecolors="white", linewidths=0.8, zorder=4)
        for _, row in merged.iterrows():
            ax.annotate(f"{vals[_ if hasattr(vals, '__getitem__') else 0]:.0f}",
                        (row["target_x_hyb"], row["target_y_hyb"]),
                        ha="center", va="center", fontsize=7, color="white", fontweight="bold",
                        zorder=5)
        cbar = fig.colorbar(sc, ax=ax, shrink=0.85, pad=0.02)
        cbar.set_label(label, fontsize=9)
        ax.set_xlim(0, W); ax.set_ylim(H, 0)
        ax.set_aspect("equal")
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("Screen X (px)"); ax.set_ylabel("Screen Y (px)")
        ax.tick_params(labelsize=8)

    vmax_err = max(merged["median_err_hyb"].max(), merged["median_err_l2cs"].max())
    vmax_err = np.ceil(vmax_err / 50) * 50

    # panel 1: hybrid
    sc1 = axes[0].scatter(merged["target_x_hyb"], merged["target_y_hyb"],
                          c=merged["median_err_hyb"], cmap="YlOrRd",
                          vmin=0, vmax=vmax_err, s=380,
                          edgecolors="white", linewidths=0.8, zorder=4)
    for _, row in merged.iterrows():
        axes[0].annotate(f"{row['median_err_hyb']:.0f}",
                         (row["target_x_hyb"], row["target_y_hyb"]),
                         ha="center", va="center", fontsize=7.5,
                         color="white", fontweight="bold", zorder=5)
    cb1 = fig.colorbar(sc1, ax=axes[0], shrink=0.85, pad=0.02)
    cb1.set_label("Median error (px)", fontsize=9)
    axes[0].set_title("S1 — hybrid (baseline)", fontsize=11)

    # panel 2: l2cs_hybrid
    sc2 = axes[1].scatter(merged["target_x_l2cs"], merged["target_y_l2cs"],
                          c=merged["median_err_l2cs"], cmap="YlOrRd",
                          vmin=0, vmax=vmax_err, s=380,
                          edgecolors="white", linewidths=0.8, zorder=4)
    for _, row in merged.iterrows():
        axes[1].annotate(f"{row['median_err_l2cs']:.0f}",
                         (row["target_x_l2cs"], row["target_y_l2cs"]),
                         ha="center", va="center", fontsize=7.5,
                         color="white", fontweight="bold", zorder=5)
    cb2 = fig.colorbar(sc2, ax=axes[1], shrink=0.85, pad=0.02)
    cb2.set_label("Median error (px)", fontsize=9)
    axes[1].set_title("S1 — l2cs_hybrid", fontsize=11)

    # panel 3: improvement (delta)
    dmax = max(abs(merged["delta"].min()), abs(merged["delta"].max()))
    dmax = max(dmax, 20)
    sc3 = axes[2].scatter(merged["target_x_hyb"], merged["target_y_hyb"],
                          c=merged["delta"], cmap="RdYlGn",
                          vmin=-dmax, vmax=dmax, s=380,
                          edgecolors="white", linewidths=0.8, zorder=4)
    for _, row in merged.iterrows():
        sign = "+" if row["delta"] > 0 else ""
        axes[2].annotate(f"{sign}{row['delta']:.0f}",
                         (row["target_x_hyb"], row["target_y_hyb"]),
                         ha="center", va="center", fontsize=7.5,
                         color="white", fontweight="bold", zorder=5)
    cb3 = fig.colorbar(sc3, ax=axes[2], shrink=0.85, pad=0.02)
    cb3.set_label("hybrid − l2cs_hybrid (px,\npositive = L2CS better)", fontsize=9)
    axes[2].set_title("Improvement from L2CS (px)", fontsize=11)

    for ax in axes:
        ax.set_xlim(0, W); ax.set_ylim(H, 0)
        ax.set_aspect("equal")
        ax.set_xlabel("Screen X (px)", fontsize=9)
        ax.set_ylabel("Screen Y (px)", fontsize=9)
        ax.tick_params(labelsize=8)
        ax.set_facecolor("#F5F5F5")

    fig.suptitle("Per-target median gaze error — Subject 1 (2560×1600 display)",
                 fontsize=12, y=1.01)
    fig.tight_layout()
    out = OUT_DIR / "fig_target_heatmap_s1.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {out}")


# ─── Figure 6.10  Fixation centroids — S1 and S2 ────────────────────────────
def fig_fixation_centroids():
    import warnings; warnings.filterwarnings("ignore")
    from eye_tracker.events import extract_gaze_events

    pairs = [
        ("S1", SESSIONS_DIR / "2026-06-12_12-42-33_TOP1"),
        ("S2", SESSIONS_DIR / "2026-06-10_22-27-56_TOP2"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    cmap = plt.get_cmap("plasma")

    for ax, (label, sess_dir) in zip(axes, pairs):
        ev_path = extract_gaze_events(str(sess_dir), log=lambda m: None)
        ev = pd.read_csv(ev_path)
        fix = ev[ev["type"] == "fixation"].copy()

        # target positions from targets.csv
        tgt = pd.read_csv(sess_dir / "targets.csv")
        W = int(tgt["screen_w"].iloc[0])
        H = int(tgt["screen_h"].iloc[0])

        dur = fix["duration_ms"].values
        norm_dur = (dur - dur.min()) / (dur.max() - dur.min() + 1e-6)

        sc = ax.scatter(
            fix["centroid_x"], fix["centroid_y"],
            c=dur, cmap="plasma",
            s=norm_dur * 200 + 30,
            alpha=0.75, edgecolors="white", linewidths=0.4, zorder=3,
        )
        # target crosses
        for _, row in tgt.iterrows():
            m = "x" if row["phase"] == "val" else "+"
            ax.plot(row["x_px"], row["y_px"], m, color="white",
                    markersize=7, markeredgewidth=1.2, zorder=4)

        cbar = fig.colorbar(sc, ax=ax, shrink=0.85, pad=0.02)
        cbar.set_label("Fixation duration (ms)", fontsize=9)
        ax.set_xlim(0, W); ax.set_ylim(H, 0)
        ax.set_facecolor("#222222")
        ax.set_title(
            f"{label} — {len(fix)} fixations  (median {fix['duration_ms'].median():.0f} ms)",
            fontsize=11,
        )
        ax.set_xlabel("Screen X (px)", fontsize=9)
        ax.set_ylabel("Screen Y (px)", fontsize=9)
        ax.tick_params(labelsize=8)

    fig.suptitle("Fixation centroids — S1 and S2 (calibration protocol)", fontsize=12, y=1.01)
    fig.tight_layout()
    out = OUT_DIR / "fig_fixation_centroids.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {out}")


# ─── Figure 5.11  Microsaccade properties — all 5 subjects ───────────────────
def fig_microsaccades():
    import warnings; warnings.filterwarnings("ignore")
    from eye_tracker.events import extract_gaze_events

    SUBJ_COLORS_5 = dict(zip(["S1","S2","S3","S4","S5"], SUBJECT_COLORS))

    all_msc = []
    for folder, label, _ in TOP5:
        ev_path = extract_gaze_events(str(SESSIONS_DIR / folder), log=lambda m: None)
        ev = pd.read_csv(ev_path)
        msc = ev[ev["type"] == "microsaccade"].copy()
        msc["subject"] = label
        all_msc.append(msc)
    df = pd.concat(all_msc, ignore_index=True)

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))

    # panel 1: duration distribution per subject
    ax = axes[0]
    bins_dur = np.linspace(0, 120, 25)
    for subj in ["S1","S2","S3","S4","S5"]:
        d = df[df["subject"]==subj]["duration_ms"]
        ax.hist(d, bins=bins_dur, alpha=0.55, color=SUBJ_COLORS_5[subj],
                label=f"{subj} (n={len(d)})", edgecolor="white", linewidth=0.3)
    ax.axvspan(8, 50, alpha=0.07, color="gray", label="Typical range 8–50 ms")
    ax.set_xlabel("Duration (ms)", fontsize=10)
    ax.set_ylabel("Count", fontsize=10)
    ax.set_title("Microsaccade duration", fontsize=11)
    ax.legend(fontsize=8, loc="upper right")
    ax.set_xlim(0, 120)

    # panel 2: amplitude distribution per subject
    ax = axes[1]
    bins_amp = np.linspace(0, 0.08, 25)
    for subj in ["S1","S2","S3","S4","S5"]:
        a = df[df["subject"]==subj]["amplitude_roi"].dropna()
        ax.hist(a, bins=bins_amp, alpha=0.55, color=SUBJ_COLORS_5[subj],
                label=f"{subj}", edgecolor="white", linewidth=0.3)
    ax.set_xlabel("Amplitude (ROI units)", fontsize=10)
    ax.set_ylabel("Count", fontsize=10)
    ax.set_title("Microsaccade amplitude", fontsize=11)
    ax.legend(fontsize=8, loc="upper right")

    # panel 3: duration vs amplitude scatter (all subjects)
    ax = axes[2]
    for subj in ["S1","S2","S3","S4","S5"]:
        sub = df[df["subject"]==subj].dropna(subset=["amplitude_roi"])
        ax.scatter(sub["duration_ms"], sub["amplitude_roi"],
                   color=SUBJ_COLORS_5[subj], alpha=0.6, s=25,
                   edgecolors="white", linewidths=0.3, label=subj, zorder=3)
    ax.axvspan(8, 50, alpha=0.07, color="gray")
    ax.set_xlabel("Duration (ms)", fontsize=10)
    ax.set_ylabel("Amplitude (ROI units)", fontsize=10)
    ax.set_title("Duration vs. amplitude", fontsize=11)
    ax.legend(fontsize=8)
    ax.set_xlim(0, 200)

    total_n = len(df)
    fig.suptitle(f"Microsaccade properties — all 5 subjects (n={total_n} total)",
                 fontsize=12, y=1.01)
    fig.tight_layout()
    out = OUT_DIR / "fig_microsaccades.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {out}")


if __name__ == "__main__":
    print("=== Figure 5.Z: cross-subject bar chart ===")
    fig_cross_subject()

    print("=== Figure 5.X: feature-set comparison all subjects ===")
    fig_feature_sets_all()

    print("=== Figure 5.Y: per-target heatmap S1 ===")
    fig_target_heatmap_s1()

    print("=== Figure 6.10: fixation centroids S1 + S2 ===")
    fig_fixation_centroids()

    print("=== Figure 5.11: microsaccade properties all subjects ===")
    fig_microsaccades()

    print("\nDone. All figures saved to thesis_figures/")
