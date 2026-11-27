"""
Generate publication-quality Figure 1 (300 DPI) depicting the exact implemented
7-learner strictly chronological Smog Net architecture.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from pathlib import Path

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans"],
})

fig, ax = plt.subplots(figsize=(15.5, 6.8), dpi=300)
ax.set_xlim(0, 15.5)
ax.set_ylim(0, 6.8)
ax.axis("off")

def box(x, y, w, h, title, body="", fc="#f8fafc", ec="#334155", title_c="#0f172a", body_c="#334155",
        title_fs=9.5, body_fs=7.8, lw=1.3, radius=0.14):
    p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0.02,rounding_size={radius}",
                       facecolor=fc, edgecolor=ec, linewidth=lw, zorder=3)
    ax.add_patch(p)
    if body:
        ax.text(x + w/2, y + h - 0.24, title, ha="center", va="top",
                fontsize=title_fs, fontweight="bold", color=title_c, zorder=4)
        ax.text(x + w/2, y + h - 0.50, body, ha="center", va="top",
                fontsize=body_fs, color=body_c, linespacing=1.28, zorder=4)
    else:
        ax.text(x + w/2, y + h/2, title, ha="center", va="center",
                fontsize=title_fs, fontweight="bold", color=title_c, zorder=4)

def arrow(x1, y1, x2, y2, color="#475569", lw=1.3, rad=0.0, ls="-"):
    a = FancyArrowPatch((x1, y1), (x2, y2),
                        connectionstyle=f"arc3,rad={rad}",
                        arrowstyle="-|>,head_length=5.5,head_width=3.2",
                        color=color, linewidth=lw, linestyle=ls, zorder=5)
    ax.add_patch(a)

# Stage container columns
stages = [
    (0.15, 0.25, 2.75, 5.95, "1. INPUT DATA", "Daily multimodal sources"),
    (3.15, 0.25, 3.15, 5.95, "2. CAUSAL FEATURES", "Forward-only ffill(limit=3)"),
    (6.55, 0.25, 3.35, 5.95, "3. SEVEN BASE LEARNERS", "Tabular + 14-day sequence"),
    (10.15, 0.25, 2.80, 5.95, "4. META-LEARNER", "Chronological OOF stacking"),
    (13.20, 0.25, 2.15, 5.95, "5. OUTPUT", "Physical PM2.5 + UQ"),
]
for sx, sy, sw, sh, st, ss in stages:
    bg = FancyBboxPatch((sx, sy), sw, sh, boxstyle="round,pad=0.02,rounding_size=0.18",
                        facecolor="#f8fafc", edgecolor="#cbd5e1", linewidth=1.1, linestyle="--", zorder=1)
    ax.add_patch(bg)
    ax.text(sx + sw/2, sy + sh + 0.42, st, ha="center", va="top", fontsize=10.5, fontweight="bold", color="#0f172a")
    ax.text(sx + sw/2, sy + sh + 0.17, ss, ha="center", va="top", fontsize=8.3, color="#475569")

# Stage 1: Inputs (Daily)
box(0.32, 4.30, 2.41, 1.65, "CPCB Ground Telemetry", "(daily, 2015â€“2020)\nDelhi & Gurugram\nPM2.5, PM10, NO2, NOx,\nCO, SO2, O3, BTX", fc="#eff6ff", ec="#2563eb", title_c="#1e3a8a")
box(0.32, 2.35, 2.41, 1.65, "NASA POWER (MERRA-2)", "(daily, 28.61Â°N, 77.21Â°E)\nT2M, T2M_MAX, T2M_MIN,\nRH2M, WS10M, WD10M,\nPRECTOTCORR", fc="#f0fdf4", ec="#16a34a", title_c="#14532d")
box(0.32, 0.45, 2.41, 1.60, "NASA FIRMS (MODIS)", "(daily, Punjabâ€“Haryana)\n113,545 fire detections\nLag-1 count, log(1+FRP),\nNW transport index*", fc="#fff7ed", ec="#ea580c", title_c="#7c2d12")

# Stage 2: Feature Pipelines
box(3.32, 3.35, 2.81, 2.60, "Tabular Feature Pipeline",
    "37 core features (40 with FIRMS*)\nâ€¢ Calendar & event indicators (8)\nâ€¢ Pollutant lags & rolling stats (13)\nâ€¢ Surface meteorology & train-only\n  inversion proxy (7)\nâ€¢ Gurugram neighbor lags/grads (6)\nâ€¢ Physical interaction terms (3)\nTrain-only medians & StandardScaler",
    fc="#f1f5f9", ec="#475569", title_c="#0f172a", body_fs=7.5)

box(3.32, 0.45, 2.81, 2.55, "Sequence Window Pipeline",
    "14-day Ã— 18-channel tensor\nending at issue day t\nâ€¢ 7 Delhi pollutants\nâ€¢ Cyclical day-of-year (2)\nâ€¢ 6 surface meteorology channels\n  (train-only inversion proxy)\nâ€¢ 2 Gurugram neighbor channels\nâ€¢ Upwind transport vector\nTrain-only channel scaling",
    fc="#f5f3ff", ec="#7c3aed", title_c="#4c1d95", body_fs=7.5)

# Stage 3: All 7 Base Learners individually
tab_models = [
    (5.30, "1. Tuned XGBoost", "Optuna HPO (log1p target)", "#dbeafe", "#2563eb"),
    (4.52, "2. Random Forest", "150 trees, max_depth=12", "#dbeafe", "#2563eb"),
    (3.74, "3. Gradient Boosting", "150 trees, lr=0.05", "#dbeafe", "#2563eb"),
    (2.96, "4. Tabular MLP", "128â€“64â€“32, LayerNorm, DO 0.2", "#e0e7ff", "#4f46e5"),
]
seq_models = [
    (2.05, "5. Sequence LSTM", "2-layer unidirectional (h=48)", "#ede9fe", "#7c3aed"),
    (1.27, "6. BiLSTM + Attention", "Optuna HPO, 2-layer (h=96)", "#ede9fe", "#7c3aed"),
    (0.49, "7. 1D-CNNâ€“BiLSTM + Attn", "Conv1dÃ—2 (64) + BiLSTM (96)", "#ede9fe", "#7c3aed"),
]

for ym, t, b, fc, ec in tab_models:
    box(6.72, ym, 3.01, 0.66, t, b, fc=fc, ec=ec, title_c="#1e3a8a", title_fs=8.8, body_fs=7.3)
for ym, t, b, fc, ec in seq_models:
    box(6.72, ym, 3.01, 0.66, t, b, fc=fc, ec=ec, title_c="#4c1d95", title_fs=8.8, body_fs=7.3)

# Stage 4: Strictly Chronological OOF Meta-Learner
box(10.32, 3.30, 2.46, 2.65, "Chronological OOF",
    "5-split TimeSeriesSplit\nwith 14-day embargo\nâ€¢ Strictly past-only fits\nâ€¢ Internal 15% prefix\n  early stopping\nâ€¢ Zero future-to-past\n  OOF leakage",
    fc="#fefce8", ec="#ca8a04", title_c="#713f12", body_fs=7.7)

box(10.32, 0.65, 2.46, 2.15, "Non-Negative Ridge\nMeta-Learner",
    "\nÎ± = 10.0, weights â‰¥ 0\nCombines all 7 base\nlearners on log(1+y)\nscale",
    fc="#ecfdf5", ec="#059669", title_c="#064e3b", body_fs=7.8)

# Stage 5: Output
box(13.36, 4.10, 1.83, 1.65, "Target Inversion", "Å· = max(1, exp(áº‘) âˆ’ 1)\nRestores physical\nPM2.5 (Âµg/mÂ³)", fc="#f1f5f9", ec="#475569", body_fs=7.6)
box(13.36, 2.15, 1.83, 1.55, "Next-Day / Multi-\nHorizon Forecast", "\nt+1, t+3, t+7\nPM2.5 (Âµg/mÂ³)", fc="#dbeafe", ec="#1d4ed8", title_c="#1e3a8a", body_fs=7.8)
box(13.36, 0.55, 1.83, 1.25, "Split Conformal\nIntervals", "\nClean val calibration\n95% nominal band", fc="#fef2f2", ec="#dc2626", title_c="#7f1d1d", body_fs=7.5)

# Arrows Stage 1 -> Stage 2
arrow(2.73, 5.10, 3.32, 4.90)
arrow(2.73, 4.85, 3.32, 2.10)
arrow(2.73, 3.35, 3.32, 4.50)
arrow(2.73, 2.95, 3.32, 1.75)
arrow(2.73, 1.25, 3.32, 4.00, ls="--", color="#ea580c")

# Arrows Stage 2 -> Stage 3
for ym in [5.63, 4.85, 4.07, 3.29]:
    arrow(6.13, 4.65, 6.72, ym, color="#2563eb", lw=1.1)
for ym in [2.38, 1.60, 0.82]:
    arrow(6.13, 1.72, 6.72, ym, color="#7c3aed", lw=1.1)

# Arrows Stage 3 -> Stage 4
for ym in [5.63, 4.85, 4.07, 3.29, 2.38, 1.60, 0.82]:
    arrow(9.73, ym, 10.32, 1.75, color="#475569", lw=0.95)
arrow(11.55, 3.30, 11.55, 2.80, color="#ca8a04", lw=1.5, ls="--")

# Arrows Stage 4 -> Stage 5
arrow(12.78, 1.75, 13.36, 4.90, color="#059669", lw=1.4)
arrow(14.27, 4.10, 14.27, 3.70, color="#1d4ed8", lw=1.4)
arrow(14.27, 2.15, 14.27, 1.80, color="#dc2626", lw=1.3)

ax.text(0.20, 0.03, "*NASA FIRMS active-fire features evaluated in the dedicated 40-feature XGBoost satellite ablation.",
        fontsize=7.8, style="italic", color="#475569")

out = Path("figures/FIGURE_1_architecture_diagram.png")
out.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(out, dpi=300, bbox_inches="tight", facecolor="white")
plt.close(fig)
print(f"Saved 7-learner Figure 1 to {out}")

