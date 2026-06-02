"""
Gráfica: Eficiencia de predicción de LightGBM para festivos vs baseline
Fuente de datos: data/output/metrics.json
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

# ---------------------------------------------------------------------------
# DATOS EXTRAÍDOS DE metrics.json
# ---------------------------------------------------------------------------
MODELOS = ["Baseline", "RandomForest", "LightGBM", "LGB_PerLinea"]
LABELS  = ["Baseline", "Random\nForest", "LightGBM\nGlobal", "LightGBM\nPor Línea"]
COLORES = ["#94a3b8", "#f59e0b", "#3b82f6", "#10b981"]

MAE_FESTIVO = {
    "Baseline":    2356.90,
    "RandomForest": 762.56,
    "LightGBM":    756.51,
    "LGB_PerLinea": 750.51,
}
MAE_NORMAL = {
    "Baseline":    671.01,
    "RandomForest": 750.36,
    "LightGBM":    762.50,
    "LGB_PerLinea": 714.93,
}
RMSE_FESTIVO = {
    "Baseline":    6932.19,
    "RandomForest": 3858.66,
    "LightGBM":    3779.68,
    "LGB_PerLinea": 3801.96,
}
RMSE_NORMAL = {
    "Baseline":    2872.69,
    "RandomForest": 3160.38,
    "LightGBM":    3142.68,
    "LGB_PerLinea": 3140.56,
}

# Mejora relativa en MAE festivos vs baseline
BASE_MAE_FEST = MAE_FESTIVO["Baseline"]
mejora_festivo = {m: (BASE_MAE_FEST - MAE_FESTIVO[m]) / BASE_MAE_FEST * 100 for m in MODELOS}

# Ratio festivo / normal (cuánto peor es en festivos)
ratio = {m: MAE_FESTIVO[m] / MAE_NORMAL[m] for m in MODELOS}

# ---------------------------------------------------------------------------
# FIGURA — 3 paneles
# ---------------------------------------------------------------------------
fig = plt.figure(figsize=(16, 11), facecolor="#0f172a")
fig.suptitle(
    "Eficiencia de Predicción en Días Festivos — Metro de Medellín 2025",
    fontsize=17, fontweight="bold", color="white", y=0.97
)

gs = fig.add_gridspec(2, 2, hspace=0.45, wspace=0.35,
                       left=0.07, right=0.96, top=0.91, bottom=0.09)

ax1 = fig.add_subplot(gs[0, :])   # panel superior — barra agrupada MAE
ax2 = fig.add_subplot(gs[1, 0])   # panel inferior izq — mejora %
ax3 = fig.add_subplot(gs[1, 1])   # panel inferior der — ratio festivo/normal

DARK_BG  = "#1e293b"
GRID_CLR = "#334155"
TEXT_CLR = "#e2e8f0"

for ax in [ax1, ax2, ax3]:
    ax.set_facecolor(DARK_BG)
    ax.tick_params(colors=TEXT_CLR, labelsize=9)
    ax.spines["bottom"].set_color(GRID_CLR)
    ax.spines["left"].set_color(GRID_CLR)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.yaxis.grid(True, color=GRID_CLR, linewidth=0.6, alpha=0.7)
    ax.set_axisbelow(True)
    ax.title.set_color(TEXT_CLR)


# ── PANEL 1: MAE Festivos vs Normales (barra agrupada) ─────────────────────
x  = np.arange(len(MODELOS))
w  = 0.34

mae_fest_vals  = [MAE_FESTIVO[m]  for m in MODELOS]
mae_norm_vals  = [MAE_NORMAL[m]   for m in MODELOS]
rmse_fest_vals = [RMSE_FESTIVO[m] for m in MODELOS]

bars_fest = ax1.bar(x - w/2, mae_fest_vals, w,
                    color=COLORES, alpha=0.95, label="MAE — Festivos",
                    edgecolor="white", linewidth=0.4)
bars_norm = ax1.bar(x + w/2, mae_norm_vals, w,
                    color=COLORES, alpha=0.45, label="MAE — Días normales",
                    edgecolor="white", linewidth=0.4, hatch="//")

# Etiquetas de valor
for bar in bars_fest:
    h = bar.get_height()
    ax1.text(bar.get_x() + bar.get_width()/2, h + 30,
             f"{h:,.0f}", ha="center", va="bottom",
             fontsize=8.5, color=TEXT_CLR, fontweight="bold")

for bar in bars_norm:
    h = bar.get_height()
    ax1.text(bar.get_x() + bar.get_width()/2, h + 30,
             f"{h:,.0f}", ha="center", va="bottom",
             fontsize=8.5, color=TEXT_CLR)

# Anotación de mejora de LightGBM sobre baseline en festivos
ax1.annotate(
    f"−{mejora_festivo['LightGBM']:.1f}% vs\nBaseline festivos",
    xy=(x[2] - w/2, mae_fest_vals[2]),
    xytext=(x[2] - w/2 + 0.55, mae_fest_vals[2] + 320),
    fontsize=8.5, color="#34d399", fontweight="bold",
    arrowprops=dict(arrowstyle="->", color="#34d399", lw=1.4),
)

ax1.set_xticks(x)
ax1.set_xticklabels(LABELS, fontsize=10, color=TEXT_CLR)
ax1.set_ylabel("MAE (pasajeros/hora)", color=TEXT_CLR, fontsize=10)
ax1.set_title("MAE por Tipo de Día — Festivos vs Normales", fontsize=12, pad=8)
ax1.set_ylim(0, max(mae_fest_vals) * 1.25)

legend_fest  = mpatches.Patch(color="#64748b", label="MAE — Festivos (barra sólida)")
legend_norm  = mpatches.Patch(color="#64748b", alpha=0.45, hatch="//",
                              label="MAE — Días normales (trama)")
ax1.legend(handles=[legend_fest, legend_norm],
           facecolor=DARK_BG, edgecolor=GRID_CLR, labelcolor=TEXT_CLR,
           fontsize=9, loc="upper right")


# ── PANEL 2: Mejora % en MAE festivos vs baseline ──────────────────────────
mejoras = [mejora_festivo[m] for m in MODELOS]
colores_barra = ["#94a3b8" if m == 0 else ("#34d399" if m > 0 else "#f87171")
                 for m in mejoras]

bars2 = ax2.bar(LABELS, mejoras, color=colores_barra,
                edgecolor="white", linewidth=0.4, width=0.55)

ax2.axhline(0, color=GRID_CLR, linewidth=1)
for bar, val in zip(bars2, mejoras):
    ypos = val + 0.8 if val >= 0 else val - 2.5
    ax2.text(bar.get_x() + bar.get_width()/2, ypos,
             f"{val:+.1f}%", ha="center", va="bottom",
             fontsize=9, color=TEXT_CLR, fontweight="bold")

ax2.set_title("Reducción de MAE en Festivos\nvs Baseline", fontsize=11, pad=8)
ax2.set_ylabel("Mejora relativa (%)", color=TEXT_CLR, fontsize=10)
ax2.tick_params(axis="x", labelsize=9)
ax2.set_ylim(min(mejoras) - 8, max(mejoras) + 10)


# ── PANEL 3: Ratio MAE festivo / MAE normal ─────────────────────────────────
ratios = [ratio[m] for m in MODELOS]
colores_ratio = ["#f87171" if r > 1.5 else ("#fbbf24" if r > 1.1 else "#34d399")
                 for r in ratios]

bars3 = ax3.bar(LABELS, ratios, color=colores_ratio,
                edgecolor="white", linewidth=0.4, width=0.55)

ax3.axhline(1.0, color="#34d399", linewidth=1.2, linestyle="--", alpha=0.8,
            label="Ratio ideal = 1")
for bar, val in zip(bars3, ratios):
    ax3.text(bar.get_x() + bar.get_width()/2, val + 0.02,
             f"{val:.2f}×", ha="center", va="bottom",
             fontsize=9.5, color=TEXT_CLR, fontweight="bold")

ax3.set_title("Ratio MAE Festivos / Normales\n(más cerca de 1× = mejor)", fontsize=11, pad=8)
ax3.set_ylabel("Ratio MAE festivo / normal", color=TEXT_CLR, fontsize=10)
ax3.tick_params(axis="x", labelsize=9)
ax3.legend(facecolor=DARK_BG, edgecolor=GRID_CLR, labelcolor=TEXT_CLR, fontsize=8)
ax3.set_ylim(0, max(ratios) * 1.25)


# ── NOTA AL PIE ─────────────────────────────────────────────────────────────
fig.text(
    0.5, 0.01,
    "Test set: enero–sep 2025  |  Festivos: 2,344 registros  |  Normales: 47,380 registros  |  "
    "Festivos colombianos según librería `holidays`",
    ha="center", fontsize=8, color="#94a3b8"
)

OUT = "data/output/holiday_efficiency.png"
plt.savefig(OUT, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
print(f"Gráfica guardada en {OUT}")
