# Regenerates docs/assets/v3_trajectory_diversity.png from the committed v3 metrics. Run from the repo root:
#   python docs/make_v3_chart.py
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

R = "Code/Phase 2/v3/results"
M = {t: json.load(open(f"{R}/{t}/metrics.json")) for t in ("fixed", "rand")}
MODELS = [("vo", "DeepVO · ResNet-18"), ("io", "DeepIO · Bi-LSTM"), ("film1", "DeepVIO · FiLM one-shot"),
          ("film2", "DeepVIO · FiLM two-stage")]
BG, INK, MUTED, GRID = "#1a1b2e", "#e8eaf6", "#9aa3c7", "#2a2c45"
C = {"fixed": "#6b7194", "rand": "#66bb6a"}
fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), dpi=200, sharey=True)
fig.patch.set_facecolor(BG)
for ax, (split, title) in zip(axes, [("test", "Test flights (new random paths)"), ("unseen", "Unseen motion family (linear)")]):
    ax.set_facecolor(BG)
    for i, (k, name) in enumerate(MODELS):
        for j, t in enumerate(("fixed", "rand")):
            v = M[t][split]["aggregate"][k]["ate_mean"]
            y = i * 1.0 + (j - 0.5) * 0.36
            ax.barh(y, v, height=0.34, color=C[t], edgecolor=BG, linewidth=2)
            ax.text(v + 0.6, y, f"{v:.1f}", va="center", color=INK, fontsize=9.5, fontweight="bold" if t == "rand" else "normal")
    ax.set_yticks(range(len(MODELS)))
    ax.set_yticklabels([n for _, n in MODELS], color=INK, fontsize=10)
    ax.set_xlim(0, 45)
    ax.set_title(title, color=INK, fontsize=11.5, loc="left")
    ax.tick_params(axis="x", colors=MUTED)
    ax.tick_params(axis="y", length=0)
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xlabel("ATE (m, lower is better)", color=MUTED, fontsize=9.5)
h = [plt.Rectangle((0, 0), 1, 1, color=C[t]) for t in ("fixed", "rand")]
axes[0].invert_yaxis()  # shared y: invert once
fig.legend(h, ["trained on fixed trajectories (v2-style)", "trained on randomised trajectories (v3)"], loc="upper right",
           ncol=2, frameon=False, labelcolor=INK, fontsize=9.5, bbox_to_anchor=(0.99, 0.925))
fig.suptitle("Same models, same data size: trajectory diversity cuts the best ATE 24.5 → 9.6 m (unseen: 33.0 → 6.8 m)",
             color=INK, fontsize=12.5, fontweight="bold", x=0.01, ha="left", y=0.98)
fig.tight_layout(rect=(0, 0, 1, 0.9))
fig.savefig("docs/assets/v3_trajectory_diversity.png", facecolor=BG)
print("saved")
