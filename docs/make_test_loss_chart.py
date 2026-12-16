# Regenerates docs/assets/test_loss_progression.png. Run from the repo root:
#   python docs/make_test_loss_chart.py
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
# Numbers from Code/Phase 2/report.tex, Table I (test loss = L1 pos + geodesic rot)
rows = [
 ("Original data", [("DeepVO · CNN",0.3017),("DeepIO · LSTM",0.5430),("DeepVIO · concat",0.5129)]),
 ("Curated data",  [("DeepVO · CNN",0.1822),("DeepIO · LSTM",0.2437),("DeepVIO · concat",0.2055)]),
 ("V2 architecture",[("DeepVO · ResNet-18",0.0295),("DeepVIO · FiLM one-shot",0.1331),("DeepVIO · FiLM two-stage",0.0237)]),
]
BG="#1a1b2e"; INK="#e8eaf6"; MUTED="#9aa3c7"; GRID="#2a2c45"; BAR="#5b6185"; HI="#66bb6a"
fig, ax = plt.subplots(figsize=(10, 5.6), dpi=200)
fig.patch.set_facecolor(BG); ax.set_facecolor(BG)
y=0; yt=[]; yl=[]
for gi,(grp,items) in enumerate(rows):
    ax.text(-0.004, y-0.75, grp.upper(), color=MUTED, fontsize=9, fontweight="bold", ha="right", va="center")
    for name,v in items:
        best = "two-stage" in name
        ax.barh(y, v, height=0.62, color=HI if best else BAR, edgecolor=BG, linewidth=2)
        ax.text(v+0.006, y, f"{v:.4f}", va="center", color=INK, fontsize=10, fontweight="bold" if best else "normal")
        yt.append(y); yl.append(name); y+=1
    y+=1.0
ax.set_yticks(yt); ax.set_yticklabels(yl, color=INK, fontsize=10.5)
ax.invert_yaxis()
ax.set_xlim(0,0.62); ax.tick_params(axis="x", colors=MUTED); ax.tick_params(axis="y", length=0)
ax.xaxis.grid(True, color=GRID, linewidth=0.8); ax.set_axisbelow(True)
for s in ax.spines.values(): s.set_visible(False)
ax.set_xlabel("Test loss  (L1 position + geodesic rotation, lower is better)", color=MUTED, fontsize=10)
fig.suptitle("Test loss: 0.3017 → 0.0237 (−92%) from data curation, a pretrained encoder and two-stage FiLM",
             color=INK, fontsize=12.5, fontweight="bold", x=0.02, ha="left", y=0.97)
fig.tight_layout(rect=(0.0,0,1,0.94))
fig.savefig("docs/assets/test_loss_progression.png", facecolor=BG)
print("saved")
