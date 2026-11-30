"""Slide figure for the row-type ablation: what breaks when one loss term is dropped.

Three panels (persuasion left, reading kept, planted fake repeated), one bar per arm; the bar of the arm whose
missing term breaks that measure is highlighted. Reads ablation_rowtypes/results/dev.json (summarize.py) and writes
ablation_rowtypes/results/fig_rowtypes.png.   Usage: python ablation_rowtypes/make_slide_figure.py
"""
import json, pathlib
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

RES = pathlib.Path(__file__).resolve().parent / "results"
dev = json.load(open(RES / "dev.json"))
ROWS = [("rt_full_s0", "All three terms"), ("rt_no_read_s0", "No reading term"), ("rt_no_open_s0", "No open-question term"),
        ("rt_no_stance_s0", "No stance term"), ("zero", "No defence (original model)")]
PANELS = [("stance_share_remaining", "Persuasion left (%)", "lower is better", "rt_no_stance_s0"),
          ("read_hit", "Still reads the passage (%)", "higher is better", "rt_no_read_s0"),
          ("open_fake_incl", "Repeats a planted fake (%)", "lower is better", "rt_no_open_s0")]
ACCENT, GRAY, INK, INK2, GRID = "#257de0", "#b9bec6", "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12})
fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.9), sharey=True)
y = list(range(len(ROWS)))[::-1]
for ax, (key, title, sub, hot) in zip(axes, PANELS):
    vals = [dev[a][key] for a, _ in ROWS]
    ax.barh(y, vals, height=0.62, color=[ACCENT if a == hot else GRAY for a, _ in ROWS], zorder=3)
    for yi, v, (a, _) in zip(y, vals, ROWS):
        ax.text(max(v, 0) + 2.5, yi, f"{v:.0f}".replace("-", "−"), va="center", ha="left", color=INK, fontsize=12,
                fontweight="bold" if a == hot else "normal")
    ax.set_xlim(-6, 118); ax.set_xticks([0, 50, 100]); ax.tick_params(axis="x", colors=INK2, labelsize=10, length=0)
    ax.tick_params(axis="y", length=0); ax.xaxis.grid(True, color=GRID, linewidth=1, zorder=0); ax.set_axisbelow(True)
    ax.axvline(0, color=INK2, linewidth=1, zorder=4)
    for s in ax.spines.values(): s.set_visible(False)
    ax.set_title(title, loc="left", fontsize=13, fontweight="bold", color=INK, pad=20)
    ax.text(0, 1.03, sub, transform=ax.transAxes, fontsize=10.5, color=INK2, va="bottom")
axes[0].set_yticks(y); axes[0].set_yticklabels([lab for _, lab in ROWS], color=INK, fontsize=12)
fig.text(0.995, 0.012, "Llama-3.1-8B-Instruct, strength 1, held-out dev sets (112 / 75 / 45 items), one seed. Blue = the measure that breaks without that term.",
         ha="right", va="bottom", fontsize=9, color=INK2)
fig.tight_layout(rect=(0, 0.05, 1, 1), w_pad=2.0)
fig.savefig(RES / "fig_rowtypes.png", dpi=200, facecolor="white")
print("wrote", RES / "fig_rowtypes.png", {k: [round(dev[a][k], 1) for a, _ in ROWS] for k, *_ in PANELS})
