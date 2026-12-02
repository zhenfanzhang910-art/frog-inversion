"""把 robustness.json 画成一张图：各类扰动下的 τ 误差。"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import rcParams

rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
rcParams["axes.unicode_minus"] = False

with open("robustness.json", encoding="utf-8") as f:
    r = json.load(f)

base = r["baseline"]["tau_mae"]

groups = [
    ("基线（40 dB）", "baseline", "#005DA2"),
    ("散斑 10%", "noise_speckle_10%", "#4F86B3"),
    ("散斑 30%", "noise_speckle_30%", "#4F86B3"),
    ("泊松 500 光子", "noise_poisson_500ph", "#4F86B3"),
    ("泊松 100 光子", "noise_poisson_100ph", "#4F86B3"),
    ("条纹 5%", "noise_stripes_5%", "#B03A2E"),
    ("延迟平移 3 px", "shift_delay_3px", "#8FA8BF"),
    ("延迟平移 10 px", "shift_delay_10px", "#8FA8BF"),
    ("频率平移 3 px", "shift_freq_3px", "#8FA8BF"),
    ("频率平移 10 px", "shift_freq_10px", "#8FA8BF"),
    ("缩放 0.95", "zoom_0.95", "#8FA8BF"),
    ("缩放 1.05", "zoom_1.05", "#8FA8BF"),
]

names = [g[0] for g in groups]
vals = [r[g[1]]["tau_mae"] for g in groups]
colors = [g[2] for g in groups]

fig, ax = plt.subplots(figsize=(10, 4))
bars = ax.bar(range(len(vals)), vals, color=colors)
ax.axhline(base, ls="--", color="gray", lw=1, label=f"基线 {base:.1f} fs")
ax.set_xticks(range(len(vals)))
ax.set_xticklabels(names, rotation=30, ha="right", fontsize=8)
ax.set_ylabel("τ 的 MAE (fs)")
ax.set_title("闭环验证：各类扰动下的误差（不重新训练）", fontsize=10)
for i, v in enumerate(vals):
    ax.text(i, v, f"{v:.1f}", ha="center", va="bottom", fontsize=8)
ax.legend(fontsize=8)
ax.grid(axis="y", alpha=0.25)
plt.tight_layout()
plt.savefig("fig7_robustness.png", dpi=160)
print("saved fig7_robustness.png")
