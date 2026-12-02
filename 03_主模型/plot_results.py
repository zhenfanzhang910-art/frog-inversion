"""汇总 run，出 E1 对比表与 E2 噪声曲线。

口径说明：E1 用 **40 dB**（高信噪比）而不是完全无噪声的图像。
原因：无噪声图像的背景统计与含噪数据差异极大（均值 0.18 vs 0.35），
对只在含噪数据上训练过的模型是分布外输入，会额外引入 BN 偏移——这不是模型能力问题。
"""
import glob
import json
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import rcParams

rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
rcParams["axes.unicode_minus"] = False

SNRS = [40, 30, 20, 10, 5]
LABEL = {
    "2026-10-30_161646_mlp": "MLP\n(仅回归)",
    "2026-10-30_160011_cnn": "CNN\n(仅回归)",
    "2026-10-30_154324_cnn": "CNN\n+分类头",
    "2026-10-30_154203_cnn": "CNN 30ep\n+分类头",
}
BASE = dict(tau=25.07, cabs=1.00, acc=41.6)


def main():
    rows = []
    for d in sorted(glob.glob("runs/*")):
        mf, cf = os.path.join(d, "test_metrics.json"), os.path.join(d, "config.json")
        if not (os.path.exists(mf) and os.path.exists(cf)):
            continue
        m, c = json.load(open(mf, encoding="utf-8")), json.load(open(cf, encoding="utf-8"))
        rows.append(dict(run=os.path.basename(d), model=c["model"], params=c["params"],
                         snr_min=c["snr_min"], lam=c["lambda_cls"],
                         tau=m["snr40_tau_mae"], cabs=m["snr40_cabs_mae"], acc=m["snr40_acc"],
                         tau_clean=m["clean_tau_mae"],
                         tau5=m["snr5_tau_mae"], acc5=m["snr5_acc"],
                         train_s=m["train_seconds"], infer_ms=m["infer_ms_per_sample"]))
    df = pd.DataFrame(rows)
    df.to_csv("e1_compare.csv", index=False, encoding="utf-8-sig")
    print(df.to_string(index=False))

    pick = ["2026-10-30_161646_mlp", "2026-10-30_160011_cnn", "2026-10-30_154324_cnn"]
    sub = df[df["run"].isin(pick)].copy()
    order = [pick.index(r) for r in sub["run"]]
    sub = sub.iloc[np.argsort(order)]

    names = ["线性回归"] + [LABEL[r] for r in sub["run"]]
    tau = [BASE["tau"]] + list(sub["tau"])
    cabs = [BASE["cabs"]] + list(sub["cabs"])
    acc = [BASE["acc"]] + list(sub["acc"] * 100)

    fig, axes = plt.subplots(1, 3, figsize=(11.5, 4.2))
    for ax, vals, title, unit in [
        (axes[0], tau, "τ 的 MAE（40 dB，越小越好）", "fs"),
        (axes[1], cabs, "|C| 的 MAE（40 dB）", ""),
        (axes[2], acc, "类型分类准确率（40 dB）", "%"),
    ]:
        colors = ["#9AA5B1"] + ["#005DA2"] * (len(vals) - 1)
        ax.bar(range(len(vals)), vals, color=colors)
        ax.set_xticks(range(len(vals)))
        ax.set_xticklabels(names, fontsize=8)
        ax.set_title(title, fontsize=9.5)
        ax.set_ylabel(unit)
        for i, v in enumerate(vals):
            ax.text(i, v, f"{v:.1f}" if unit == "%" else f"{v:.2f}",
                    ha="center", va="bottom", fontsize=8)
        ax.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    plt.savefig("fig4_main_results.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.6, 3.8))
    for _, r in sub.iterrows():
        m = json.load(open(os.path.join("runs", r["run"], "test_metrics.json"), encoding="utf-8"))
        ys = [m[f"snr{s}_tau_mae"] for s in SNRS]
        ax.plot(SNRS, ys, marker="o", label=LABEL[r["run"]].replace("\n", " "))
    ax.axhline(BASE["tau"], ls="--", color="gray", label="线性回归 @40 dB")
    ax.set_xlabel("SNR (dB)")
    ax.set_ylabel("τ 的 MAE (fs)")
    ax.set_title("噪声鲁棒性（E2）")
    ax.invert_xaxis()
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig("fig5_noise_curve.png", dpi=160)
    plt.close(fig)
    print("saved fig4 / fig5")


if __name__ == "__main__":
    main()
