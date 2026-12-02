"""出最终的主结果图与噪声曲线（统一在新 test_snr 上）。"""
import json
import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import rcParams
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error

sys.path.insert(0, "../02_基线")
import features  # noqa: E402

rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
rcParams["axes.unicode_minus"] = False

DATA = "../01_仿真器/data"
SNRS = [40, 30, 20, 10, 5]


def lr_metrics():
    tr = np.load(f"{DATA}/train.npz")
    te = np.load(f"{DATA}/test_snr.npz")
    m = tr["snr"] >= 30
    Ftr = features.extract(tr["X"][m])
    Fte = features.extract(te["X"][te["snr"] == 40])
    out = {}
    for name, y in [("tau", tr["tau"][m]), ("cabs", tr["Cabs"][m])]:
        sc = StandardScaler().fit(Ftr)
        reg = Ridge(alpha=1.0).fit(sc.transform(Ftr), y)
        pred = reg.predict(sc.transform(Fte))
        out[name] = float(mean_absolute_error(te["tau" if name == "tau" else "Cabs"][te["snr"] == 40], pred))
    # 分类
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score
    sc = StandardScaler().fit(Ftr)
    clf = LogisticRegression(max_iter=2000).fit(sc.transform(Ftr), tr["kind"][m])
    acc = accuracy_score(te["kind"][te["snr"] == 40], clf.predict(sc.transform(Fte)))
    out["acc"] = float(acc)
    return out


def main():
    base = lr_metrics()
    print("LR @40dB:", base)

    KEEP = {"2026-11-01_192052_cnn": "CNN\n(主模型)",
            "2026-10-30_222105_cnn": "CNN\n(log 对照)",
            "2026-10-31_201604_mlp": "MLP"}
    df = pd.read_csv("reeval.csv")
    df = df[df["run"].isin(KEEP)].copy()
    df["label"] = df["run"].map(KEEP)
    ORDER = ["2026-10-31_201604_mlp", "2026-10-30_222105_cnn", "2026-11-01_192052_cnn"]
    df["ord"] = df["run"].apply(lambda r: ORDER.index(r) if r in ORDER else 99)
    df = df.sort_values("ord")

    rows = [dict(label="线性回归", tau=base["tau"], cabs=base["cabs"], acc=base["acc"])]
    for _, r in df.iterrows():
        acc = r["acc40"] if r["lam"] > 0 else np.nan   # 单任务模型没训练分类头
        rows.append(dict(label=r["label"], tau=r["tau40"], cabs=r["cabs40"], acc=acc))
    tab = pd.DataFrame(rows)
    tab.to_csv("e1_final.csv", index=False, encoding="utf-8-sig")
    print(tab.to_string(index=False))

    fig, axes = plt.subplots(1, 3, figsize=(9, 3.3))
    for ax, col, title, unit in [(axes[0], "tau", "τ 的 MAE（40 dB）", "fs"),
                                 (axes[1], "cabs", "|C| 的 MAE（40 dB）", ""),
                                 (axes[2], "acc", "类型分类准确率（40 dB）", "")]:
        vals = tab[col].values.astype(float)
        if col == "acc":
            vals = vals * 100
            vals = np.where(np.isnan(vals), 0, vals)
        colors = ["#9AA5B1"] + ["#005DA2"] * (len(vals) - 1)
        if len(vals) == 4:
            colors[1] = "#7FA8C9"
            colors[2] = "#4F86B3"
        ax.bar(range(len(vals)), vals, color=colors)
        ax.set_xticks(range(len(vals)))
        ax.set_xticklabels(tab["label"], fontsize=9)
        ax.set_title(title, fontsize=11)
        ax.set_ylabel(unit, fontsize=10)
        for i, v in enumerate(vals):
            if v > 0:
                ax.text(i, v, f"{v + 1e-9:.1f}" if col == "acc" else f"{v:.2f}",
                        ha="center", va="bottom", fontsize=9)
        ax.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    plt.savefig("fig4_main_results.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(4.6, 3.3))
    for _, r in df.iterrows():
        ys = [r[f"snr{s}"] for s in SNRS]
        ax.plot(SNRS, ys, marker="o", label=r["label"].replace("\n", " "))
    ax.axhline(base["tau"], ls="--", color="gray", label="线性回归 @40 dB")
    ax.set_xlabel("SNR (dB)")
    ax.set_ylabel("τ 的 MAE (fs)")
    ax.set_title("噪声鲁棒性")
    ax.invert_xaxis()
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig("fig5_noise_curve.png", dpi=160)
    print("saved fig4 / fig5")


if __name__ == "__main__":
    main()



