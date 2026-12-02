"""数据集预览：同一组参数在 5 档信噪比下的迹。

用于确认「噪声确实是按预期加进去的」，也是报告里说明了「E2 噪声实验」的直观依据。
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import rcParams

rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
rcParams["axes.unicode_minus"] = False

SNRS = [40, 30, 20, 10, 5]
KIND_NAME = {0: "单峰", 1: "双脉冲", 2: "前脉冲"}


def main():
    d = np.load("data/test_snr.npz")
    X, tau, C, kind, snr = d["X"], d["tau"], d["C"], d["kind"], d["snr"]

    # 每类挑一个参数组（该组在 5 档 SNR 下各出现一次）
    picks = []
    for k in (0, 1, 2):
        idx = np.where(kind == k)[0][0]
        params = (tau[idx], C[idx])
        rows = np.where((np.isclose(tau, params[0])) & (np.isclose(C, params[1])) & (kind == k))[0]
        rows = rows[np.argsort(snr[rows])]
        picks.append(rows)

    fig, axes = plt.subplots(3, 5, figsize=(13, 7.6))
    for r, rows in enumerate(picks):
        for c, i in enumerate(rows):
            ax = axes[r, c]
            ax.imshow(X[i].astype(np.float32).T, cmap="magma", origin="lower", aspect="auto",
                      extent=[-250, 250, -45, 45])
            ax.set_xticks([]); ax.set_yticks([])
            if r == 0:
                ax.set_title(f"SNR {snr[i]} dB", fontsize=10)
            if c == 0:
                ax.set_ylabel(f"{KIND_NAME[kind[i]]}\nτ={tau[i]:.0f} fs",
                              fontsize=9, rotation=90, labelpad=8)
    fig.suptitle("同一组脉冲参数，5 档信噪比下的 FROG 迹（横轴延迟，纵轴频率）", fontsize=11)
    plt.tight_layout()
    plt.savefig("dataset_preview.png", dpi=150)
    print("saved dataset_preview.png")


if __name__ == "__main__":
    main()

