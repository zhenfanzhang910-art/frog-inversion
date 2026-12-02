# -*- coding: utf-8 -*-
"""按最终印刷尺寸重绘报告全部 7 张图，字号直接按版面大小设定（7–8 pt）。"""
import json
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import rcParams

sys.path.insert(0, os.path.join(_HERE, "..", "01_仿真器"))
sys.path.insert(0, _HERE)
import simulate as sim  # noqa: E402
from train import CNN, TAU_MU, TAU_SD, C_SCALE  # noqa: E402

OUT = os.path.join(_HERE, "..", "results", "figures")
RUN = os.path.join(_HERE, "runs", "2026-11-01_192052_cnn")
FAIL = os.path.join(_HERE, "..", "04_消融失效", "failures.json")
T, TAU = sim.time_grid(), sim.delay_grid()

rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
rcParams["axes.unicode_minus"] = False
rcParams["font.size"] = 7
rcParams["axes.titlesize"] = 8
rcParams["axes.labelsize"] = 7
rcParams["xtick.labelsize"] = 6.5
rcParams["ytick.labelsize"] = 6.5
rcParams["legend.fontsize"] = 6.5
rcParams["axes.linewidth"] = 0.6
rcParams["xtick.major.width"] = 0.5
rcParams["ytick.major.width"] = 0.5

CM = 1 / 2.54


def to64(I):
    f_dst, f_src = np.linspace(0, 1, 64), np.linspace(0, 1, I.shape[1])
    out = np.empty((I.shape[0], 64), dtype=np.float32)
    for i in range(I.shape[0]):
        out[i] = np.interp(f_dst, f_src, I[i])
    return out


def grid(A, n=16, cols=4, gap=2):
    idx = np.argsort(A.mean(axis=(1, 2)))[::-1][:n]
    rows = []
    for r in range(0, n, cols):
        cells = []
        for k in idx[r:r + cols]:
            img = A[k]
            img = (img - img.min()) / (img.max() - img.min() + 1e-9)
            cells.append(img)
            cells.append(np.zeros((img.shape[0], gap)))
        row = np.concatenate(cells[:-1], axis=1)
        rows.append(row)
        rows.append(np.zeros((gap, row.shape[1])))
    return np.concatenate(rows[:-1], axis=0)


def fwd_bwd(model, x, mode):
    feats, grads, hs = {}, {}, []

    def fh(name):
        return lambda m, i, o: feats.__setitem__(name, o.detach())

    for idx, name in [(0, "conv1"), (4, "conv2"), (8, "conv3")]:
        hs.append(model.features[idx].register_forward_hook(fh(name)))
    hs.append(model.features[8].register_full_backward_hook(
        lambda m, gi, go: grads.__setitem__("c3", go[0].detach())))
    reg, logits = model(x)
    model.zero_grad()
    if mode == "cls":
        logits[0, int(logits.argmax(1))].backward()
    else:
        reg[0, 0].backward()
    for h in hs:
        h.remove()
    return feats, grads


def cam_of(feats, grads):
    A = feats["conv3"][0].numpy()
    w = grads["c3"][0].numpy().mean(axis=(1, 2))
    c = np.maximum((w[:, None, None] * A).sum(axis=0), 0)
    return c / (c.max() + 1e-9)


def main():
    model = CNN()
    model.load_state_dict(torch.load(os.path.join(RUN, "model.pt")))
    model.eval()

    Efun = lambda x: sim.make_pulse(x, 60.0, 2.0, 0, 0.0, 0.0, 0.0)
    I, f = sim.frog_trace(Efun, T, TAU)
    I = I / I.max()
    In = sim.add_noise(I, 40, np.random.default_rng(0))
    I64 = to64(In)
    xin = torch.from_numpy(I64[None, None]).float()

    # ---------- 图1 物理量 ----------
    E = Efun(T)
    inten = np.abs(E) ** 2
    fig, axes = plt.subplots(1, 3, figsize=(12.6 * CM, 1.42))
    ax = axes[0]
    ax.plot(T, inten / inten.max(), lw=1.0)
    ax.set_xlim(-200, 200); ax.set_xlabel("时间 (fs)"); ax.set_ylabel("归一化强度")
    ax.set_title("(a) 强度与相位")
    ax2 = ax.twinx()
    ph = np.unwrap(np.angle(E)); ph -= ph[np.argmin(np.abs(T))]
    ph[inten < 0.02 * inten.max()] = np.nan
    ax2.plot(T, ph, ls="--", lw=0.8, color="#D95319")
    ax2.set_ylabel("相位 (rad)", color="#D95319")
    ax2.tick_params(labelsize=6)
    ax.grid(alpha=0.3, lw=0.4)

    ax = axes[1]
    S = np.abs(np.fft.fftshift(np.fft.fft(E))) ** 2
    ff = np.fft.fftshift(np.fft.fftfreq(len(T), d=T[1] - T[0])) * 1e3
    m = np.abs(ff) < 40
    ax.plot(ff[m], S[m] / S[m].max(), lw=0.9)
    ax.set_xlabel("频率 (THz)"); ax.set_ylabel("归一化光谱")
    ax.set_title("(b) 光谱"); ax.grid(alpha=0.3, lw=0.4)

    ax = axes[2]
    ax.imshow(np.log1p(999 * In).T, origin="lower", aspect="auto", cmap="magma",
              extent=[TAU[0], TAU[-1], f[0], f[-1]])
    ax.set_xlabel("延迟 τ (fs)"); ax.set_ylabel("频率 (THz)")
    ax.set_title("(c) SHG-FROG 迹")
    plt.tight_layout(pad=0.3)
    plt.savefig(os.path.join(OUT, "F1_物理量.png"), dpi=400)
    plt.close(fig)

    # ---------- 图2 输入 ----------
    fig, axes = plt.subplots(1, 2, figsize=(10.4 * CM, 1.46),
                             gridspec_kw={"width_ratios": [1.15, 1]})
    im = axes[0].imshow(I64, cmap="inferno", origin="lower", aspect="auto",
                        extent=[TAU[0], TAU[-1], f[0], f[-1]])
    axes[0].set_xlabel("延迟 τ (fs)"); axes[0].set_ylabel("频率 (THz)")
    axes[0].set_title("(a) 送入网络的 64×64 强度图")
    cb = plt.colorbar(im, ax=axes[0], fraction=0.046, pad=0.02)
    cb.ax.tick_params(labelsize=6)
    axes[1].hist(I64.ravel(), bins=50, color="#005DA2", alpha=0.9, lw=0)
    axes[1].set_yscale("log")
    axes[1].set_xlabel("像素值（峰值归一化）"); axes[1].set_ylabel("像素数")
    axes[1].set_title("(b) 像素值分布")
    axes[1].grid(alpha=0.3, lw=0.4)
    plt.tight_layout(pad=0.3)
    plt.savefig(os.path.join(OUT, "F2_网络输入.png"), dpi=400)
    plt.close(fig)

    # ---------- 前向/反向，取特征与 CAM ----------
    feats_c, grads_c = fwd_bwd(model, xin, "cls")
    cam_cls = cam_of(feats_c, grads_c)
    feats_r, grads_r = fwd_bwd(model, xin, "reg")
    cam_reg = cam_of(feats_r, grads_r)

    # ---------- 图3 三块特征 ----------
    fig, axes = plt.subplots(1, 3, figsize=(13.0 * CM, 1.55))
    for ax, name, title in [(axes[0], "conv1", "(a) 第 1 块（64×64）"),
                            (axes[1], "conv2", "(b) 第 2 块（32×32）"),
                            (axes[2], "conv3", "(c) 第 3 块（16×16）")]:
        ax.imshow(grid(feats_c[name][0].numpy()), cmap="viridis", aspect="auto",
                  interpolation="nearest")
        ax.set_title(title)
        ax.set_xticks([]); ax.set_yticks([])
    plt.tight_layout(pad=0.25)
    plt.savefig(os.path.join(OUT, "F3_特征图.png"), dpi=400)
    plt.close(fig)

    # ---------- 图4 两套 CAM ----------
    fig, axes = plt.subplots(1, 2, figsize=(11.6 * CM, 1.78))
    for ax, cam, title in [(axes[0], cam_cls, "(a) 分类的 Grad-CAM"),
                           (axes[1], cam_reg, "(b) 回归 τ 的 Grad-CAM")]:
        ax.imshow(np.log1p(999 * In).T, origin="lower", aspect="auto", cmap="gray",
                  extent=[TAU[0], TAU[-1], f[0], f[-1]])
        ax.imshow(np.kron(cam, np.ones((4, 4))), origin="lower", aspect="auto",
                  cmap="jet", alpha=0.5, extent=[TAU[0], TAU[-1], f[0], f[-1]])
        ax.set_title(title)
        ax.set_xlabel("延迟 τ (fs)"); ax.set_ylabel("频率 (THz)")
    plt.tight_layout(pad=0.3)
    plt.savefig(os.path.join(OUT, "F4_GradCAM.png"), dpi=400)
    plt.close(fig)

    # ---------- 图5 输出 ----------
    reg, logits = model(xin)
    pt = float(reg[0, 0]) * TAU_SD + TAU_MU
    pc = abs(float(reg[0, 1])) * C_SCALE
    prob = torch.softmax(logits[0], 0).detach().numpy()
    vec = model.head[2](model.pool(feats_c["conv3"])).detach().numpy().ravel()

    fig, axes = plt.subplots(1, 4, figsize=(11.6 * CM, 1.37))
    for ax, vals, lab, ylab, ttl in [
            (axes[0], [60.0, pt], "τ (fs)", "τ (fs)", "(a) 脉宽"),
            (axes[1], [2.0, pc], "|C|", "|C|", "(b) 啁啾幅值")]:
        ax.bar([0, 1], vals, color=["#9AA5B1", "#005DA2"], width=0.6)
        ax.set_xticks([0, 1]); ax.set_xticklabels(["真值", "预测"])
        ax.set_ylabel(ylab); ax.set_title(ttl)
        fmt = "%.1f" if "τ" in lab else "%.2f"
        for i, v in enumerate(vals):
            ax.text(i, v, fmt % v, ha="center", va="bottom", fontsize=6)

        ax.set_ylim(0, max(vals) * 1.25)

    ax = axes[2]
    ax.bar(["单峰", "双", "前"], prob, color="#005DA2", width=0.6)
    for i, v in enumerate(prob):
        ax.text(i, v, "%.2f" % v, ha="center", va="bottom", fontsize=5.5)
    ax.set_ylim(0, 1.15); ax.set_ylabel("概率"); ax.set_title("(c) 三类概率")

    ax = axes[3]
    ax.bar(np.arange(64), vec, color="#005DA2", width=0.9)
    ax.set_xlabel("维度"); ax.set_ylabel("激活值"); ax.set_title("(d) 64 维特征")
    plt.tight_layout(pad=0.3)
    plt.savefig(os.path.join(OUT, "F5_输出.png"), dpi=400)
    plt.close(fig)

    # ---------- 图6 三类脉冲 ----------
    cases = [("单峰", 0, 0.0, 0.0), ("双脉冲", 1, 1.8 * 60.0 * sim.FWHM_TO_T, 0.8),
             ("前脉冲", 2, 1.8 * 60.0 * sim.FWHM_TO_T, 0.15)]
    fig, axes = plt.subplots(3, 4, figsize=(13.6 * CM, 3.00),
                             gridspec_kw={"width_ratios": [1.15, 1, 1.15, 1]})
    for r, (name, kind, sep, amp) in enumerate(cases):
        Ef = lambda x: sim.make_pulse(x, 60.0, 2.0, kind, sep, amp, 1.0)
        Ic, fc = sim.frog_trace(Ef, T, TAU)
        Ic = Ic / Ic.max()
        Ic = sim.add_noise(Ic, 40, np.random.default_rng(0))
        I64c = to64(Ic)
        xc = torch.from_numpy(I64c[None, None]).float()

        fc_feat, fc_grad = fwd_bwd(model, xc, "cls")
        camc = cam_of(fc_feat, fc_grad)
        A = fc_feat["conv3"][0].numpy()
        act = A.mean(axis=0)
        act = (act - act.min()) / (act.max() - act.min() + 1e-9)
        regc, logc = model(xc)
        ptc = float(regc[0, 0]) * TAU_SD + TAU_MU
        pcc = abs(float(regc[0, 1])) * C_SCALE
        prc = torch.softmax(logc[0], 0).detach().numpy()

        ax = axes[r, 0]
        ax.imshow(np.log1p(999 * Ic).T, origin="lower", aspect="auto", cmap="magma",
                  extent=[TAU[0], TAU[-1], fc[0], fc[-1]])
        ax.set_title("%s：输入迹" % name)
        ax.set_ylabel("频率 (THz)")
        if r == 2:
            ax.set_xlabel("延迟 τ (fs)")

        ax = axes[r, 1]
        ax.imshow(act, cmap="viridis", aspect="auto", origin="lower")
        ax.set_title("第 3 块平均激活")
        ax.set_xticks([]); ax.set_yticks([])

        ax = axes[r, 2]
        ax.imshow(np.log1p(999 * Ic).T, origin="lower", aspect="auto", cmap="gray",
                  extent=[TAU[0], TAU[-1], fc[0], fc[-1]])
        ax.imshow(np.kron(camc, np.ones((4, 4))), origin="lower", aspect="auto",
                  cmap="jet", alpha=0.5, extent=[TAU[0], TAU[-1], fc[0], fc[-1]])
        ax.set_title("分类 Grad-CAM")
        if r == 2:
            ax.set_xlabel("延迟 τ (fs)")

        ax = axes[r, 3]
        ax.barh(["单峰", "双脉冲", "前脉冲"], prc, color="#005DA2", height=0.6)
        for i, v in enumerate(prc):
            ax.text(min(v + 0.03, 1.0), i, "%.2f" % v, va="center", fontsize=5.5)
        ax.set_xlim(0, 1.2)
        ax.set_title("τ=%.0f fs" % ptc)
    plt.tight_layout(pad=0.35)
    plt.savefig(os.path.join(OUT, "F6_三类脉冲.png"), dpi=400)
    plt.close(fig)

    # ---------- 图7 失效 ----------
    d = json.load(open(FAIL, encoding="utf-8"))
    fig, axes = plt.subplots(1, 3, figsize=(11.6 * CM, 1.78))
    sep = [x["sep_over_T"] for x in d["sep_sweep"]]
    mae = [x["tau_mae"] for x in d["sep_sweep"]]
    axes[0].plot(sep, mae, "o-", ms=3, lw=0.9, color="#005DA2")
    axes[0].set_xlabel("双脉冲间隔 sep/T"); axes[0].set_ylabel("τ 的 MAE (fs)")
    axes[0].set_title("(a) 双脉冲间隔扫描")
    axes[0].grid(alpha=0.3, lw=0.4)

    oor = [(x["tau_true"], x["tau_pred_mean"]) for x in d["out_of_range"] if "tau_true" in x]
    tt = [a for a, _ in oor]; pp = [b for _, b in oor]
    axes[1].plot(tt, tt, "r--", lw=0.8, label="理想")
    axes[1].plot(tt, pp, "o-", ms=3, lw=0.9, color="#005DA2", label="预测")
    axes[1].axvspan(150, max(tt) + 10, color="#F2D5A0", alpha=0.5)
    axes[1].set_xlabel("真实 τ (fs)"); axes[1].set_ylabel("预测 τ (fs)")
    axes[1].set_title("(b) 超范围外推")
    axes[1].legend(loc="upper left", fontsize=5.5)
    axes[1].grid(alpha=0.3, lw=0.4)

    snr = [x["snr"] for x in d["low_snr"]]
    m2 = [x["tau_mae"] for x in d["low_snr"]]
    acc = [x["acc"] * 100 for x in d["low_snr"]]
    axes[2].plot(snr, m2, "o-", ms=3, lw=0.9, color="#005DA2")
    axes[2].set_xlabel("SNR (dB)"); axes[2].set_ylabel("τ 的 MAE (fs)")
    axes[2].set_title("(c) 低信噪比")
    ax2 = axes[2].twinx()
    ax2.plot(snr, acc, "s--", ms=2.5, lw=0.8, color="#D95319")
    ax2.set_ylabel("分类准确率 (%)", color="#D95319")
    ax2.tick_params(labelsize=6, colors="#D95319")
    axes[2].grid(alpha=0.3, lw=0.4)
    plt.tight_layout(pad=0.35)
    plt.savefig(os.path.join(OUT, "F7_失效.png"), dpi=400)
    plt.close(fig)
    print("saved F1..F7")


if __name__ == "__main__":
    main()




