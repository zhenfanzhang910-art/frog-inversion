"""把一个 FROG 迹的"完整旅程"拍成图，输出到 ../results/figures/。

从物理脉冲 -> 迹 -> 网络输入 -> 逐层特征 -> Grad-CAM -> 输出 -> 重建，
每步一张图，供报告使用。
"""
import json
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))

import numpy as np
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import rcParams
from matplotlib.colors import LogNorm

sys.path.insert(0, os.path.join(_HERE, "..", "01_仿真器"))
sys.path.insert(0, _HERE)
import simulate as sim  # noqa: E402
from train import CNN, TAU_MU, TAU_SD, C_SCALE  # noqa: E402

rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
rcParams["axes.unicode_minus"] = False

OUT = os.path.join(_HERE, "..", "results", "figures")
os.makedirs(OUT, exist_ok=True)

RUN = sys.argv[1] if len(sys.argv) > 1 else os.path.join(_HERE, "runs", "2026-11-01_192052_cnn")

T = sim.time_grid()
TAU = sim.delay_grid()
F = None


def build(tau, C, kind=0, sep=0.0, amp=0.0, phase=0.0, snr=40):
    Efun = lambda x: sim.make_pulse(x, tau, C, kind, sep, amp, phase)
    I, f = sim.frog_trace(Efun, T, TAU)
    I = I / I.max()
    if snr is not None:
        I = sim.add_noise(I, snr, np.random.default_rng(0))
    return Efun(T), I, f


def to_linear_image(I):
    """把 (64, 61) 的线性迹插值成 64×64（与训练输入一致，不做 log）。"""
    n = 64
    f_dst = np.linspace(0, 1, n)
    f_src = np.linspace(0, 1, I.shape[1])
    out = np.empty((I.shape[0], n), dtype=np.float32)
    for i in range(I.shape[0]):
        out[i] = np.interp(f_dst, f_src, I[i])
    return out


def main():
    torch.manual_seed(0)
    model = CNN()
    model.load_state_dict(torch.load(os.path.join(RUN, "model.pt")))
    model.eval()

    # ---------------- 选定样本
    tau0, C0 = 60.0, 2.0
    E, I, f = build(tau0, C0)

    # ---------------- 图 1：物理量
    fig = plt.figure(figsize=(12, 3.4))
    ax1 = fig.add_subplot(1, 3, 1)
    inten = np.abs(E) ** 2
    ax1.plot(T, inten / inten.max(), color="#005DA2", lw=1.8, label="强度")
    ax1.set_xlim(-200, 200); ax1.set_xlabel("时间 (fs)"); ax1.set_ylabel("归一化强度")
    ax1.set_title("(a) 脉冲强度", fontsize=10)
    ax2 = ax1.twinx()
    ph = np.unwrap(np.angle(E)); ph -= ph[np.argmin(np.abs(T))]
    ph[inten < 0.02 * inten.max()] = np.nan
    ax2.plot(T, ph, color="#D95319", ls="--", lw=1.2)
    ax2.set_ylabel("相位 (rad)", color="#D95319")
    ax1.grid(alpha=0.25)

    ax3 = fig.add_subplot(1, 3, 2)
    S = np.abs(np.fft.fftshift(np.fft.fft(E))) ** 2
    ff = np.fft.fftshift(np.fft.fftfreq(len(T), d=T[1] - T[0])) * 1e3
    m = np.abs(ff) < 40
    ax3.plot(ff[m], S[m] / S[m].max(), color="#005DA2", lw=1.6)
    ax3.set_xlabel("频率 (THz)"); ax3.set_ylabel("归一化光谱")
    ax3.set_title("(b) 光谱", fontsize=10); ax3.grid(alpha=0.25)

    ax4 = fig.add_subplot(1, 3, 3)
    ax4.imshow(np.log1p(999 * I).T, origin="lower", aspect="auto", cmap="magma",
               extent=[TAU[0], TAU[-1], f[0], f[-1]])
    ax4.set_xlabel("延迟 τ (fs)"); ax4.set_ylabel("频率 (THz)")
    ax4.set_title("(c) FROG 迹", fontsize=10)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "01_物理量.png"), dpi=170)
    plt.close(fig)

    # ---------------- 图 2：网络看到的输入
    X = sim.to_image(I)                      # 仅用于展示的 log 版
    I64 = to_linear_image(I)                 # 模型实际输入：线性强度，64×64
    X_in = torch.from_numpy(I64[None, None].astype(np.float32))
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.2))
    im = axes[0].imshow(X_in[0, 0].numpy(), cmap="inferno", origin="lower",
                        extent=[TAU[0], TAU[-1], f[0], f[-1]], aspect="auto")
    axes[0].set_xlabel("延迟 τ (fs)"); axes[0].set_ylabel("频率 (THz)")
    axes[0].set_title("(a) 送入网络的 64×64 强度图", fontsize=10)
    plt.colorbar(im, ax=axes[0], fraction=0.046)
    axes[1].hist(X_in[0, 0].numpy().ravel(), bins=50, color="#005DA2", alpha=0.85)
    axes[1].set_yscale("log")
    axes[1].set_xlabel("像素值（峰值归一化）"); axes[1].set_ylabel("像素数")
    axes[1].set_title("(b) 像素值分布（动态范围约 10³）", fontsize=10)
    axes[1].grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "02_网络输入.png"), dpi=170)
    plt.close(fig)

    # ---------------- 逐层特征 + Grad-CAM
    feats = {}

    def hook(name):
        def fn(module, inp, out):
            feats[name] = out.detach()
        return fn

    model.features[0].register_forward_hook(hook("conv1"))
    model.features[4].register_forward_hook(hook("conv2"))
    model.features[8].register_forward_hook(hook("conv3"))

    X_in.requires_grad_(True)
    feats.clear()
    reg, logits = model(X_in)
    cls = int(logits.argmax(1))
    score = logits[0, cls]
    model.zero_grad()
    score.backward()

    # Grad-CAM（最后一层卷积）
    grad = model.features[8]._grad_cam_grad if hasattr(model.features[8], "_grad_cam_grad") else None
    # 手动取梯度：重新前向并保留计算图
    feats_grad = {}

    def hook_grad(name):
        def fn(module, gin, gout):
            feats_grad[name] = gout[0].detach()
        return fn

    h = model.features[8].register_full_backward_hook(hook_grad("conv3"))
    X2 = X_in.detach().clone().requires_grad_(True)
    feats.clear()
    reg2, logits2 = model(X2)
    model.zero_grad()
    logits2[0, cls].backward()
    h.remove()

    A = feats["conv3"][0].detach().numpy()          # (C, h, w)
    G = feats_grad["conv3"][0].numpy()              # (C, h, w)
    w = G.mean(axis=(1, 2))                          # (C,)
    cam = np.maximum((w[:, None, None] * A).sum(axis=0), 0)
    cam = cam / (cam.max() + 1e-9)

    def grid16(A, n=16, cols=4):
        idx = np.argsort(A.mean(axis=(1, 2)))[::-1][:n]
        rows = []
        for r in range(0, n, cols):
            row = []
            for k in idx[r:r + cols]:
                img = A[k]
                img = (img - img.min()) / (img.max() - img.min() + 1e-9)
                row.append(img)
            rows.append(np.concatenate(row, axis=1))
        return np.concatenate(rows, axis=0)

    fig, axes = plt.subplots(1, 4, figsize=(15, 3.8))
    for ax, name, title in [(axes[0], "conv1", "(a) 第 1 块：16 个通道（64×64）"),
                            (axes[1], "conv2", "(b) 第 2 块：16 个通道（32×32）"),
                            (axes[2], "conv3", "(c) 第 3 块：16 个通道（16×16）")]:
        A_ = feats[name][0].numpy()
        ax.imshow(grid16(A_), cmap="viridis", aspect="auto")
        ax.set_title(title, fontsize=9)
        ax.set_xticks([]); ax.set_yticks([])

    axes[3].imshow(np.log1p(999 * I).T, origin="lower", aspect="auto", cmap="gray",
                   extent=[TAU[0], TAU[-1], f[0], f[-1]])
    axes[3].imshow(np.kron(cam, np.ones((4, 4))), origin="lower", aspect="auto", cmap="jet",
                   alpha=0.5, extent=[TAU[0], TAU[-1], f[0], f[-1]])
    axes[3].set_title("(d) Grad-CAM：网络关注区域", fontsize=9)
    axes[3].set_xlabel("延迟 τ (fs)"); axes[3].set_ylabel("频率 (THz)")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "03_逐层特征与GradCAM.png"), dpi=170)
    plt.close(fig)

    # ---------------- 输出
    pt = float(reg[0, 0]) * TAU_SD + TAU_MU
    pc = abs(float(reg[0, 1])) * C_SCALE
    prob = torch.softmax(logits[0], 0).detach().numpy()

    fig = plt.figure(figsize=(12, 3.0))
    ax0 = fig.add_subplot(1, 4, 1)
    ax0.bar([0, 1], [tau0, pt], color=["#9AA5B1", "#005DA2"], width=0.55)
    ax0.set_xticks([0, 1]); ax0.set_xticklabels(["真值", "预测"])
    ax0.set_ylim(0, 80); ax0.set_ylabel("τ (fs)")
    for i, v in enumerate([tau0, pt]):
        ax0.text(i, v, f"{v:.1f}", ha="center", va="bottom", fontsize=9)
    ax0.set_title("(a) 脉宽输出", fontsize=10)

    ax1 = fig.add_subplot(1, 4, 2)
    ax1.bar([0, 1], [C0, pc], color=["#9AA5B1", "#005DA2"], width=0.55)
    ax1.set_xticks([0, 1]); ax1.set_xticklabels(["真值", "预测"])
    ax1.set_ylim(0, 3); ax1.set_ylabel("|C|")
    for i, v in enumerate([C0, pc]):
        ax1.text(i, v, f"{v:.2f}", ha="center", va="bottom", fontsize=9)
    ax1.set_title("(b) 啁啾幅值输出", fontsize=10)

    ax2 = fig.add_subplot(1, 4, 3)
    names = ["单峰", "双脉冲", "前脉冲"]
    bars = ax2.bar(names, prob, color="#005DA2")
    bars[0].set_color("#B03A2E")
    for i, v in enumerate(prob):
        ax2.text(i, v, f"{v:.3f}", ha="center", va="bottom", fontsize=9)
    ax2.set_ylim(0, 1.05)
    ax2.set_ylabel("概率")
    ax2.set_title("(c) 分类输出", fontsize=10)

    ax3 = fig.add_subplot(1, 4, 4)
    vec = model.head[2](model.pool(feats["conv3"])).detach().numpy().ravel()
    ax3.bar(np.arange(64), vec, color=np.where(vec > 0, "#005DA2", "#B03A2E"), width=0.9)
    ax3.set_xlabel("维度"); ax3.set_ylabel("激活值")
    ax3.set_title("(d) 池化后的 64 维特征", fontsize=10)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "04_网络输出.png"), dpi=170)
    plt.close(fig)

    # ---------------- 重建
    Ip, _ = sim.frog_trace(lambda x: sim.make_pulse(x, pt, pc, 0), T, TAU)
    Ip = Ip / Ip.max()
    Ip64 = to_linear_image(Ip)
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.2))
    for ax, img, title in [(axes[0], I, "(a) 输入的迹"),
                           (axes[1], Ip, "(b) 用预测参数重建的迹")]:
        ax.imshow(np.log1p(999 * img).T, origin="lower", aspect="auto", cmap="magma",
                  extent=[TAU[0], TAU[-1], f[0], f[-1]])
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("延迟 τ (fs)"); ax.set_ylabel("频率 (THz)")
    axes[2].imshow(np.abs(I64 - Ip64).T, origin="lower",
                   aspect="auto", cmap="RdBu_r", extent=[TAU[0], TAU[-1], f[0], f[-1]])
    axes[2].set_title("(c) 差异（归一化后）", fontsize=10)
    axes[2].set_xlabel("延迟 τ (fs)")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "05_参数重建对比.png"), dpi=170)
    plt.close(fig)

    summary = dict(run=RUN, tau_true=tau0, cabs_true=C0,
                   tau_pred=round(pt, 2), cabs_pred=round(pc, 2),
                   class_true=0, class_pred=cls,
                   probs=[round(float(p), 4) for p in prob],
                   feature_shape={k: list(v.shape) for k, v in feats.items()})
    with open(os.path.join(OUT, "case_summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()




