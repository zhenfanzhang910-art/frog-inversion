"""三张不同类型的迹，同一网络：迹 / 高层激活 / Grad-CAM / 输出。"""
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

rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
rcParams["axes.unicode_minus"] = False

OUT = os.path.join(_HERE, "..", "results", "figures")
RUN = os.path.join(_HERE, "runs", "2026-11-01_192052_cnn")
T, TAU = sim.time_grid(), sim.delay_grid()

CASES = [
    ("单峰", 0, 0.0, 0.0),
    ("双脉冲", 1, 1.8 * 60.0 * sim.FWHM_TO_T, 0.8),
    ("前脉冲", 2, 1.8 * 60.0 * sim.FWHM_TO_T, 0.15),
]


def to64(I):
    f_dst, f_src = np.linspace(0, 1, 64), np.linspace(0, 1, I.shape[1])
    out = np.empty((I.shape[0], 64), dtype=np.float32)
    for i in range(I.shape[0]):
        out[i] = np.interp(f_dst, f_src, I[i])
    return out


def main():
    model = CNN()
    model.load_state_dict(torch.load(os.path.join(RUN, "model.pt")))
    model.eval()

    fig, axes = plt.subplots(3, 4, figsize=(14, 8.4))
    for r, (name, kind, sep, amp) in enumerate(CASES):
        Efun = lambda x: sim.make_pulse(x, 60.0, 2.0, kind, sep, amp, 1.0)
        I, f = sim.frog_trace(Efun, T, TAU)
        I = I / I.max()
        I = sim.add_noise(I, 40, np.random.default_rng(0))
        I64 = to64(I)

        feats = {}
        grads = {}
        model.features[8].register_forward_hook(
            lambda m, i, o: feats.__setitem__("c3", o.detach()))
        hb = model.features[8].register_full_backward_hook(
            lambda m, gi, go: grads.__setitem__("c3", go[0].detach()))

        x = torch.from_numpy(I64[None, None]).float()
        reg, logits = model(x)
        cls = int(logits.argmax(1))
        model.zero_grad()
        logits[0, cls].backward()
        hb.remove()

        A = feats["c3"][0].numpy()
        act = A.mean(axis=0)
        act = (act - act.min()) / (act.max() - act.min() + 1e-9)

        # 分类 Grad-CAM：按类别梯度给最后一层卷积的通道加权（与图 4(b) 同一方法）
        w = grads["c3"][0].mean(axis=(1, 2))
        cam = np.maximum((w[:, None, None] * A).sum(axis=0), 0)
        cam = cam / (cam.max() + 1e-9)

        pt = float(reg[0, 0]) * TAU_SD + TAU_MU
        pc = abs(float(reg[0, 1])) * C_SCALE
        prob = torch.softmax(logits[0], 0).detach().numpy()

        ax = axes[r, 0]
        ax.imshow(np.log1p(999 * I).T, origin="lower", aspect="auto", cmap="magma",
                  extent=[TAU[0], TAU[-1], f[0], f[-1]])
        ax.set_title(f"{name}：输入迹", fontsize=10)
        ax.set_ylabel("频率 (THz)")
        if r == 2:
            ax.set_xlabel("延迟 τ (fs)")

        ax = axes[r, 1]
        ax.imshow(act, cmap="viridis", aspect="auto", origin="lower")
        ax.set_title("第 3 块平均激活（16×16）", fontsize=10)
        ax.set_xticks([]); ax.set_yticks([])

        ax = axes[r, 2]
        ax.imshow(np.log1p(999 * I).T, origin="lower", aspect="auto", cmap="gray",
                  extent=[TAU[0], TAU[-1], f[0], f[-1]])
        ax.imshow(cam, origin="lower", aspect="auto", cmap="jet", alpha=0.45,
                  extent=[TAU[0], TAU[-1], f[0], f[-1]])
        ax.set_title("分类 Grad-CAM（网络看哪里）", fontsize=10)
        ax.set_xlabel("延迟 τ (fs)" if r == 2 else "")

        ax = axes[r, 3]
        bars = ax.barh(["单峰", "双脉冲", "前脉冲"], prob, color="#005DA2")
        for i, v in enumerate(prob):
            ax.text(v, i, f" {v:.2f}", va="center", fontsize=8)
        ax.set_xlim(0, 1.15)
        ax.set_title(f"输出：τ={pt:.0f} fs, |C|={pc:.1f}", fontsize=10)

    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "06_三类脉冲对比.png"), dpi=160)
    print("saved 06_三类脉冲对比.png")


if __name__ == "__main__":
    main()
