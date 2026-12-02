"""把逐层特征拆成两张图：浅层（块 1–2）与深层（块 3 + Grad-CAM），放大后可读。"""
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
from train import CNN, TAU_MU, TAU_SD  # noqa: E402

rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
rcParams["axes.unicode_minus"] = False

OUT = os.path.join(_HERE, "..", "results", "figures")
RUN = os.path.join(_HERE, "runs", "2026-11-01_192052_cnn")
T, TAU = sim.time_grid(), sim.delay_grid()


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
        rows.append(np.concatenate(cells[:-1], axis=1))
        rows.append(np.zeros((gap, rows[-1].shape[1])))
    return np.concatenate(rows[:-1], axis=0)


def main():
    model = CNN()
    model.load_state_dict(torch.load(os.path.join(RUN, "model.pt")))
    model.eval()

    Efun = lambda x: sim.make_pulse(x, 60.0, 2.0, 0, 0.0, 0.0, 0.0)
    I, f = sim.frog_trace(Efun, T, TAU)
    I = I / I.max()
    I = sim.add_noise(I, 40, np.random.default_rng(0))
    I64 = to64(I)

    feats = {}
    for i, name in [(0, "conv1"), (4, "conv2"), (8, "conv3")]:
        model.features[i].register_forward_hook(
            lambda m, inp, out, n=name: feats.__setitem__(n, out.detach()))

    grads = {}
    hk = model.features[8].register_full_backward_hook(
        lambda m, gin, gout: grads.__setitem__("c3", gout[0].detach()))

    x = torch.from_numpy(I64[None, None]).float()
    reg, logits = model(x)
    cls = int(logits.argmax(1))
    model.zero_grad()
    logits[0, cls].backward()
    hk.remove()

    A = feats["conv3"][0].numpy()
    G = grads["c3"][0].numpy()
    w = G.mean(axis=(1, 2))
    cam = np.maximum((w[:, None, None] * A).sum(axis=0), 0)
    cam = cam / (cam.max() + 1e-9)

    # 第二套 Grad-CAM：对回归头输出的 τ 求梯度（与上面按类别求梯度的分类 CAM 对照）
    def cam_for(target):
        cache = {}
        h1 = model.features[8].register_forward_hook(
            lambda m, i, o: cache.__setitem__("a", o.detach()))
        h2 = model.features[8].register_full_backward_hook(
            lambda m, gi, go: cache.__setitem__("g", go[0].detach()))
        r2, l2 = model(x)
        model.zero_grad()
        target(r2, l2).backward()
        h1.remove()
        h2.remove()
        w2 = cache["g"][0].mean(axis=(1, 2))
        c = np.maximum((w2[:, None, None] * cache["a"][0].numpy()).sum(axis=0), 0)
        return c / (c.max() + 1e-9)

    cam_tau = cam_for(lambda r2, l2: r2[0, 0])

    pt = float(reg[0, 0]) * TAU_SD + TAU_MU
    print("pred tau", pt, "class", cls)

    # 图 3a：浅层
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.6))
    for ax, name, title in [(axes[0], "conv1", "(a) 第 1 个卷积块：16 个通道（64×64）"),
                            (axes[1], "conv2", "(b) 第 2 个卷积块：16 个通道（32×32）")]:
        ax.imshow(grid(feats[name][0].numpy()), cmap="viridis", aspect="auto")
        ax.set_title(title, fontsize=11)
        ax.set_xticks([]); ax.set_yticks([])
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "03a_浅层特征.png"), dpi=170, bbox_inches="tight")
    plt.close(fig)

    # 图 4：深层通道 + 两套 Grad-CAM（分类 / 回归 τ）
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8),
                             gridspec_kw={"width_ratios": [1.3, 1.0, 1.0]})
    axes[0].imshow(grid(feats["conv3"][0].numpy()), cmap="viridis", aspect="auto")
    axes[0].set_title("(a) 第 3 个卷积块：16 个通道（16×16）", fontsize=10)
    axes[0].set_xticks([]); axes[0].set_yticks([])

    for ax, c, title in [(axes[1], cam, "(b) 分类的 Grad-CAM"),
                         (axes[2], cam_tau, "(c) 回归 τ 的 Grad-CAM")]:
        ax.imshow(np.log1p(999 * I).T, origin="lower", aspect="auto", cmap="gray",
                  extent=[TAU[0], TAU[-1], f[0], f[-1]])
        ax.imshow(np.kron(c, np.ones((4, 4))), origin="lower", aspect="auto", cmap="jet", alpha=0.5,
                  extent=[TAU[0], TAU[-1], f[0], f[-1]])
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("延迟 τ (fs)")
    axes[1].set_ylabel("频率 (THz)")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "03b_深层特征与GradCAM.png"), dpi=170, bbox_inches="tight")
    plt.close(fig)
    print("saved 03b（分类 / 回归 两套 Grad-CAM）")


if __name__ == "__main__":
    main()

