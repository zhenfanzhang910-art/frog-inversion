# -*- coding: utf-8 -*-
"""按批注重做两张图：
  图3 = 块1 / 块2 / 块3 各 16 通道，一行三张
  图4 = 分类 Grad-CAM / 回归 τ 的 Grad-CAM，一行两张
"""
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
from train import CNN  # noqa: E402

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
        row = np.concatenate(cells[:-1], axis=1)
        rows.append(row)
        rows.append(np.zeros((gap, row.shape[1])))
    return np.concatenate(rows[:-1], axis=0)


def forward_backward(model, x, mode):
    """跑一次前向+反向，返回 (各层特征, conv3 梯度)。mode: 'cls' 或 'reg'。"""
    feats, grads, handles = {}, {}, []

    def fhook(name):
        return lambda m, i, o: feats.__setitem__(name, o.detach())

    for idx, name in [(0, "conv1"), (4, "conv2"), (8, "conv3")]:
        handles.append(model.features[idx].register_forward_hook(fhook(name)))
    handles.append(model.features[8].register_full_backward_hook(
        lambda m, gi, go: grads.__setitem__("c3", go[0].detach())))

    reg, logits = model(x)
    model.zero_grad()
    if mode == "cls":
        logits[0, int(logits.argmax(1))].backward()
    else:
        reg[0, 0].backward()
    for h in handles:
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
    I = sim.add_noise(I, 40, np.random.default_rng(0))
    I64 = to64(I)
    x = torch.from_numpy(I64[None, None]).float()

    feats_c, grads_c = forward_backward(model, x, "cls")
    cam_cls = cam_of(feats_c, grads_c)
    feats_r, grads_r = forward_backward(model, x, "reg")
    cam_reg = cam_of(feats_r, grads_r)

    # ================= 图 3：三个块 =================
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2))
    for ax, name, title in [(axes[0], "conv1", "(a) 第 1 个卷积块（64×64）"),
                            (axes[1], "conv2", "(b) 第 2 个卷积块（32×32）"),
                            (axes[2], "conv3", "(c) 第 3 个卷积块（16×16）")]:
        ax.imshow(grid(feats_c[name][0].numpy()), cmap="viridis", aspect="auto",
                  interpolation="nearest")
        ax.set_title(title, fontsize=11)
        ax.set_xticks([])
        ax.set_yticks([])
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "03_特征图.png"), dpi=180, bbox_inches="tight")
    plt.close(fig)

    # ================= 图 4：两套 Grad-CAM =================
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.2))
    for ax, cam, title in [(axes[0], cam_cls, "(a) 分类的 Grad-CAM"),
                           (axes[1], cam_reg, "(b) 回归 τ 的 Grad-CAM")]:
        ax.imshow(np.log1p(999 * I).T, origin="lower", aspect="auto", cmap="gray",
                  extent=[TAU[0], TAU[-1], f[0], f[-1]])
        ax.imshow(np.kron(cam, np.ones((4, 4))), origin="lower", aspect="auto",
                  cmap="jet", alpha=0.5, extent=[TAU[0], TAU[-1], f[0], f[-1]])
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("延迟 τ (fs)")
        ax.set_ylabel("频率 (THz)")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "04_GradCAM.png"), dpi=180, bbox_inches="tight")
    plt.close(fig)
    print("saved 03_特征图.png / 04_GradCAM.png")


if __name__ == "__main__":
    main()
