"""环境自检：验证 PyTorch 在 CPU 上能训练。

任务刻意做成真实项目的迷你版——给一张 16x16 的光斑图，回归它的宽度 sigma。
如果这个能跑通、loss 能下去，说明「图像 -> 参数」这条链路在本机是通的。

运行：D:\anaconda\python.exe smoke_test.py
产物：loss_smoke.png、smoke_result.json
"""
import json
import os
import time
import platform

# 本机 MATLAB 的 libiomp5md.dll 在 PATH 上，会和 torch 自带的 OpenMP 冲突，
# 触发 "OMP: Error #15"。在导入 numpy / torch 之前设这个标志即可共存。
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import torch
import torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

torch.manual_seed(0)
np.random.seed(0)

N, S = 3000, 16
yy, xx = np.mgrid[0:S, 0:S].astype(np.float32)
gx = xx - (S - 1) / 2
gy = yy - (S - 1) / 2


def make(n):
    sigma = np.random.uniform(1.5, 5.0, n).astype(np.float32)
    x0 = np.random.uniform(-2, 2, n).astype(np.float32)
    y0 = np.random.uniform(-2, 2, n).astype(np.float32)
    dx = gx[None] - x0[:, None, None]
    dy = gy[None] - y0[:, None, None]
    img = np.exp(-(dx ** 2 + dy ** 2) / (2 * sigma[:, None, None] ** 2))
    img += np.random.normal(0, 0.02, img.shape)
    img = np.clip(img, 0, None)
    img /= img.max(axis=(1, 2), keepdims=True) + 1e-8
    return (torch.from_numpy(img[:, None]).float(),
            torch.from_numpy(sigma).float())


class TinyNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        )
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
            nn.Linear(32, 32), nn.ReLU(), nn.Linear(32, 1),
        )

    def forward(self, x):
        return self.head(self.features(x)).squeeze(-1)


def main():
    xtr, ytr = make(N)
    xva, yva = make(300)

    model = TinyNet()
    opt = torch.optim.Adam(model.parameters(), lr=2e-3)
    loss_fn = nn.MSELoss()

    hist = {"train": [], "val": []}
    t0 = time.time()
    for epoch in range(1, 21):
        model.train()
        perm = torch.randperm(N)
        tot = 0.0
        for i in range(0, N, 64):
            idx = perm[i:i + 64]
            opt.zero_grad()
            loss = loss_fn(model(xtr[idx]), ytr[idx])
            loss.backward()
            opt.step()
            tot += loss.item() * len(idx)
        model.eval()
        with torch.no_grad():
            val = loss_fn(model(xva), yva).item()
            mae = (model(xva) - yva).abs().mean().item()
        hist["train"].append(tot / N)
        hist["val"].append(val)
        print(f"epoch {epoch:2d}  train {tot/N:8.4f}  val {val:8.4f}  MAE {mae:6.3f}")
    train_time = time.time() - t0

    model.eval()
    with torch.no_grad():
        pred = model(xva).numpy()
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    axes[0].plot(hist["train"], label="train")
    axes[0].plot(hist["val"], label="val")
    axes[0].set_xlabel("epoch")
    axes[0].set_ylabel("MSE loss")
    axes[0].set_title("loss goes down = environment works")
    axes[0].legend()
    axes[1].scatter(yva.numpy(), pred, s=6, alpha=0.5)
    lim = [1.5, 5.0]
    axes[1].plot(lim, lim, "r--", lw=1)
    axes[1].set_xlabel("true sigma (px)")
    axes[1].set_ylabel("predicted sigma (px)")
    axes[1].set_title("prediction vs truth")
    plt.tight_layout()
    plt.savefig("loss_smoke.png", dpi=150)
    plt.close(fig)

    result = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "device": "cpu",
        "samples": N,
        "epochs": 20,
        "val_mse": hist["val"][-1],
        "val_mae_sigma_px": float(np.abs(pred - yva.numpy()).mean()),
        "train_seconds": round(train_time, 1),
        "threads": torch.get_num_threads(),
    }
    with open("smoke_result.json", "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
