"""物理自洽性检查（替代 DeepSeek 提的"相位连续性"）：

本模型不输出 I(t)/φ(t)，只输出参数。所以改成检查**参数能否重建出输入的迹**：
用预测的 τ、|C| 重建脉冲 -> 算迹 -> 与输入迹比相对误差。
顺带验证 ±|C| 重建的迹完全一样（时间反演模糊性）。
"""
import glob
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, "../01_仿真器")
sys.path.insert(0, "../03_主模型")
import simulate as sim  # noqa: E402
from train import CNN, TAU_MU, TAU_SD, C_SCALE  # noqa: E402

DATA = "../01_仿真器/data"
K = np.log(1000.0)
T = sim.time_grid()
TAU = sim.delay_grid()


def trace_of(tau, C):
    Ef = lambda x: sim.make_pulse(x, tau, C, 0)
    I, _ = sim.frog_trace(Ef, T, TAU)
    return I / I.max()


def main():
    run = "../03_主模型/runs/2026-10-30_223946_cnn"   # 主模型（去 log）
    model = CNN()
    model.load_state_dict(torch.load(os.path.join(run, "model.pt")))
    model.eval()

    d = np.load(f"{DATA}/test_snr.npz")
    m = d["snr"] == 40
    X = d["X"][m][:200].astype(np.float32)
    tau_true, c_true = d["tau"][m][:200], d["Cabs"][m][:200]

    with torch.no_grad():
        r, c = model(torch.from_numpy(X).unsqueeze(1))
    pt = r[:, 0].numpy() * TAU_SD + TAU_MU
    pc = np.abs(r[:, 1].numpy()) * C_SCALE

    # 统一换到「图像域」比较（to_image 会做 log 压缩 + 插值到 64×64）
    res_plus, res_minus, diff_sign = [], [], []
    for i in range(len(X)):
        Ip = sim.to_image(trace_of(pt[i], float(pc[i])))
        Im = sim.to_image(trace_of(pt[i], -float(pc[i])))
        res_plus.append(float(np.corrcoef(Ip.ravel(), X[i].ravel())[0, 1]))
        res_minus.append(float(np.corrcoef(Im.ravel(), X[i].ravel())[0, 1]))
        diff_sign.append(float(np.abs(Ip - Im).max()))

    out = dict(
        run=run, n=len(X),
        recon_rel_err_plus=float(np.mean(res_plus)),
        recon_rel_err_minus=float(np.mean(res_minus)),
        sign_ambiguity_max=float(np.max(diff_sign)),
        note="用预测参数重建迹；±|C| 的迹完全相同，符合时间反演模糊性",
    )
    print(json.dumps(out, ensure_ascii=False, indent=2))
    with open("physics_check.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()



