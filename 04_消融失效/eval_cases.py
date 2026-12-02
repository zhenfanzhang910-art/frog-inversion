"""E4 失效分析：用已训练好的模型，在受控条件下造样本，看它在哪里崩。

三组：
  1) 双脉冲间隔扫描（sep/T = 0.5 … 5）
  2) 超范围参数（τ = 180/200/250 fs；|C| = 5/6）
  3) 极低信噪比（0 / -5 / -10 dB）
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import rcParams

sys.path.insert(0, "../01_仿真器")
sys.path.insert(0, "../03_主模型")
import simulate as sim  # noqa: E402

from train import CNN, TAU_MU, TAU_SD, C_SCALE  # noqa: E402

rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
rcParams["axes.unicode_minus"] = False
# 这份图在报告里只占 14.6 cm 宽，原始字号缩到纸上不足 5 pt，故整体放大
rcParams.update({
    "font.size": 9.5,
    "axes.titlesize": 10,
    "axes.labelsize": 9.5,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 8.5,
})

T = sim.time_grid()
TAU = sim.delay_grid()

# 由调用方根据 config.json 设置：模型若在"无 log"图像上训练，输入必须先反演 log 压缩
NO_LOG = False
_LOG_K = np.log(1000.0)


def _denorm_log(img):
    """把 sim.to_image 的 log 压缩反演回线性（与 train.load(no_log=True) 一致）。"""
    return ((np.exp(img * _LOG_K) - 1.0) / 999.0).astype(np.float32)


def make_image(tau, C, kind=0, sep=0.0, amp=0.0, phase=0.0, snr_db=40):
    Efun = lambda x: sim.make_pulse(x, tau, C, kind, sep, amp, phase)
    I, _ = sim.frog_trace(Efun, T, TAU)
    I = I / I.max()
    if snr_db is not None:
        I = sim.add_noise(I, snr_db, np.random.default_rng(0))
    img = sim.to_image(I)
    return _denorm_log(img) if NO_LOG else img


def predict(model, imgs):
    x = torch.from_numpy(np.stack(imgs).astype(np.float32)).unsqueeze(1)
    with torch.no_grad():
        r, c = model(x)
    return (r[:, 0].numpy() * TAU_SD + TAU_MU,
            np.abs(r[:, 1].numpy()) * C_SCALE,
            c.argmax(1).numpy())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=r"../03_主模型/runs/2026-10-30_223946_cnn",
                    help="模型目录（须含 model.pt）。必须显式指定：runs/ 里还有草稿模型")
    ap.add_argument("--out", default="failures.json", help="结果 JSON 路径")
    ap.add_argument("--fig", default="fig6_failures.png", help="图路径")
    args = ap.parse_args()

    run = args.model
    if not os.path.exists(os.path.join(run, "model.pt")):
        sys.exit(f"找不到 {run}/model.pt")
    global NO_LOG
    with open(os.path.join(run, "config.json"), encoding="utf-8-sig") as f:
        cfg = json.load(f)
    NO_LOG = bool(cfg.get("no_log", False))
    print(f"model: {run}  (no_log={NO_LOG})")

    model = CNN()
    model.load_state_dict(torch.load(os.path.join(run, "model.pt")))
    model.eval()

    out = {"model": run, "no_log": NO_LOG}
    rng = np.random.default_rng(1)

    # ---------------- 1) 双脉冲间隔扫描
    t0, c0 = 60.0, 0.0
    seps = [0.5, 1.0, 1.5, 2.0, 3.0, 5.0]
    rows = []
    for s in seps:
        imgs = []
        for _ in range(40):
            imgs.append(make_image(t0, c0, kind=1, sep=s * t0 * sim.FWHM_TO_T,
                                   amp=0.8, phase=float(rng.uniform(0, 2 * np.pi))))
        pt, pc, pk = predict(model, imgs)
        rows.append(dict(sep_over_T=s,
                         tau_mae=float(np.abs(pt - t0).mean()),
                         tau_bias=float((pt - t0).mean()),
                         pred_class1_frac=float((pk == 1).mean())))
    out["sep_sweep"] = rows

    # ---------------- 2) 超范围参数
    oor = []
    for tau in [60, 120, 180, 200, 250]:
        imgs = [make_image(tau, 0.0) for _ in range(20)]
        pt, pc, pk = predict(model, imgs)
        oor.append(dict(tau_true=tau, tau_pred_mean=float(pt.mean()),
                        tau_pred_std=float(pt.std()), cabs_pred=float(pc.mean())))
    for c in [0, 3, 4, 5, 6]:
        imgs = [make_image(100.0, c) for _ in range(20)]
        pt, pc, pk = predict(model, imgs)
        oor.append(dict(c_true=c, c_pred_mean=float(pc.mean()), c_pred_std=float(pc.std())))
    out["out_of_range"] = oor

    # ---------------- 3) 极低信噪比
    low = []
    for snr in [40, 10, 5, 0, -5, -10]:
        imgs, taus, kinds = [], [], []
        for _ in range(60):
            tau = float(np.exp(rng.uniform(np.log(30), np.log(150))))
            kind = int(rng.integers(0, 3))
            sep = (1.8 * tau * sim.FWHM_TO_T) if kind else 0.0
            amp = 0.7 if kind == 1 else (0.15 if kind == 2 else 0.0)
            imgs.append(make_image(tau, 0.0, kind=kind, sep=sep, amp=amp,
                                   phase=float(rng.uniform(0, 2 * np.pi)), snr_db=snr))
            taus.append(tau)
            kinds.append(kind)
        pt, pc, pk = predict(model, imgs)
        low.append(dict(snr=snr, tau_mae=float(np.abs(pt - np.array(taus)).mean()),
                        acc=float((pk == np.array(kinds)).mean())))
    out["low_snr"] = low

    print(json.dumps(out, ensure_ascii=False, indent=2))
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    # ---------------- 图
    fig, axes = plt.subplots(1, 3, figsize=(6.2, 2.25))

    ax = axes[0]
    xs = list(range(len(rows)))
    ax.plot(xs, [r["tau_mae"] for r in rows], "o-")
    ax.set_xticks(xs)
    ax.set_xticklabels([f"{r['sep_over_T']:g}" for r in rows], fontsize=8.5)
    ax.set_xlabel("双脉冲间隔 sep / T")
    ax.set_ylabel("τ 的 MAE (fs)")
    ax.set_title("（a）双脉冲间隔扫描")
    ax.grid(alpha=0.3)

    ax = axes[1]
    ts = [r["tau_true"] for r in oor if "tau_true" in r]
    ps = [r["tau_pred_mean"] for r in oor if "tau_true" in r]
    ax.plot(ts, ps, "o-", label="预测")
    ax.plot([30, 260], [30, 260], "r--", lw=1, label="理想")
    ax.axvspan(150, 260, color="orange", alpha=0.15, label="先验外")
    ax.set_xlabel("真实 τ (fs)")
    ax.set_ylabel("预测 τ (fs)")
    ax.set_title("（b）超范围外推")
    ax.legend(fontsize=8.5, loc="upper left")
    ax.grid(alpha=0.3)

    ax = axes[2]
    ax.plot([r["snr"] for r in low], [r["tau_mae"] for r in low], "o-", label="τ MAE")
    ax2 = ax.twinx()
    ax2.plot([r["snr"] for r in low], [r["acc"] * 100 for r in low], "s--", color="orange", label="准确率")
    ax.set_xlabel("SNR (dB)")
    ax.set_ylabel("τ MAE (fs)")
    ax2.set_ylabel("分类准确率 (%)", color="orange")
    ax.set_title("（c）极低信噪比")
    ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(args.fig, dpi=200)
    print("saved", args.fig)


if __name__ == "__main__":
    main()


