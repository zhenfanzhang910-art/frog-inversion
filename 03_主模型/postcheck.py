"""训练后的独立体检：混淆矩阵、输出越界、截断样本误差。

需要 model.pt（train.py 现在会保存）。
"""
import glob
import json
import os

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import rcParams

from train import CNN, DATA, TAU_MU, TAU_SD, C_SCALE

rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
rcParams["axes.unicode_minus"] = False

import sys
sys.path.insert(0, "../01_仿真器")
import simulate as sim  # noqa: E402


def latest_run():
    dirs = [d for d in glob.glob("runs/*") if os.path.exists(os.path.join(d, "model.pt"))]
    return max(dirs, key=os.path.getmtime)


def predict(model, X):
    model.eval()
    outs_t, outs_c, outs_k = [], [], []
    with torch.no_grad():
        for i in range(0, len(X), 256):
            xb = torch.from_numpy(X[i:i + 256].astype(np.float32)).unsqueeze(1)
            r, c = model(xb)
            outs_t.append(r[:, 0].numpy() * TAU_SD + TAU_MU)
            outs_c.append(r[:, 1].numpy() * C_SCALE)
            outs_k.append(c.argmax(1).numpy())
    return np.concatenate(outs_t), np.concatenate(outs_c), np.concatenate(outs_k)


def confusion(y, p, n=3):
    m = np.zeros((n, n), dtype=int)
    for a, b in zip(y, p):
        m[a, b] += 1
    return m


def main():
    run = latest_run()
    print("run:", run)
    model = CNN()
    model.load_state_dict(torch.load(os.path.join(run, "model.pt")))
    model.eval()

    out = {"run": run}

    # ---------- 40 dB
    d = np.load(f"{DATA}/test_snr.npz")
    m40 = d["snr"] == 40
    X, tau, cabs, kind, snr = d["X"][m40], d["tau"][m40], d["Cabs"][m40], d["kind"][m40], d["snr"][m40]
    pt, pc, pk = predict(model, X)

    cm = confusion(kind.astype(int), pk)
    f1 = []
    for k in range(3):
        tp = cm[k, k]
        prec = tp / max(cm[:, k].sum(), 1)
        rec = tp / max(cm[k, :].sum(), 1)
        f1.append(2 * prec * rec / max(prec + rec, 1e-9))
    out["confusion_40db"] = cm.tolist()
    out["f1_40db"] = [round(float(x), 3) for x in f1]
    out["acc_40db"] = float((pk == kind).mean())

    # ---------- 输出越界
    out["tau_range_40db"] = [round(float(pt.min()), 1), round(float(pt.max()), 1)]
    out["cabs_range_40db"] = [round(float(np.abs(pc).min()), 2), round(float(np.abs(pc).max()), 2)]
    out["tau_out_of_prior_40db"] = float(((pt < 30) | (pt > 150)).mean())
    out["cabs_out_of_prior_40db"] = float((np.abs(pc) > 4).mean())

    # ---------- 截断样本 vs 正常样本
    lost = np.array([sim.lost_energy_fraction(t, c) for t, c in zip(tau, cabs)])
    # Cabs 是幅值，符号不影响 lost（公式里是 C²）
    q = np.quantile(lost, [0.5, 0.9])
    groups = {
        "低截断（<中位数）": lost <= q[0],
        "中": (lost > q[0]) & (lost <= q[1]),
        "高截断（>90%分位）": lost > q[1],
    }
    out["truncation_groups"] = {}
    for name, m in groups.items():
        out["truncation_groups"][name] = dict(
            n=int(m.sum()),
            lost_mean=round(float(lost[m].mean() * 100), 2),
            tau_mae=round(float(np.abs(pt[m] - tau[m]).mean()), 2),
            acc=round(float((pk[m] == kind[m]).mean()), 3),
        )

    # ---------- 分布内子集（lost < 5%）
    inp = lost < 0.05
    out["in_prior"] = dict(
        n=int(inp.sum()), frac=round(float(inp.mean()), 3),
        tau_mae=round(float(np.abs(pt[inp] - tau[inp]).mean()), 2),
        cabs_mae=round(float(np.abs(np.abs(pc[inp]) - cabs[inp]).mean()), 2),
        acc=round(float((pk[inp] == kind[inp]).mean()), 3),
    )
    oop = ~inp
    out["out_of_prior"] = dict(
        n=int(oop.sum()), frac=round(float(oop.mean()), 3),
        tau_mae=round(float(np.abs(pt[oop] - tau[oop]).mean()), 2),
        acc=round(float((pk[oop] == kind[oop]).mean()), 3),
    )

    # ---------- 输出限幅的效果
    pt_c = np.clip(pt, 30.0, 150.0)
    pc_c = np.clip(np.abs(pc), 0.0, 4.0)
    out["clamp_effect"] = dict(
        tau_mae_raw=round(float(np.abs(pt - tau).mean()), 2),
        tau_mae_clamped=round(float(np.abs(pt_c - tau).mean()), 2),
        cabs_mae_raw=round(float(np.abs(np.abs(pc) - cabs).mean()), 2),
        cabs_mae_clamped=round(float(np.abs(pc_c - cabs).mean()), 2),
    )

    # ---------- 干净输入（分布外）
    dc = np.load(f"{DATA}/test_clean.npz")
    ptc, pcc, pkc = predict(model, dc["X"])
    out["clean_tau_mae"] = round(float(np.abs(ptc - dc["tau"]).mean()), 2)
    out["clean_acc"] = round(float((pkc == dc["kind"]).mean()), 3)

    print(json.dumps(out, ensure_ascii=False, indent=2))
    with open("postcheck.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    # 混淆矩阵图
    fig, ax = plt.subplots(figsize=(4.2, 3.8))
    im = ax.imshow(cm, cmap="Blues")
    names = ["单峰", "双脉冲", "前脉冲"]
    ax.set_xticks(range(3)); ax.set_xticklabels(names)
    ax.set_yticks(range(3)); ax.set_yticklabels(names)
    ax.set_xlabel("预测"); ax.set_ylabel("真实")
    for i in range(3):
        for j in range(3):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=9)
    ax.set_title("混淆矩阵（40 dB）", fontsize=10)
    plt.tight_layout()
    plt.savefig("confusion_40db.png", dpi=160)
    print("saved confusion_40db.png")


if __name__ == "__main__":
    main()


