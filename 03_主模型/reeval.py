"""把已有 run 在新 test_snr（已按谱宽上限重生成）上重新评估，写成统一表。

只对存在 model.pt 的 run 做；没有的跳过并注明。
"""
import glob
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, "../01_仿真器")
sys.path.insert(0, "../03_主模型")
from train import CNN, MLP, TAU_MU, TAU_SD, C_SCALE  # noqa: E402

DATA = "../01_仿真器/data"
SNRS = [40, 30, 20, 10, 5]


def build(model_name):
    return CNN() if model_name != "mlp" else MLP()


def predict(model, X):
    model.eval()
    outs = []
    with torch.no_grad():
        for i in range(0, len(X), 256):
            xb = torch.from_numpy(X[i:i + 256].astype(np.float32)).unsqueeze(1)
            r, c = model(xb)
            outs.append((r[:, 0].numpy() * TAU_SD + TAU_MU,
                         np.abs(r[:, 1].numpy()) * C_SCALE,
                         c.argmax(1).numpy()))
    return [np.concatenate([o[k] for o in outs]) for k in range(3)]


def evaluate(model, X, tau, cabs, kind):
    pt, pc, pk = predict(model, X)
    return dict(tau_mae=float(np.abs(pt - tau).mean()),
                tau_r2=float(1 - ((pt - tau) ** 2).sum() / ((tau - tau.mean()) ** 2).sum()),
                cabs_mae=float(np.abs(pc - cabs).mean()),
                cabs_r2=float(1 - ((pc - cabs) ** 2).sum() / ((cabs - cabs.mean()) ** 2).sum()),
                acc=float((pk == kind).mean()))


def main():
    K = np.log(1000.0)
    rows = []
    d = np.load(f"{DATA}/test_snr.npz")
    dc = np.load(f"{DATA}/test_clean.npz")

    for run in sorted(glob.glob("runs/*")):
        mp = os.path.join(run, "model.pt")
        cf = os.path.join(run, "config.json")
        if not (os.path.exists(mp) and os.path.exists(cf)):
            continue
        cfg = json.load(open(cf, encoding="utf-8-sig"))
        model = build(cfg["model"])
        model.load_state_dict(torch.load(mp))
        no_log = bool(cfg.get("no_log", False))

        def prep(X):
            if no_log:
                return (np.exp(X.astype(np.float64) * K) - 1.0) / 999.0
            return X

        r40 = evaluate(model, prep(d["X"][d["snr"] == 40]), d["tau"][d["snr"] == 40],
                       d["Cabs"][d["snr"] == 40], d["kind"][d["snr"] == 40])
        rc = evaluate(model, prep(dc["X"]), dc["tau"], dc["Cabs"], dc["kind"])
        curve = {}
        for s in SNRS:
            m = d["snr"] == s
            curve[s] = evaluate(model, prep(d["X"][m]), d["tau"][m], d["Cabs"][m], d["kind"][m])["tau_mae"]
        rows.append(dict(run=os.path.basename(run), model=cfg["model"], lam=cfg["lambda_cls"],
                         tau40=r40["tau_mae"], cabs40=r40["cabs_mae"], acc40=r40["acc"],
                         tau_clean=rc["tau_mae"], acc_clean=rc["acc"],
                         **{f"snr{s}": curve[s] for s in SNRS}))

    import pandas as pd
    df = pd.DataFrame(rows)
    df.to_csv("reeval.csv", index=False, encoding="utf-8-sig")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()


