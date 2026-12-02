"""终极闭环验证：OOD 噪声、平移/缩放、推理耗时、TorchScript、可复现性。

用法：python robustness.py --run ../03_主模型/runs/2026-10-30_223946_cnn
（默认用去 log 压缩的主模型）
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np
import torch
from scipy import ndimage

sys.path.insert(0, "../01_仿真器")
sys.path.insert(0, "../03_主模型")
import simulate as sim  # noqa: E402
from train import CNN, TAU_MU, TAU_SD, C_SCALE  # noqa: E402

DATA = "../01_仿真器/data"
K = np.log(1000.0)


def unlog(x):
    return (np.exp(np.asarray(x, np.float64) * K) - 1.0) / 999.0


def predict(model, X):
    model.eval()
    outs = []
    with torch.no_grad():
        for i in range(0, len(X), 256):
            xb = torch.from_numpy(np.asarray(X[i:i + 256], np.float32)).unsqueeze(1)
            r, c = model(xb)
            outs.append((r[:, 0].numpy() * TAU_SD + TAU_MU,
                         np.abs(r[:, 1].numpy()) * C_SCALE,
                         c.argmax(1).numpy()))
    return [np.concatenate([o[k] for o in outs]) for k in range(3)]


def metrics(pt, pc, pk, yt, yc, yk, mask=None):
    if mask is not None:
        pt, pc, pk, yt, yc, yk = pt[mask], pc[mask], pk[mask], yt[mask], yc[mask], yk[mask]
    return dict(tau_mae=float(np.abs(pt - yt).mean()),
                cabs_mae=float(np.abs(pc - yc).mean()),
                acc=float((pk == yk).mean()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=None)
    args = ap.parse_args()
    run = args.run or max(glob.glob("../03_主模型/runs/*_cnn"), key=os.path.getmtime)
    model = CNN()
    model.load_state_dict(torch.load(os.path.join(run, "model.pt")))
    model.eval()
    print("run:", run)

    d = np.load(f"{DATA}/test_snr.npz")
    m40 = d["snr"] == 40
    X = unlog(d["X"][m40]).astype(np.float32)      # 线性强度，峰值≈1
    yt, yc, yk = d["tau"][m40], d["Cabs"][m40], d["kind"][m40]
    rng = np.random.default_rng(7)

    out = {"run": run, "n": int(len(X))}

    # ---------- 基线
    pt, pc, pk = predict(model, X)
    out["baseline"] = metrics(pt, pc, pk, yt, yc, yk)

    # ---------- 1) 非高斯噪声
    def speckle(img, amp=0.3, sigma=1.5):
        n = rng.normal(0, 1, img.shape)
        n = ndimage.gaussian_filter(n, sigma=(sigma, sigma))
        n /= (np.abs(n).max() + 1e-9)
        return np.clip(img * (1 + amp * n), 0, None)

    def stripes(img, amp=0.05, period=8):
        yy = np.arange(img.shape[1])[None, :]
        pattern = amp * np.sin(2 * np.pi * yy / period)
        return np.clip(img + pattern, 0, None)

    def poisson_low(img, photons=500):
        return np.clip(rng.poisson(np.clip(img, 0, None) * photons) / photons, 0, None)

    for name, fn in [("speckle_30%", lambda x: speckle(x, 0.3)),
                     ("speckle_10%", lambda x: speckle(x, 0.1)),
                     ("stripes_5%", lambda x: stripes(x, 0.05)),
                     ("poisson_500ph", lambda x: poisson_low(x, 500)),
                     ("poisson_100ph", lambda x: poisson_low(x, 100))]:
        Xn = np.stack([fn(x) for x in X])
        pt, pc, pk = predict(model, Xn)
        out[f"noise_{name}"] = metrics(pt, pc, pk, yt, yc, yk)

    # ---------- 3) 平移 / 缩放
    for shift in [3, 5, 10]:
        for axis, aname in [(0, "delay"), (1, "freq")]:
            vec = (shift, 0) if axis == 0 else (0, shift)
            Xs = np.stack([ndimage.shift(x, shift=vec, order=1, mode="nearest") for x in X])
            pt, pc, pk = predict(model, Xs)
            out[f"shift_{aname}_{shift}px"] = metrics(pt, pc, pk, yt, yc, yk)
    for zoom in [0.95, 1.05]:
        Xi = []
        for x in X:
            z = ndimage.zoom(x, zoom, order=1)
            h, w = z.shape
            if zoom >= 1:
                z = z[(h - 64) // 2:(h - 64) // 2 + 64, (w - 64) // 2:(w - 64) // 2 + 64]
            else:
                ph, pw = (64 - h) // 2, (64 - w) // 2
                z = np.pad(z, ((ph, 64 - h - ph), (pw, 64 - w - pw)), mode="constant")
            Xi.append(z)
        Xi = np.stack(Xi)
        pt, pc, pk = predict(model, Xi)
        out[f"zoom_{zoom}"] = metrics(pt, pc, pk, yt, yc, yk)

    # ---------- 4) 推理耗时 + TorchScript
    xb = torch.from_numpy(X[:512].astype(np.float32)).unsqueeze(1)
    with torch.no_grad():
        for _ in range(3):
            model(xb)
        t0 = time.perf_counter()
        for _ in range(10):
            model(xb)
        dt = (time.perf_counter() - t0) / 10
    out["infer_ms_per_sample"] = round(dt / 512 * 1000, 3)

    try:
        traced = torch.jit.trace(model, xb[:1])
        torch.jit.save(traced, "model_traced.pt")
        with torch.no_grad():
            a = model(xb[:16])
            b = traced(xb[:16])
        out["torchscript"] = dict(ok=True,
                                  max_abs_diff=float((a[0] - b[0]).abs().max()))
    except Exception as e:  # noqa: BLE001
        out["torchscript"] = dict(ok=False, error=str(e)[:200])

    print(json.dumps(out, ensure_ascii=False, indent=2))
    with open("robustness.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()

