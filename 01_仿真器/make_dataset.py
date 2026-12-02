"""批量生成数据集。

产出（data/ 下）：
    train.npz       16000 条，SNR 在 5/10/20/30/40 dB 中随机
    val.npz          2000 条，同上
    test_clean.npz   2000 条，无噪声（E1 用）
    test_snr.npz    10000 条，同一批参数 × 5 档 SNR（E2 用）

每个 npz 含：X (N,64,64) float16, tau, C, kind, snr
"""
import json
import time
import os
import numpy as np

import simulate as sim

SEED = 42
SNRS = [40, 30, 20, 10, 5]


def make_split(n, rng, with_noise=True, snr_choices=None):
    X = np.zeros((n, sim.CFG["n_delay"], sim.CFG["n_delay"]), dtype=np.float16)
    tau = np.zeros(n, dtype=np.float32)
    C = np.zeros(n, dtype=np.float32)
    kind = np.zeros(n, dtype=np.int8)
    snr = np.zeros(n, dtype=np.int16)
    t0 = time.time()
    for i in range(n):
        if with_noise:
            kw = dict(snr_db=float(rng.choice(snr_choices or SNRS)), noise=True)
        else:
            kw = dict(noise=False)
        img, tau_i, C_i, kind_i, snr_i = sim.sample(sim.CFG, rng, **kw)
        X[i] = img.astype(np.float16)
        tau[i], C[i], kind[i] = tau_i, C_i, kind_i
        snr[i] = int(snr_i)
        if (i + 1) % 2000 == 0:
            print(f"  {i+1}/{n}  {time.time()-t0:.0f}s", flush=True)
    return dict(X=X, tau=tau, C=C, Cabs=np.abs(C), kind=kind, snr=snr)


def make_test_snr(n, rng):
    """同一批参数，每个参数生成 5 档噪声，用于噪声曲线。"""
    params = []
    for _ in range(n):
        tau = float(np.exp(rng.uniform(np.log(sim.CFG["tau_min"]), np.log(sim.CFG["tau_max"]))))
        C = float(rng.uniform(-sim.CFG["c_max"], sim.CFG["c_max"]))
        kind = int(rng.integers(0, 3))
        params.append((tau, C, kind))
    M = n * len(SNRS)
    X = np.zeros((M, 64, 64), dtype=np.float16)
    tau_a = np.zeros(M, dtype=np.float32)
    C_a = np.zeros(M, dtype=np.float32)
    kind_a = np.zeros(M, dtype=np.int8)
    snr_a = np.zeros(M, dtype=np.int16)
    k = 0
    for (tau, C, kind) in params:
        for s in SNRS:
            img, *_ = sim.sample(sim.CFG, rng, tau=tau, C=C, kind=kind, snr_db=float(s))
            X[k] = img.astype(np.float16)
            tau_a[k], C_a[k], kind_a[k], snr_a[k] = tau, C, kind, s
            k += 1
    return dict(X=X, tau=tau_a, C=C_a, Cabs=np.abs(C_a), kind=kind_a, snr=snr_a)


def stats(d):
    X = d["X"].astype(np.float32)
    return dict(
        n=int(len(X)),
        tau_min=float(d["tau"].min()), tau_median=float(np.median(d["tau"])), tau_max=float(d["tau"].max()),
        C_min=float(d["C"].min()), C_median=float(np.median(d["C"])), C_max=float(d["C"].max()),
        Cabs_max=float(d["Cabs"].max()),
        classes={int(k): int((d["kind"] == k).sum()) for k in np.unique(d["kind"])},
        snr={int(s): int((d["snr"] == s).sum()) for s in np.unique(d["snr"])},
        image_mean=float(X.mean()), image_std=float(X.std()),
        image_min=float(X.min()), image_max=float(X.max()),
    )


def main():
    os.makedirs("data", exist_ok=True)
    rng = np.random.default_rng(SEED)
    out = {}

    for name, n, noisy, snrs in [("train", 16000, True, None),
                                 ("val", 2000, True, None),
                                 ("test_clean", 2000, False, None)]:
        print(f"[{name}] generating {n} ...", flush=True)
        t0 = time.time()
        d = make_split(n, rng, with_noise=noisy, snr_choices=snrs)
        np.savez_compressed(f"data/{name}.npz", **d)
        out[name] = stats(d)
        out[name]["seconds"] = round(time.time() - t0, 1)
        print(f"[{name}] done in {out[name]['seconds']}s", flush=True)

    print("[test_snr] 2000 params x 5 SNRs ...", flush=True)
    t0 = time.time()
    d = make_test_snr(2000, rng)
    np.savez_compressed("data/test_snr.npz", **d)
    out["test_snr"] = stats(d)
    out["test_snr"]["seconds"] = round(time.time() - t0, 1)
    print(f"[test_snr] done in {out['test_snr']['seconds']}s", flush=True)

    with open("dataset_stats.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(json.dumps({k: v["n"] for k, v in out.items()}, ensure_ascii=False))


if __name__ == "__main__":
    main()


