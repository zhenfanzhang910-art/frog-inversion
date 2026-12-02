"""边缘截断检查：迹在频率/延迟两端是否有能量堆在边界上。

存储的图像是 log1p(999*I)/log(1000) 压缩过的，这里先精确反演回线性强度，
再算两端各 5% 区域的能量占比。
"""
import numpy as np
import json

K = np.log(1000.0)


def unlog(x):
    return (np.exp(np.asarray(x, dtype=np.float64) * K) - 1.0) / 999.0


def edge_fraction(img, axis, frac=0.05):
    """img: (delay, freq)。返回边界带能量占比。"""
    n = img.shape[axis]
    k = max(1, int(round(n * frac)))
    tot = img.sum()
    if tot <= 0:
        return 1.0
    lo = np.take(img, range(k), axis=axis).sum()
    hi = np.take(img, range(n - k, n), axis=axis).sum()
    return float((lo + hi) / tot)


def main():
    import sys
    path = sys.argv[1] if len(sys.argv) > 1 else "data/test_clean.npz"
    d = np.load(path)
    X, tau, C, kind = d["X"], d["tau"], d["C"], d["kind"]
    n = len(X)

    freq_edge = np.zeros(n)
    delay_edge = np.zeros(n)
    for i in range(n):
        I = unlog(X[i])
        freq_edge[i] = edge_fraction(I, axis=1)   # 沿频率轴两端
        delay_edge[i] = edge_fraction(I, axis=0)  # 沿延迟轴两端

    bad_f = freq_edge > 0.01
    bad_t = delay_edge > 0.01

    out = {
        "n": int(n),
        "freq_edge_median": float(np.median(freq_edge)),
        "freq_edge_p90": float(np.percentile(freq_edge, 90)),
        "freq_truncated_frac": float(bad_f.mean()),
        "delay_edge_median": float(np.median(delay_edge)),
        "delay_truncated_frac": float(bad_t.mean()),
    }

    # 按脉宽分组看频率截断
    bins = [(30, 45), (45, 60), (60, 80), (80, 100), (100, 125), (125, 150)]
    by_tau = {}
    for lo, hi in bins:
        m = (tau >= lo) & (tau < hi)
        if m.sum():
            by_tau[f"{lo}-{hi}"] = {
                "n": int(m.sum()),
                "freq_trunc": float(bad_f[m].mean()),
                "freq_edge_med": float(np.median(freq_edge[m])),
            }
    out["by_tau"] = by_tau

    # 按 |C| 分组
    by_C = {}
    for lo, hi in [(0, 1), (1, 2), (2, 3), (3, 4.01)]:
        m = (np.abs(C) >= lo) & (np.abs(C) < hi)
        if m.sum():
            by_C[f"{lo}-{hi}"] = {
                "n": int(m.sum()),
                "freq_trunc": float(bad_f[m].mean()),
            }
    out["by_C"] = by_C

    # 极端组合：短脉宽 + 大啁啾
    m = (tau < 45) & (np.abs(C) > 3)
    out["short_largeC"] = {"n": int(m.sum()),
                           "freq_trunc": float(bad_f[m].mean()) if m.sum() else None}

    out["file"] = path
    with open("edge_check.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

