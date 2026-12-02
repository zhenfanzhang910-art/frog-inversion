"""从迹图里提取 8 个矩特征（不训练任何参数）。

图像是 log 压缩过的：x = log1p(999·I)/log(1000)，这里先精确反演回线性强度，
再算物理矩——否则 log 会把"重心""宽度"全算歪。
"""
import numpy as np

K = np.log(1000.0)
TAU_HALF = 250.0
F_HALF = 25.0

FEATURE_NAMES = [
    "energy", "tau_centroid", "tau_std", "freq_centroid",
    "freq_std", "tau_skew", "freq_skew", "tau_freq_cov",
]


def unlog(x):
    return (np.exp(np.asarray(x, dtype=np.float64) * K) - 1.0) / 999.0


def extract_one(img):
    """img: (n_delay, n_freq) 已 log 压缩。返回 8 维特征。"""
    I = unlog(img)
    I = np.clip(I, 0.0, None)
    n_d, n_f = I.shape
    tau = np.linspace(-TAU_HALF, TAU_HALF, n_d)
    freq = np.linspace(-F_HALF, F_HALF, n_f)

    tot = I.sum() + 1e-12
    pt = I.sum(axis=1) / tot          # 延迟分布
    pf = I.sum(axis=0) / tot          # 频率分布

    t_c = float((pt * tau).sum())
    f_c = float((pf * freq).sum())
    t_s = float(np.sqrt(max((pt * (tau - t_c) ** 2).sum(), 0.0)))
    f_s = float(np.sqrt(max((pf * (freq - f_c) ** 2).sum(), 0.0)))

    t_skew = float((pt * ((tau - t_c) / (t_s + 1e-9)) ** 3).sum())
    f_skew = float((pf * ((freq - f_c) / (f_s + 1e-9)) ** 3).sum())

    T, F = np.meshgrid(tau - t_c, freq - f_c, indexing="ij")
    cov = float((I * T * F).sum() / tot / (t_s * f_s + 1e-9))

    return np.array([tot, t_c, t_s, f_c, f_s, t_skew, f_skew, cov], dtype=np.float64)


def extract(X):
    return np.stack([extract_one(x) for x in X])
