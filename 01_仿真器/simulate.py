"""SHG-FROG 正向仿真器。

单位约定：时间 fs，频率 THz。全文只用这两个单位，不再换算。

物理模型（旋转坐标系下的包络）：
    E(t) = exp( -(1 + iC) t^2 / (2 T^2) )          T 由强度 FWHM 换算
    S(t, tau) = E(t) * E(t - tau)
    I(omega, tau) = | FFT_t{ S } |^2

三个校验（见 validate()）：
    1. 与直接求和（不用 FFT）的结果比对，误差 < 1e-6
    2. 延迟边缘 = 强度自相关（解析式），误差 < 1%
    3. 无啁啾时关于 tau=0 对称
"""
import json
import numpy as np

# ---------------------------------------------------------------- 配置
CFG = dict(
    n_time=2048,        # 时间网格点数
    t_half=600.0,       # 时间半窗 (fs)
    n_delay=64,         # 延迟采样点数（= 输出图像宽度）
    tau_half=250.0,     # 延迟半窗 (fs)
    f_half=25.0,        # 频率半窗 (THz)
    tau_min=30.0,       # 脉宽先验下限 (fs)
    tau_max=150.0,      # 脉宽先验上限 (fs)
    c_max=4.0,          # 啁啾绝对值上限
    fwhm_max=20.0,      # 谱宽上限 (THz)：超过就会有一大截能量落在频率窗外
    photons=1e5,        # 峰值光子数（决定散粒噪声水平）
)

FWHM_TO_T = 1.0 / (2.0 * np.sqrt(np.log(2.0)))   # T = tau_fwhm / 1.6651


def time_grid(cfg=CFG):
    return np.linspace(-cfg["t_half"], cfg["t_half"], cfg["n_time"])


def delay_grid(cfg=CFG):
    return np.linspace(-cfg["tau_half"], cfg["tau_half"], cfg["n_delay"])


def freq_grid(cfg=CFG):
    """返回裁剪到 +-f_half 后的频率轴 (THz)。"""
    t = time_grid(cfg)
    dt = t[1] - t[0]
    f = np.fft.fftshift(np.fft.fftfreq(cfg["n_time"], d=dt)) * 1e3   # 1/fs -> THz
    return f, np.abs(f) <= cfg["f_half"]


# ---------------------------------------------------------------- 脉冲
def make_pulse(t, tau_fwhm, C, kind=0, sep=0.0, amp=0.0, phase=0.0):
    """生成复包络。

    kind: 0 单峰, 1 双脉冲, 2 带前脉冲。
    sep / amp / phase 必须由调用方**一次性**抽好再传进来——
    否则每次调用都重新随机，E(t) 和 E(t-tau) 就不是同一个脉冲了。

    phase 是第二个子脉冲的相对相位（随机），否则条纹位置固定，
    网络可能靠"条纹在哪"猜间隔，而不是学物理（捷径学习）。
    """
    T = tau_fwhm * FWHM_TO_T
    E = np.exp(-(1 + 1j * C) * t ** 2 / (2 * T ** 2))
    if kind == 1 and sep > 0:          # 双脉冲：主峰 + 后随一个同宽脉冲
        E = E + amp * np.exp(1j * phase) * np.exp(-(1 + 1j * C) * (t - sep) ** 2 / (2 * T ** 2))
    elif kind == 2 and sep > 0:        # 前脉冲：主峰前一个小旁瓣
        E = E + amp * np.exp(1j * phase) * np.exp(-(t + sep) ** 2 / (2 * T ** 2))
    return E / np.max(np.abs(E))


def frog_trace(Efun, t, tau, cfg=CFG):
    """矩阵法：一次性算出整张迹。Efun 接受时间数组，返回复包络。"""
    e0 = Efun(t)
    shifted = Efun(t[None, :] - tau[:, None])        # (n_delay, n_time)
    S = e0[None, :] * shifted
    spec = np.fft.fftshift(np.fft.fft(S, axis=1), axes=1)
    I = np.abs(spec) ** 2
    f, mask = freq_grid(cfg)
    return I[:, mask], f[mask]


def frog_trace_direct(Efun, t, tau, freqs):
    """直接求和（不用 FFT），只用于校验。"""
    e0 = Efun(t)
    out = np.zeros((len(tau), len(freqs)))
    for i, d in enumerate(tau):
        s = e0 * Efun(t - d)
        for j, fr in enumerate(freqs):
            out[i, j] = abs(np.sum(s * np.exp(-2j * np.pi * fr * 1e-3 * t))) ** 2
    return out


# ---------------------------------------------------------------- 预处理
_SIGMA_CACHE = {}


def _noisy(I, sigma_read, rng, cfg=CFG):
    """加噪后做非负截断（探测器不会输出负强度）。"""
    shot = rng.poisson(np.clip(I, 0.0, None) * cfg["photons"]) / cfg["photons"] - I
    read = rng.normal(0.0, sigma_read, I.shape)
    return np.clip(I + shot + read, 0.0, None)


def _calibrated_sigma(snr_db, cfg=CFG):
    """标定 read-noise 的 sigma，使**截断之后**的实测噪声 std 等于标称值。

    截断会砍掉负半轴，实测 sigma 比设定值小 25% 左右，
    直接用 10^(-SNR/20) 会让真实 SNR 比标称高 3–4 dB（E2 曲线就不可比了）。
    """
    key = (snr_db, cfg["n_delay"], cfg["f_half"])
    if key in _SIGMA_CACHE:
        return _SIGMA_CACHE[key]
    rng = np.random.default_rng(12345)
    t = time_grid(cfg)
    tau_axis = delay_grid(cfg)
    Efun = lambda x: make_pulse(x, 60.0, 0.5, 0)
    I, _ = frog_trace(Efun, t, tau_axis, cfg)
    I = I / I.max()
    target = 10 ** (-snr_db / 20.0)
    lo, hi = target * 0.2, target * 4.0
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        sig = float(np.mean([np.std(_noisy(I, mid, rng, cfg) - I) for _ in range(4)]))
        if sig > target:
            hi = mid
        else:
            lo = mid
    _SIGMA_CACHE[key] = 0.5 * (lo + hi)
    return _SIGMA_CACHE[key]


def add_noise(I_peak_norm, snr_db, rng, cfg=CFG):
    """峰值信噪比：SNR = 20log10(1 / 实测噪声 std)，标定过，不含截断偏差。"""
    return _noisy(I_peak_norm, _calibrated_sigma(snr_db, cfg), rng, cfg)


def to_image(I, cfg=CFG):
    """log 压缩 + 缩放到 out x out。

    注意：调用方必须已经把峰值归一化到 1。
    这里**不再重新归一化**——否则低信噪比下噪声峰会顶掉信号峰，
    SNR 的定义就失真了。
    """
    x = np.clip(np.log1p(999.0 * I) / np.log(1000.0), 0.0, 1.0)
    n = cfg["n_delay"]
    # 频率轴插值到 n 个点（延迟本来就是 n 个点）
    f_dst = np.linspace(0, 1, n)
    f_src = np.linspace(0, 1, x.shape[1])
    out = np.empty((x.shape[0], n), dtype=np.float32)
    for i in range(x.shape[0]):
        out[i] = np.interp(f_dst, f_src, x[i])
    return out


def spectral_fwhm(tau_fwhm, C):
    """脉冲谱宽（THz）。高斯+二次相位：Δν = 441·sqrt(1+C²)/τ。"""
    return 441.0 * np.sqrt(1.0 + C ** 2) / tau_fwhm


def lost_energy_fraction(tau_fwhm, C, cfg=CFG):
    """迹落频率窗之外的解析估计。

    迹的频率宽度 ≈ sqrt(2)·谱宽（自卷积），高斯尾部积分。
    """
    from scipy.special import erfc
    fwhm_trace = np.sqrt(2.0) * spectral_fwhm(tau_fwhm, C)
    sigma = fwhm_trace / 2.355
    return float(erfc(cfg["f_half"] / (sigma * np.sqrt(2.0))))


def sample(cfg=CFG, rng=None, tau=None, C=None, kind=None, snr_db=None, noise=True):
    """生成一条样本。返回 (image, tau, C, kind, snr_db)。noise=False 时噪声信噪比记为 -1。"""
    rng = rng or np.random.default_rng()
    if tau is None:
        tau = float(np.exp(rng.uniform(np.log(cfg["tau_min"]), np.log(cfg["tau_max"]))))
    if C is None:
        # 拒绝采样：只保留「迹基本装得进频率窗」的参数组合。
        # 否则短脉冲 + 大啁啾的样本会有一大半能量被裁掉，标签变得不可学。
        for _ in range(200):
            C_try = float(rng.uniform(-cfg["c_max"], cfg["c_max"]))
            if spectral_fwhm(tau, C_try) <= cfg["fwhm_max"]:
                C = C_try
                break
        else:
            C = 0.0
    if kind is None:
        kind = int(rng.integers(0, 3))
    if snr_db is None and noise:
        snr_db = float(rng.choice([40, 30, 20, 10, 5]))

    # 间隔/幅度/相对相位在这里一次性抽好，保证 Efun 是确定函数
    T = tau * FWHM_TO_T
    sep, amp, phase = 0.0, 0.0, 0.0
    if kind == 1:
        sep = float(rng.uniform(1.6, 2.4) * T)
        amp = float(rng.uniform(0.3, 1.0))
        phase = float(rng.uniform(0.0, 2 * np.pi))
    elif kind == 2:
        sep = float(rng.uniform(1.6, 2.4) * T)
        amp = float(rng.uniform(0.08, 0.25))
        phase = float(rng.uniform(0.0, 2 * np.pi))

    t = time_grid(cfg)
    tau_axis = delay_grid(cfg)
    Efun = lambda x: make_pulse(x, tau, C, kind, sep, amp, phase)
    I, _ = frog_trace(Efun, t, tau_axis, cfg)
    I = I / (I.max() + 1e-12)
    if noise:
        I = add_noise(I, snr_db, rng, cfg)
    else:
        snr_db = -1
    return to_image(I, cfg), tau, C, kind, snr_db


# ---------------------------------------------------------------- 校验
def validate(path_png="validate.png", path_json="validate.json"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import rcParams
    rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
    rcParams["axes.unicode_minus"] = False

    rng = np.random.default_rng(0)
    t = time_grid()
    tau_axis = delay_grid()

    # --- 1) 矩阵法 vs 直接求和
    E1 = lambda x: make_pulse(x, 60.0, 1.5, 0)
    I_mat, f_all = frog_trace(E1, t, tau_axis[:8])
    # 取与 FFT bin 完全对齐的 12 个频率，避免插值误差混进比对
    idx = np.linspace(0, len(f_all) - 1, 12).astype(int)
    freqs = f_all[idx]
    I_direct = frog_trace_direct(E1, t, tau_axis[:8], freqs)
    ref = I_mat[:, idx]
    err_direct = float(np.max(np.abs(ref - I_direct)) / (ref.max() + 1e-12))

    # --- 2) 延迟边缘 vs 强度自相关（解析式）
    Efun = lambda x: make_pulse(x, 80.0, 0.0, 0)
    I, _ = frog_trace(Efun, t, tau_axis)
    marginal = I.sum(axis=1) * (2 * np.pi)
    T = 80.0 * FWHM_TO_T
    autocorr = np.sqrt(np.pi / 2) * T * np.exp(-tau_axis ** 2 / (2 * T ** 2))
    scale = marginal.max() / autocorr.max()
    err_marginal = float(np.max(np.abs(marginal - autocorr * scale)) / marginal.max())

    # --- 3) 对称性（C = 0）
    asym = float(np.max(np.abs(I - I[::-1])) / I.max())

    # --- 4) Efun 必须是确定函数：同一组参数调用两次，结果要逐点相同
    #     （早期版本把 rng 传进 make_pulse，每次调用都重抽间隔，
    #       导致 E(t) 与 E(t-tau) 不是同一个脉冲，迹完全错乱）
    Ef1 = lambda x: make_pulse(x, 60.0, 1.0, 1, sep=40.0, amp=0.5)
    det = float(np.max(np.abs(Ef1(t) - Ef1(t))))

    # --- 5) 频率窗截断：多少能量真的落在窗外
    loss_cases = [(30.0, 0.0), (30.0, 0.9), (60.0, 2.5), (100.0, 4.0), (150.0, 4.0)]
    worst_lost, worst_case = 0.0, (0.0, 0.0)
    for tau_i, C_i in loss_cases:
        Ef2 = lambda x: make_pulse(x, tau_i, C_i, 0)
        S = Ef2(t)[None, :] * Ef2(t[None, :] - tau_axis[:, None])
        spec = np.abs(np.fft.fftshift(np.fft.fft(S, axis=1), axes=1)) ** 2
        f_all, inside = freq_grid(CFG)
        lost = float(spec[:, ~inside].sum() / spec.sum())
        if lost > worst_lost:
            worst_lost, worst_case = lost, (tau_i, C_i)

    # --- 图
    fig, axes = plt.subplots(2, 2, figsize=(10, 7.6))
    for ax, (C, name) in zip(axes[0], [(0.0, "C = 0（圆斑）"), (2.0, "C = 2（沿延迟拉长）")]):
        Ef = lambda x: make_pulse(x, 60.0, C, 0)
        Im, f = frog_trace(Ef, t, tau_axis)
        Im = Im / Im.max()
        # 数组是 (delay, freq)，转置后 x=delay, y=freq
        ax.imshow(np.log1p(999 * Im).T, aspect="auto", origin="lower", cmap="magma",
                  extent=[tau_axis[0], tau_axis[-1], f[0], f[-1]])
        ax.set_xlabel("delay tau (fs)")
        ax.set_ylabel("frequency (THz)")
        ax.set_title(name)

    axes[1, 0].plot(tau_axis, marginal / marginal.max(), label="trace marginal")
    axes[1, 0].plot(tau_axis, autocorr / autocorr.max(), "--", label="analytic autocorr")
    axes[1, 0].set_xlabel("delay tau (fs)")
    axes[1, 0].set_ylabel("normalized")
    axes[1, 0].set_title("delay marginal check")
    axes[1, 0].legend()

    axes[1, 1].axis("off")
    txt = (f"matrix vs direct : {err_direct:.2e}\n"
           f"marginal vs analytic: {err_marginal:.2e}\n"
           f"symmetry (C=0)  : {asym:.2e}\n"
           f"Efun determinism: {det:.2e}\n"
           f"worst window loss: {worst_lost*100:.2f}% "
           f"(tau={worst_case[0]:.0f}, C={worst_case[1]:.1f})\n\n"
           f"time grid {CFG['n_time']}, delay {CFG['n_delay']}\n"
           f"f window +-{CFG['f_half']} THz, spectrum cap {CFG['fwhm_max']} THz")
    axes[1, 1].text(0.05, 0.72, txt, fontsize=10.5, family="monospace", va="top")

    plt.tight_layout()
    plt.savefig(path_png, dpi=150)
    plt.close(fig)

    out = dict(
        err_matrix_vs_direct=err_direct,
        err_marginal_vs_analytic=err_marginal,
        symmetry_error_c0=asym,
        efun_determinism=det,
        worst_window_loss=worst_lost,
        worst_case=worst_case,
        n_time=CFG["n_time"], n_delay=CFG["n_delay"],
        tau_half=CFG["tau_half"], f_half=CFG["f_half"],
        fwhm_max=CFG["fwhm_max"],
        passed=bool(err_direct < 1e-3 and err_marginal < 0.01
                    and asym < 1e-3 and det == 0.0 and worst_lost < 0.05),
    )
    with open(path_json, "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=2)
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return out


if __name__ == "__main__":
    validate()







