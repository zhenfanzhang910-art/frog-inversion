"""对前两步做一次独立审计：逐条验证 P0 风险清单。

每条都给一个可复现的数字，不靠"看起来对"。
"""
import json
import numpy as np

import simulate as sim

CFG = sim.CFG
t = sim.time_grid()
tau = sim.delay_grid()


def trace_of(tau_fwhm, C, kind=0, sep=0.0, amp=0.0, phase=0.0):
    Efun = lambda x: sim.make_pulse(x, tau_fwhm, C, kind, sep, amp, phase)
    I, f = sim.frog_trace(Efun, t, tau, CFG)
    return I, f


def rel_err(a, b):
    return float(np.max(np.abs(a - b)) / (np.max(np.abs(a)) + 1e-30))


def main():
    out = {}

    # ---------- A1 啁啾符号：I(+C) 与 I(-C) 的关系
    Ipos, f = trace_of(60.0, 2.0)
    Ineg, _ = trace_of(60.0, -2.0)
    out["A1_flip_tau"] = rel_err(Ipos[:, ::-1], Ineg)
    out["A1_flip_freq"] = rel_err(Ipos[::-1, :], Ineg)
    out["A1_flip_both"] = rel_err(Ipos[::-1, ::-1], Ineg)

    # ---------- A2 时间反演：E(-t) 的迹 = I(w, -tau)？
    Efun_rev = lambda x: sim.make_pulse(-x, 60.0, 1.5, 0)
    I_rev, _ = sim.frog_trace(Efun_rev, t, tau, CFG)
    I_fwd, _ = trace_of(60.0, 1.5)
    out["A2_time_reversal_vs_tau_flip"] = rel_err(I_fwd[:, ::-1], I_rev)

    # ---------- A3 标签一致性：脉宽 / 啁啾
    rng = np.random.default_rng(0)
    err_tau, err_C = [], []
    for _ in range(100):
        tau_lbl = float(np.exp(rng.uniform(np.log(30), np.log(150))))
        C_lbl = float(rng.uniform(-3, 3))
        E = sim.make_pulse(t, tau_lbl, C_lbl, 0)
        I_t = np.abs(E) ** 2
        half = I_t >= 0.5 * I_t.max()
        idx = np.where(half)[0]
        if len(idx) > 1:
            i0, i1 = idx[0], idx[-1]
            xl = t[i0 - 1] + (0.5 * I_t.max() - I_t[i0 - 1]) / (I_t[i0] - I_t[i0 - 1]) * (t[i0] - t[i0 - 1])
            xr = t[i1] + (0.5 * I_t.max() - I_t[i1]) / (I_t[i1 + 1] - I_t[i1]) * (t[i1 + 1] - t[i1])
            fwhm = xr - xl
        else:
            fwhm = np.nan
        err_tau.append(abs(fwhm - tau_lbl) / tau_lbl)
        # 相位二次项系数 -> C
        ph = np.unwrap(np.angle(E))
        mask = I_t > 0.05 * I_t.max()
        coef = np.polyfit(t[mask], ph[mask], 2)[0]
        T = tau_lbl * sim.FWHM_TO_T
        C_fit = -2.0 * coef * T ** 2
        err_C.append(abs(C_fit - C_lbl))
    out["A3_tau_fwhm_max_relerr"] = float(np.max(err_tau))
    out["A3_C_max_abserr"] = float(np.max(err_C))

    # ---------- A4 实际 SNR 是否等于标称
    I_clean, _ = trace_of(60.0, 1.0)
    I_clean = I_clean / I_clean.max()
    snr_rows = []
    for snr_nom in [40, 30, 20, 10, 5]:
        I_n = sim.add_noise(I_clean, snr_nom, np.random.default_rng(1))
        noise = I_n - I_clean
        sigma = float(np.std(noise))
        snr_meas = 20 * np.log10(1.0 / sigma)
        snr_rows.append((snr_nom, round(snr_meas, 2)))
    out["A4_snr_nominal_vs_measured"] = snr_rows

    # ---------- A5 中心：tau=0 / w=0 是否在采样点上、一阶矩是否为 0
    grid_has_zero_tau = bool(np.any(np.isclose(tau, 0.0)))
    grid_has_zero_f = bool(np.any(np.isclose(f, 0.0)))
    I0, f0 = trace_of(60.0, 0.0)
    w_tau = I0.sum(axis=1)
    w_f = I0.sum(axis=0)
    out["A5_tau_zero_on_grid"] = grid_has_zero_tau
    out["A5_freq_zero_on_grid"] = grid_has_zero_f
    out["A5_centroid_tau"] = float((w_tau * tau).sum() / w_tau.sum())
    out["A5_centroid_freq"] = float((w_f * f0).sum() / w_f.sum())

    # ---------- A6 双脉冲相对相位是否随机
    T = 60.0 * sim.FWHM_TO_T
    I_p0, _ = trace_of(60.0, 0.0, kind=1, sep=1.8 * T, amp=0.8, phase=0.0)
    I_p1, _ = trace_of(60.0, 0.0, kind=1, sep=1.8 * T, amp=0.8, phase=np.pi / 2)
    out["A6_phase_effect_maxreldiff"] = rel_err(I_p0, I_p1)

    print(json.dumps(out, ensure_ascii=False, indent=2))
    with open("audit_result.json", "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()

