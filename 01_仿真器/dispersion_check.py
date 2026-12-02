"""验证「加一片已知色散能不能分辨啁啾符号」。

做法：把脉冲过一块已知色散量的玻璃（频域乘 exp(i·φ2·ω²/2)），再算迹，
比较 C=+2 与 C=-2 在「加玻璃前/后」的差异。
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import rcParams

import simulate as sim

rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
rcParams["axes.unicode_minus"] = False

t = sim.time_grid()
tau = sim.delay_grid()
dt = t[1] - t[0]
f = np.fft.fftshift(np.fft.fftfreq(len(t), d=dt))       # 1/fs
w = 2 * np.pi * f                                       # rad/fs


def trace_with_glass(C, phi2):
    E = sim.make_pulse(t, 60.0, C, 0)
    if phi2:
        Ew = np.fft.fftshift(np.fft.fft(E))
        Ew = Ew * np.exp(0.5j * phi2 * w ** 2)
        E = np.fft.ifft(np.fft.ifftshift(Ew))
    Ef = lambda x: np.interp(x, t, E.real) + 1j * np.interp(x, t, E.imag)
    I, _ = sim.frog_trace(Ef, t, tau)
    return I / I.max()


def pulse_width(C, phi2):
    E = sim.make_pulse(t, 60.0, C, 0)
    if phi2:
        Ew = np.fft.fftshift(np.fft.fft(E))
        Ew = Ew * np.exp(0.5j * phi2 * w ** 2)
        E = np.fft.ifft(np.fft.ifftshift(Ew))
    I = np.abs(E) ** 2
    half = I >= 0.5 * I.max()
    idx = np.where(half)[0]
    return t[idx[-1]] - t[idx[0]]


for phi2 in [0.0, 200.0, 500.0]:
    a, b = trace_with_glass(2.0, phi2), trace_with_glass(-2.0, phi2)
    rel = np.max(np.abs(a - b)) / a.max()
    wa, wb = pulse_width(2.0, phi2), pulse_width(-2.0, phi2)
    print(f"phi2={phi2:6.0f} fs^2  |  I(+2)-I(-2) 相对差 = {rel:.3e}  |  "
          f"脉宽 +2: {wa:5.1f} fs, -2: {wb:5.1f} fs")

fig, axes = plt.subplots(2, 2, figsize=(8.6, 7))
for ax, (C, name) in zip(axes[0], [(2.0, "C = +2"), (-2.0, "C = -2")]):
    I = trace_with_glass(C, 0.0)
    ax.imshow(np.log1p(999 * I).T, origin="lower", aspect="auto", cmap="magma",
              extent=[tau[0], tau[-1], -25, 25])
    ax.set_title(f"{name}：无玻璃（两者完全相同）", fontsize=10)
    ax.set_xlabel("delay (fs)"); ax.set_ylabel("freq (THz)")
for ax, (C, name) in zip(axes[1], [(2.0, "C = +2"), (-2.0, "C = -2")]):
    I = trace_with_glass(C, 500.0)
    ax.imshow(np.log1p(999 * I).T, origin="lower", aspect="auto", cmap="magma",
              extent=[tau[0], tau[-1], -25, 25])
    ax.set_title(f"{name}：加 500 fs² 玻璃（明显不同）", fontsize=10)
    ax.set_xlabel("delay (fs)"); ax.set_ylabel("freq (THz)")
plt.tight_layout()
plt.savefig("dispersion_check.png", dpi=150)
print("saved dispersion_check.png")
