import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
h, c, lam, N = 6.62607015e-34, 299792458.0, 1550e-9, 8
Ep = h*c/lam; Epulse = N*Ep
f = np.logspace(3, 10, 400)               # 1 kHz .. 10 GHz
dBm = 10*np.log10(Epulse*f/1e-3)
fig, ax = plt.subplots(figsize=(7, 4.5), dpi=200)
ax.semilogx(f, dBm, color="#2a6fdb", lw=2)
for fm, lab in [(1e6,"1 MHz"),(1e8,"100 MHz"),(1e9,"1 GHz")]:
    y = 10*np.log10(Epulse*fm/1e-3)
    ax.plot(fm, y, "o", ms=6, color="#2a6fdb", mec="white", mew=1.5, zorder=3)
    ax.annotate(f"{lab}: {y:.1f} dBm", (fm, y), xytext=(8, -14) if fm<1e9 else (-120, 6), textcoords="offset points", fontsize=9)
ax.set_xlabel("Repetition rate (Hz)")
ax.set_ylabel("Mean power (dBm)")
ax.set_title("Mean power of attenuated pulse train — 8 photons/pulse, λ = 1550 nm", fontsize=10)
ax.grid(True, which="major", color="#ccc", lw=0.6); ax.grid(True, which="minor", color="#eee", lw=0.4)
for s in ("top","right"): ax.spines[s].set_visible(False)
ax.set_xlim(1e3, 1e10)
ax.text(0.02, 0.97, f"$E_{{ph}}$ = {Ep:.4e} J\n$E_{{pulse}}$ = {Epulse:.4e} J\n$P$ = $N\\,h c/\\lambda\\cdot f$",
        transform=ax.transAxes, va="top", fontsize=9, bbox=dict(fc="white", ec="#ccc"))
fig.tight_layout()
fig.savefig("mean_power_vs_reprate_8ph_1550nm.png"); fig.savefig("mean_power_vs_reprate_8ph_1550nm.pdf")
for fm in [1e3,1e6,1e8,1e9,1e10]: print(fm, 10*np.log10(Epulse*fm/1e-3))