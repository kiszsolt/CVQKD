import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from math import factorial, exp

mus = [0.2, 0.4, 0.7, 1.0]
ns = [0, 1, 2, 3, 4]
def poisson(n, mu): return exp(-mu) * mu**n / factorial(n)
def thermal(n, mu): return mu**n / (1 + mu)**(n + 1)   # exponential / Bose-Einstein

C_TH, C_PO = "#d1603d", "#2a6fdb"
fig, axes = plt.subplots(2, 2, figsize=(9, 7), dpi=200, sharey=True)
x = np.arange(len(ns)); w = 0.38
for ax, mu in zip(axes.flat, mus):
    pt = [thermal(n, mu) for n in ns]; pp = [poisson(n, mu) for n in ns]
    ax.bar(x - w/2 - 0.01, pt, w, color=C_TH, label="Exponential (thermal)")
    ax.bar(x + w/2 + 0.01, pp, w, color=C_PO, label="Poissonian")
    ax.set_yscale("log"); ax.set_ylim(1e-5, 2)
    ax.set_xticks(x, [str(n) for n in ns])
    ax.set_title(f"μ = {mu}", fontsize=11)
    ax.grid(True, axis="y", which="major", color="#ddd", lw=0.6); ax.set_axisbelow(True)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
for ax in axes[1]: ax.set_xlabel("Photon number n")
for ax in axes[:, 0]: ax.set_ylabel("Probability P(n)")
h, l = axes[0, 0].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 0.995))
fig.suptitle(" ", fontsize=4)
fig.tight_layout(rect=(0, 0, 1, 0.96))
fig.savefig("photon_number_distributions.png"); fig.savefig("photon_number_distributions.pdf")

print("mu  n  thermal  poisson")
for mu in mus:
    for n in ns: print(f"{mu} {n} {thermal(n,mu):.4e} {poisson(n,mu):.4e}")
