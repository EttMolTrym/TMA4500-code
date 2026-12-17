import numpy as np
import matplotlib.pyplot as plt
from scipy.special import ellipj, ellipk

plt.rcParams.update({
    "font.size": 12,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "figure.dpi": 120,
})

s = np.linspace(-7, 7, 2801)
m_values = [0.01, 0.9, 0.9999]

fig, axes = plt.subplots(1, 3, figsize=(11, 3.2),
                         sharex=True, sharey=True)

for ax, m in zip(axes, m_values):
    cn = ellipj(s, m)[1]
    period = 2 * ellipk(m)

    ax.plot(s, cn**2, color="tab:blue")
    ax.set_title(rf"$m = {m},\quad 2K(m) \approx {period:.2f}$")
    ax.set_xlabel("$s$")
    ax.set_xlim(-7, 7)
    ax.set_xticks([-6, -3, 0, 3, 6])

axes[0].set_ylabel(r"$\mathrm{cn}^2(s;m)$")
fig.tight_layout()
fig.savefig("cnoidal_profiles.pdf", bbox_inches="tight")
plt.show()