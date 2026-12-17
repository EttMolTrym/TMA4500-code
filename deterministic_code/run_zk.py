import numpy as np
import matplotlib.pyplot as plt
import whitham
import milestone3

zk = milestone3.run_milestone3_case(solitons='3', show_animation=False)
print(f"Mass drift: {zk['mass_drift']:.3e}")
print(f"L2-norm drift: {zk['l2_energy_drift']:.3e}")

snapshots = [0, 0.8/np.pi, 1.5/np.pi, 3.6/np.pi]
fig, axes = plt.subplots(2, 2, figsize=(12, 5.5), sharex=True, sharey=True, constrained_layout=True)
for ax, t in zip(axes.flat, snapshots):
    i = int(np.argmin(np.abs(zk['times'] - t)))
    #ax.plot(zk['x'], zk['solution'][i], lw=1.2, label= f"t={zk['times'][i]:.3f}")
    if abs(zk['times'][i]-3.6/np.pi) < 0.1:
        ax.plot(zk['x'], zk['solution'][i], lw=1.2, label =r"t=3.6/$\pi$")
    elif abs(zk['times'][i]-1.5/np.pi) < 0.1:
        ax.plot(zk['x'], zk['solution'][i], lw=1.2, label= r"t=1.5/$\pi$")
    elif abs(zk['times'][i]-0.8/np.pi) < 0.1:
            ax.plot(zk['x'], zk['solution'][i], lw=1.2, label= r"t=0.8/$\pi$")
    elif abs(zk['times'][i]-0) < 0.1:
                ax.plot(zk['x'], zk['solution'][i], lw=1.2, label= "t=0.0")
    ax.set(xlim=(0, 2), ylim=(-1.1, 2.6))
    ax.grid(alpha=.2)
    ax.legend(prop={'size': 12})
for ax in axes[-1]: ax.set_xlabel('x',fontsize=14)
for ax in axes[:, 0]: ax.set_ylabel('u(t,x)',fontsize=16)
plt.show()