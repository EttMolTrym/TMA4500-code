"""
plotting.py

Diagnostics figures and animations for run_one_path.py.

Expected array shapes
---------------------
x            : (N,)                 spatial grid
times        : (Nt+1,)              time grid
U_det        : (Nt+1, N)            deterministic solution
U_stoch      : (N_runs, Nt+1, N)    stochastic solutions
xi           : (N,)                 Fourier wavenumbers
clock_rates  : (Nt, N_runs)         d tau / dt for each realization (optional)

None of the functions call plt.show(); call it once in the main script.
For animations, keep the returned object in a variable
(anim = animate_solution(...)), otherwise matplotlib garbage-collects the
animation / buttons and nothing moves.
"""

from types import SimpleNamespace

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter, FFMpegWriter, HTMLWriter
from matplotlib.widgets import Button, Slider
from scipy import fft


# ---------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------
def _ddx(U, xi):
    """Spectral x-derivative; space must be the last axis of U."""
    return fft.ifft(1j * xi * fft.fft(U, axis=-1), axis=-1).real


def _set_style():
    plt.rcParams.update({
        "font.size": 12,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "figure.dpi": 120,
    })


def _plot_det_vs_stoch(ax, t, det, stoch):
    """Deterministic curve vs. stochastic result.

    One realization -> plot the path itself.
    Several         -> plot ensemble mean and 10-90% band.
    """
    ax.plot(t, det, label="Deterministic")
    if stoch.shape[0] == 1:
        ax.plot(t, stoch[0], label="Stochastic path")
    else:
        q10, q90 = np.percentile(stoch, [10, 90], axis=0)
        ax.plot(t, stoch.mean(axis=0), label="Stochastic ensemble mean")
        ax.fill_between(t, q10, q90, alpha=0.22, label="Stochastic 10–90% range")
    ax.axhline(0, color="black", linewidth=0.8, linestyle="--")


# ---------------------------------------------------------------
# Diagnostics (the "not animate" part)
# ---------------------------------------------------------------
def compute_diagnostics(U_det, U_stoch, xi, dx):
    """Compute raw slope, crest-normalized slope, mass drift and L2 energy drift."""
    n_runs, n_times, _ = U_stoch.shape

    def normalize_slope(min_slope, crest):
        # The ratio is undefined when the spatial maximum is zero.
        return np.divide(
            min_slope,
            crest,
            out=np.full(min_slope.shape, np.nan),
            where=(crest != 0),
        )

    min_slope_det = _ddx(U_det, xi).min(axis=-1)
    crest_det = U_det.max(axis=-1)
    mass_det = dx * U_det.sum(axis=-1)
    l2_det = dx * (U_det ** 2).sum(axis=-1)

    min_slope_stoch = np.empty((n_runs, n_times))
    crest_stoch = np.empty((n_runs, n_times))
    mass_stoch = np.empty((n_runs, n_times))
    l2_stoch = np.empty((n_runs, n_times))

    # Differentiate one realization at a time to limit memory use.
    for j, Uj in enumerate(U_stoch):
        min_slope_stoch[j] = _ddx(Uj, xi).min(axis=-1)
        crest_stoch[j] = Uj.max(axis=-1)
        mass_stoch[j] = dx * Uj.sum(axis=-1)
        l2_stoch[j] = dx * (Uj ** 2).sum(axis=-1)

    return {
        "min_slope_det": min_slope_det,
        "min_slope_stoch": min_slope_stoch,
        "crest_det": crest_det,
        "crest_stoch": crest_stoch,
        "normalized_slope_det": normalize_slope(min_slope_det, crest_det),
        "normalized_slope_stoch": normalize_slope(min_slope_stoch, crest_stoch),
        "mass_err_det": mass_det - mass_det[0],
        "mass_err_stoch": mass_stoch - mass_stoch[:, [0]],
        "l2_err_det": l2_det - l2_det[0],
        "l2_err_stoch": l2_stoch - l2_stoch[:, [0]],
    }


def print_summary(times, diag, L_operation, N_runs):
    print(f"L operator: L_operation={L_operation}")
    print(f"Stochastic realizations: {N_runs}")
    print(f"Final time: {times[-1]:.6f}")
    i = np.argmin(diag["min_slope_det"])
    print(f"Deterministic most negative slope: {diag['min_slope_det'][i]:.6e} at t={times[i]:.6g}")
    print(f"Mean stochastic most negative slope: {np.mean(diag['min_slope_stoch'].min(axis=1)):.6e}")
    print(f"Worst stochastic most negative slope: {diag['min_slope_stoch'].min():.6e}")
    print(f"Maximum deterministic mass drift: {np.abs(diag['mass_err_det']).max():.3e}")
    print(f"Worst stochastic mass drift: {np.abs(diag['mass_err_stoch']).max():.3e}")
    print(f"Maximum deterministic L2 drift: {np.abs(diag['l2_err_det']).max():.3e}")
    print(f"Worst stochastic L2 drift: {np.abs(diag['l2_err_stoch']).max():.3e}")


def plot_diagnostics(times, diag, dt, N, N_runs):
    """Static figures: wave steepening and conservation errors."""
    _set_style()

    # Minimum slope
    fig1, ax = plt.subplots(figsize=(8, 5))
    _plot_det_vs_stoch(ax, times, diag["min_slope_det"], diag["min_slope_stoch"])
    ax.set_xlabel("Time t")
    ax.set_ylabel(r"$\min_x u_x(t,x)$")
    ax.set_title(f"Wave steepening, dt= {dt}, N= {N}, runs = {N_runs}")
    ax.legend()
    fig1.tight_layout()

    # Conservation errors
    fig2, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, key, label in [
        (axes[0], "mass", "Mass"),
        (axes[1], "l2", r"$L^2$ energy"),
    ]:
        _plot_det_vs_stoch(ax, times, diag[f"{key}_err_det"], diag[f"{key}_err_stoch"])
        ax.set_xlabel("Time t")
        ax.set_ylabel("Change from initial value")
        ax.set_title(f"{label} drift, dt= {dt}, N= {N}, runs = {N_runs}")
        ax.legend()
    fig2.tight_layout()

    return fig1, fig2

def comp_steep_path(times, diag, clock_rates, *, path_index=0, include_all=False,
                    title=None, save_path=None):
    """Plot clock rate, minimum slope and crest-normalized slope for selected paths."""
    times = np.asarray(times)
    rates = np.asarray(clock_rates)

    if times.ndim != 1 or times.size < 2:
        raise ValueError("times must be a 1D array with at least two entries.")

    n_times = times.size
    if rates.ndim != 2 or rates.shape[0] != n_times - 1 or rates.shape[1] == 0:
        raise ValueError("clock_rates must have shape (len(times) - 1, n_runs).")
    n_runs = rates.shape[1]

    if not include_all and not 0 <= path_index < n_runs:
        raise IndexError(f"path_index must be between 0 and {n_runs - 1}.")

    slope_rows = [
        ("min_slope", r"$\min_x u_x$"),
        ("normalized_slope", r"$\min_x u_x\,/\,\sup_x u$"),
    ]
    for key, _ in slope_rows:
        if np.shape(diag[f"{key}_det"]) != (n_times,):
            raise ValueError(f"{key}_det must have one value per saved time.")
        if np.shape(diag[f"{key}_stoch"]) != (n_runs, n_times):
            raise ValueError(f"{key}_stoch must have shape (n_runs, len(times)).")

    paths = range(n_runs) if include_all else [path_index]
    normalized_slope = np.asarray(diag["normalized_slope_stoch"])

    if normalized_slope.shape != (n_runs, n_times):
        raise ValueError("normalized_slope_stoch must have shape (n_runs, len(times)).")

    fig, axes = plt.subplots(
        2, len(paths),
        sharex=True, sharey=False, squeeze=False,
        figsize=(4.5 * len(paths) + 1, 5.4),
        constrained_layout=True,
    )

    for col, j in enumerate(paths):
        rate_ax, slope_ax = axes[:, col]

        rate_ax.set_title(f"Path {j + 1}")
        rate_ax.stairs(rates[:, j], times, baseline=None, color="tab:blue")
        rate_ax.axhline(0, color="0.55", lw=0.8)
        rate_ax.axhline(1, color="black", ls="--", lw=1.2)

        slope_ax.plot(times, normalized_slope[j], color="tab:blue", label ="Stochastic")
        slope_ax.set_xlabel("Time t")
        slope_ax.plot(times, diag["normalized_slope_det"],
                      color="black", linestyle="--", label="Deterministic")
        if col == 0:
            slope_ax.legend()

    axes[0, 0].set_ylabel(r"$1+\eta(t)$", fontsize = 14)
    axes[1, 0].set_ylabel(r"$\min_x u_x\,/\,\sup_x u$", fontsize = 14)
    axes[0, 0].set_xlim(times[0], times[-1])

    if title:
        fig.suptitle(title)
    if save_path is not None:
        fig.savefig(save_path, bbox_inches="tight")

    return fig, axes




# ---------------------------------------------------------------
# Animation: figure construction
# ---------------------------------------------------------------
def _build_animation_figure(x, times, U_det, U_stoch, xi, clock_rates,
                            path_index, show_all, frame_step, reserve_bottom):
    """Create the figure and return (fig, update, frames).

    update(i) redraws the figure for time index i.
    frames is the array of time indices that make up the animation.
    """
    N_runs = U_stoch.shape[0]
    Us = U_stoch[path_index]

    slope_det = _ddx(U_det, xi).min(axis=1)
    slope_s = _ddx(Us, xi).min(axis=1)
    frames = np.arange(0, len(times), frame_step)

    has_clock = clock_rates is not None
    rate = clock_rates[:, path_index] if has_clock else None

    # ---- layout ----
    fig = plt.figure(figsize=(12, 6.2 if reserve_bottom else 5.5))
    gs = fig.add_gridspec(2 if has_clock else 1, 2, width_ratios=[1.5, 1])
    ax_u = fig.add_subplot(gs[:, 0])
    ax_s = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 1]) if has_clock else None

    # ---- left: solution profile ----
    ref = U_stoch if (show_all and N_runs > 1) else Us
    lo = min(U_det.min(), ref.min())
    hi = max(U_det.max(), ref.max())
    pad = 0.1 * (hi - lo if hi > lo else 1.0)
    ax_u.set_xlim(x.min(), x.max())
    ax_u.set_ylim(lo - pad, hi + pad)
    ax_u.set_xlabel("x")
    ax_u.set_ylabel("u(t, x)")

    ghost_lines = []
    if show_all and N_runs > 1:
        for j in range(N_runs):
            if j == path_index:
                continue
            (g,) = ax_u.plot(x, U_stoch[j, 0], color="tab:orange", alpha=0.15, lw=0.8)
            ghost_lines.append((j, g))

    (line_det,) = ax_u.plot(x, U_det[0], color="tab:blue", lw=2, label="Deterministic")
    (line_s,) = ax_u.plot(x, Us[0], color="tab:orange", lw=2, label="Stochastic path")
    ax_u.legend(loc="upper right")
    time_text = ax_u.text(0.02, 0.95, "", transform=ax_u.transAxes, va="top")

    # ---- top right: min slope ----
    ax_s.plot(times, slope_det, color="tab:blue", lw=1.5)
    ax_s.plot(times, slope_s, color="tab:orange", lw=1.5)
    ax_s.axhline(0, color="black", lw=0.8, ls="--")
    (dot_det,) = ax_s.plot([], [], "o", color="tab:blue")
    (dot_s,) = ax_s.plot([], [], "o", color="tab:orange")
    vline_s = ax_s.axvline(times[0], color="black", lw=0.8)
    ax_s.set_ylabel(r"$\min_x u_x$")
    ax_s.set_title("Wave steepening")
    if not has_clock:
        ax_s.set_xlabel("Time t")

    # ---- bottom right: random clock rate ----
    if has_clock:
        ax_c.plot(times[1:], rate, color="tab:green", lw=1.2)
        ax_c.axhline(1.0, color="black", lw=0.8, ls="--")
        (dot_c,) = ax_c.plot([], [], "o", color="tab:green")
        vline_c = ax_c.axvline(times[0], color="black", lw=0.8)
        ax_c.set_xlabel("Time t")
        ax_c.set_ylabel(r"$d\tau/dt$")
        ax_c.set_title("Random clock rate")

    # leave room at the bottom for the buttons and sliders
    fig.tight_layout(rect=(0, 0.14, 1, 1) if reserve_bottom else (0, 0, 1, 1))

    # ---- update ----
    def update(i):
        t = times[i]
        line_det.set_ydata(U_det[i])
        line_s.set_ydata(Us[i])
        for j, g in ghost_lines:
            g.set_ydata(U_stoch[j, i])
        time_text.set_text(f"t = {t:.3f}")

        dot_det.set_data([t], [slope_det[i]])
        dot_s.set_data([t], [slope_s[i]])
        vline_s.set_xdata([t, t])

        if has_clock:
            ic = max(i - 1, 0)  # rate[k] is the rate over step k -> k+1
            dot_c.set_data([times[ic + 1]], [rate[ic]])
            vline_c.set_xdata([t, t])

    update(frames[0])
    return fig, update, frames


# ---------------------------------------------------------------
# Animation: interactive controls (play/pause, scrub, speed, step)
# ---------------------------------------------------------------
def _add_controls(fig, update, frames, times, interval, start_paused):
    """Attach play/pause, a time slider, step buttons and a speed slider."""
    n = len(frames)
    frame_times = times[frames]

    # state["pos"] is a float so that speeds below 1 (slow motion) work:
    # the displayed frame is int(pos), and pos advances by `speed` per tick.
    state = {"pos": 0.0, "idx": 0, "playing": not start_paused, "speed": 1.0}

    # ---- widgets ----
    ax_time = fig.add_axes([0.07, 0.05, 0.33, 0.03])
    ax_back = fig.add_axes([0.50, 0.03, 0.05, 0.06])
    ax_play = fig.add_axes([0.56, 0.03, 0.08, 0.06])
    ax_fwd = fig.add_axes([0.65, 0.03, 0.05, 0.06])
    ax_speed = fig.add_axes([0.80, 0.05, 0.11, 0.03])
    for a in (ax_time, ax_back, ax_play, ax_fwd, ax_speed):
        a.grid(False)

    s_time = Slider(ax_time, "t", frame_times[0], frame_times[-1],
                    valinit=frame_times[0], valfmt="%.3f")
    b_back = Button(ax_back, "−1")
    b_play = Button(ax_play, "Pause" if state["playing"] else "Play")
    b_fwd = Button(ax_fwd, "+1")
    # speed slider is logarithmic: value = log10(speed), from 0.1x to 10x
    s_speed = Slider(ax_speed, "speed", -1.0, 1.0, valinit=0.0)
    s_speed.valtext.set_text("1.00x")

    # ---- core actions ----
    def render(idx):
        """Draw frame idx and keep the time slider in sync."""
        if idx != state["idx"]:
            state["idx"] = idx
            update(frames[idx])
            s_time.eventson = False
            s_time.set_val(frame_times[idx])
            s_time.eventson = True
        fig.canvas.draw_idle()

    def jump(idx):
        idx = int(np.clip(idx, 0, n - 1))
        state["pos"] = float(idx)
        render(idx)

    def set_playing(flag):
        state["playing"] = flag
        b_play.label.set_text("Pause" if flag else "Play")
        fig.canvas.draw_idle()

    def toggle(event=None):
        set_playing(not state["playing"])

    def step(delta):
        set_playing(False)
        jump(state["idx"] + delta)

    def set_speed(log_val):
        state["speed"] = 10.0 ** log_val
        s_speed.valtext.set_text(f"{state['speed']:.2f}x")
        fig.canvas.draw_idle()

    def on_time_slider(val):
        # snap to nearest frame; scrubbing does not change play/pause state
        idx = int(np.argmin(np.abs(frame_times - val)))
        state["pos"] = float(idx)
        state["idx"] = idx
        update(frames[idx])
        fig.canvas.draw_idle()

    def tick():
        if not state["playing"]:
            return
        state["pos"] += state["speed"]
        if state["pos"] >= n:          # loop
            state["pos"] -= n
        render(int(state["pos"]))

    # ---- wiring ----
    s_time.on_changed(on_time_slider)
    b_play.on_clicked(toggle)
    b_back.on_clicked(lambda e: step(-1))
    b_fwd.on_clicked(lambda e: step(+1))
    s_speed.on_changed(set_speed)

    # arrow keys would otherwise trigger the toolbar's back/forward history
    for key in ("keymap.back", "keymap.forward"):
        plt.rcParams[key] = [k for k in plt.rcParams[key] if k not in ("left", "right")]

    def on_key(event):
        if event.key == " ":
            toggle()
        elif event.key == "left":
            step(-1)
        elif event.key == "right":
            step(+1)
        elif event.key == "up":
            s_speed.set_val(min(s_speed.val + 0.15, 1.0))
        elif event.key == "down":
            s_speed.set_val(max(s_speed.val - 0.15, -1.0))

    fig.canvas.mpl_connect("key_press_event", on_key)

    timer = fig.canvas.new_timer(interval=interval)
    timer.add_callback(tick)
    timer.start()
    fig.canvas.mpl_connect("close_event", lambda e: timer.stop())

    # return everything so the caller keeps it alive (widgets and the
    # timer are garbage-collected otherwise)
    return SimpleNamespace(
        fig=fig, timer=timer, state=state,
        widgets=(s_time, b_back, b_play, b_fwd, s_speed),
        jump=jump, step=step, toggle=toggle, set_speed=set_speed,
    )


# ---------------------------------------------------------------
# Animation: public entry point
# ---------------------------------------------------------------
def animate_solution(
    x, times, U_det, U_stoch, xi,
    clock_rates=None,
    path_index=0,
    show_all=False,
    frame_step=5,
    interval=30,
    interactive=True,
    start_paused=False,
    save_path=None,
    fps=30,
    dpi=120,
):
    """
    Animate u(t, x) for the deterministic run and one stochastic sample path.

    Left panel  : u(x, t) at the current time, deterministic vs. stochastic.
    Top right   : min_x u_x over time, with markers at the current time.
    Bottom right: random clock rate d tau/dt of the sample path (if given).

    Parameters
    ----------
    path_index   : which realization to follow (0 for a single sample path).
    show_all     : if True and N_runs > 1, draw all other realizations faintly.
    frame_step   : only every frame_step-th time step becomes a frame.
    interval     : milliseconds between timer ticks on screen.
    interactive  : add play/pause, time slider, step buttons and speed slider
                   (ignored when save_path is given).
    start_paused : start the interactive animation paused.
    save_path    : "run.gif" (Pillow), "run.mp4" (needs ffmpeg) or
                   "run.html" (interactive player, opens in any browser).
                   When given, the animation is written to file and the
                   on-screen controls are not added.

    Interactive controls
    --------------------
    Play/Pause button or space : pause and resume
    time slider                : drag to skip to any time
    -1 / +1 or left/right keys : step one frame (pauses)
    speed slider or up/down    : 0.1x (slow motion) to 10x

    Returns an object you must keep a reference to
    (anim = animate_solution(...)).
    """
    _set_style()

    # ---- save to file: plain FuncAnimation, no controls ----
    if save_path is not None:
        ext = save_path.lower().rsplit(".", 1)[-1] if "." in save_path else ""

        # pick the writer first, so a missing tool fails before any work is done
        if ext == "gif":
            writer = PillowWriter(fps=fps)
        elif ext in ("html", "htm"):
            # Self-contained interactive player: play/pause, scrub bar,
            # step buttons, speed slider, loop/once/reflect. Frames are
            # embedded as images, so the file can be large.
            plt.rcParams["animation.embed_limit"] = 500   # MB (default 20)
            writer = HTMLWriter(fps=fps, embed_frames=True, default_mode="loop")
        elif ext in ("mp4", "mov", "webm"):
            if not FFMpegWriter.isAvailable():
                raise RuntimeError(
                    "Saving .mp4 needs ffmpeg, which was not found on this "
                    "computer. Install it with "
                    "'conda install -c conda-forge ffmpeg' (then restart the "
                    "terminal), or save as .html or .gif instead."
                )
            writer = FFMpegWriter(fps=fps)
        else:
            raise ValueError(
                f"Unknown file type for save_path={save_path!r}; "
                "use a name ending in .html, .gif or .mp4."
            )

        fig, update, frames = _build_animation_figure(
            x, times, U_det, U_stoch, xi, clock_rates,
            path_index, show_all, frame_step, reserve_bottom=False)
        anim = FuncAnimation(fig, update, frames=frames, interval=interval,
                             blit=False, repeat=True)
        anim.save(save_path, writer=writer, dpi=dpi)
        print(f"Saved animation to {save_path}")
        return anim

    # ---- on screen, with controls ----
    if interactive:
        fig, update, frames = _build_animation_figure(
            x, times, U_det, U_stoch, xi, clock_rates,
            path_index, show_all, frame_step, reserve_bottom=True)
        return _add_controls(fig, update, frames, times, interval, start_paused)

    # ---- on screen, plain looping animation ----
    fig, update, frames = _build_animation_figure(
        x, times, U_det, U_stoch, xi, clock_rates,
        path_index, show_all, frame_step, reserve_bottom=False)
    return FuncAnimation(fig, update, frames=frames, interval=interval,
                         blit=False, repeat=True)