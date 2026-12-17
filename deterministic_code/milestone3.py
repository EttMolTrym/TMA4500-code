"""KdV soliton and Zabusky-Kruskal validation for Milestone 3.

Set ``solitons`` to "1", "2", or "3", then run this file. Options 1 and 2
compare against exact soliton solutions; option 3 runs the periodic
Zabusky-Kruskal initial-value experiment.
"""

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import numpy as np
from scipy import fft

from solver import solver_linear
from solver_nonlinear import solver_nonlinear


# Choose "1" for one soliton, "2" for two solitons, or "3" for the
# Zabusky-Kruskal periodic-wave experiment.
solitons = "3"


def zabusky_kruskal_initial_condition(x):
    """Initial profile from lecture-note experiment (2.24): cos(pi*x)."""
    return np.cos(np.pi * x)

def sech2_solution(x, t, kappa, center, a=1 / 6, b=1, background=0.0):
    """One exact soliton of u_t + b*u_x + a*u_xxx + u*u_x = 0."""
    speed = b + background + 4 * a * kappa**2
    z = kappa * (x - center - speed * t)
    return background + 12 * a * kappa**2 / np.cosh(z) ** 2


def two_soliton_solution(
    x, t, kappa_fast, center_fast, kappa_slow, center_slow,
    a=1 / 6, b=1, background=0.0,
):
    """Exact two-soliton KdV solution via its tau function.

    The faster, taller soliton has ``kappa_fast > kappa_slow``.  The tau
    formula includes their nonlinear interaction and phase shifts; it is not
    the sum of two independent sech-squared profiles.
    """
    if kappa_fast <= 0 or kappa_slow <= 0:
        raise ValueError("Soliton inverse widths must be positive")
    if np.isclose(kappa_fast, kappa_slow):
        raise ValueError("The two solitons must have distinct inverse widths")

    speed_fast = b + background + 4 * a * kappa_fast**2
    speed_slow = b + background + 4 * a * kappa_slow**2
    theta_fast = 2 * kappa_fast * (
        x - center_fast - speed_fast * t
    )
    theta_slow = 2 * kappa_slow * (
        x - center_slow - speed_slow * t
    )
    interaction = ((kappa_fast - kappa_slow) / (kappa_fast + kappa_slow)) ** 2

    # Compute (log(tau))_xx as the variance of the exponential slopes under
    # normalized tau weights. This form avoids overflow for large exponents.
    log_terms = np.stack((
        np.zeros_like(x),
        theta_fast,
        theta_slow,
        np.log(interaction) + theta_fast + theta_slow,
    ))
    slopes = np.array((
        0.0,
        2 * kappa_fast,
        2 * kappa_slow,
        2 * (kappa_fast + kappa_slow),
    ))[:, None]
    shifted_terms = log_terms - np.max(log_terms, axis=0, keepdims=True)
    weights = np.exp(shifted_terms)
    weights /= np.sum(weights, axis=0, keepdims=True)
    mean_slope = np.sum(weights * slopes, axis=0)
    slope_variance = np.sum(weights * slopes**2, axis=0) - mean_slope**2
    return background + 12 * a * slope_variance


def exact_kdv_solution(x, t, solitons, a, b, parameters):
    """Select the requested exact one- or two-soliton reference."""
    if solitons == "1":
        return sech2_solution(
            x, t, parameters["kappa"], parameters["center"], a=a, b=b
        )
    if solitons == "2":
        return two_soliton_solution(
            x, t,
            parameters["kappa_fast"], parameters["center_fast"],
            parameters["kappa_slow"], parameters["center_slow"],
            a=a, b=b,
        )
    raise ValueError('exact soliton reference requires solitons="1" or "2"')


def run_milestone3_case(
    solitons=solitons, show_animation=False, T=None, dt=None,
    N=None, report=True,
):
    """Run a selected exact-soliton test or the Zabusky-Kruskal experiment."""
    requested_T, requested_dt, requested_N = T, dt, N
    if solitons not in ("1", "2", "3"):
        raise ValueError('solitons must be "1", "2", or "3"')

    if solitons == "1":
        L, T, dt, N = 100.0, 50.0, 0.001, 1024
        a, b = 1 / 6, 1.0
        parameters = {"kappa": 0.5, "center": 50.0}
    elif solitons == "2":
        L, T, dt, N = 100.0, 50.0, 0.001, 1024
        a, b = 1 / 6, 1.0
        # The taller soliton starts behind the smaller one and catches it
        # during the run. The large interval keeps both waves away from the
        # periodic boundary during the interaction.
        parameters = {
            "kappa_fast": 0.9,
            "center_fast": 10.0,
            "kappa_slow": 0.3,
            "center_slow": 20.0,
        }
    else:
        # Lecture-note equation (2.24): u_t + u*u_x + delta^2*u_xxx = 0,
        # u(0,x)=cos(pi*x), on the periodic interval [0, 2].
        # Stop shortly after the soliton train forms. The long-time evolution
        # eventually wraps around the periodic domain and obscures the
        # benchmark's main visual feature.
        L, T, dt, N = 2.0, 2.0, 0.0005, 2048
        # The standard Zabusky-Kruskal scaling uses delta ~= 0.022. Some
        # versions of the lecture notes print 0.22; that value is ten times
        # larger and keeps the solution far from the classical soliton train.
        delta = 0.022
        a, b = delta**2, 0.0

        parameters = {"delta": delta}

    # Allow shorter or refined runs for convergence studies and notebooks.
    if requested_T is not None:
        T = requested_T
    if requested_dt is not None:
        dt = requested_dt
    if requested_N is not None:
        N = requested_N

    Nt = int(round(T / dt))
    if Nt < 1 or not np.isclose(Nt * dt, T):
        raise ValueError("T must be a positive integer multiple of dt")

    dx = L / N
    x = np.arange(N) * dx
    times = np.arange(Nt + 1) * dt
    if solitons == "3":
        u0 = zabusky_kruskal_initial_condition(x)
    else:
        u0 = exact_kdv_solution(x, 0.0, solitons, a, b, parameters)

    linear = solver_linear(
        u0, dt / 2, L, T, N, L_op="4.5", mode="fourier"
    )
    nonlinear = solver_nonlinear(
        u0, dt, L, T, N, N_op="1", mode="fourier", dealias=True
    )

    xi = 2 * np.pi * fft.fftfreq(N, d=dx)
    u_hat = fft.fft(u0) * nonlinear.dealias_mask
    u0 = fft.ifft(u_hat).real
    numerical = np.empty((Nt + 1, N))
    numerical[0] = u0

    for n in range(Nt):
        # Strang splitting: exact linear half-step, dealiased nonlinear RK4,
        # then another exact linear half-step.
        u_hat = linear.fourier_step(u_hat, xi, a=a, b=b)
        u_hat = nonlinear.N_1_fourier_step(u_hat, xi)
        u_hat = linear.fourier_step(u_hat, xi, a=a, b=b)
        numerical[n + 1] = fft.ifft(u_hat).real

    if solitons == "3":
        # This experiment has no closed-form solution; compare its evolution
        # qualitatively and report diagnostics instead of an exact-solution error.
        exact_final = None
        final_linf = None
        final_l2 = None
    else:
        exact_final = exact_kdv_solution(x, T, solitons, a, b, parameters)
        final_error = numerical[-1] - exact_final
        final_linf = np.max(np.abs(final_error)) #/np.max(np.abs(exact_final))
        final_l2 = np.sqrt(dx * np.sum(final_error**2)) #/ np.sqrt(dx * np.sum(exact_final**2))

    mass = dx * np.sum(numerical, axis=1)
    l2_energy = dx * np.sum(numerical**2, axis=1)
    max_mass_drift = np.max(np.abs(mass - mass[0]))
    max_l2_drift = np.max(np.abs(l2_energy - l2_energy[0]))
    ux = fft.ifft(
        1j * xi[None, :] * fft.fft(numerical, axis=1), axis=1
    ).real
    minimum_slope = np.min(ux, axis=1)
    profile_change_l2 = np.sqrt(dx * np.sum((numerical[-1] - numerical[0])**2))

    if report:
        case_name = {
            "1": "one-soliton KdV validation",
            "2": "two-soliton KdV validation",
            "3": "Zabusky-Kruskal experiment",
        }[solitons]
        print(case_name)
        print(f"Grid: N={N}, L={L:g}, dt={dt:g}, T={T:g}")
        if solitons == "3":
            print(f"Dispersion parameter delta: {parameters['delta']:g}")
            print(f"Final change from initial profile (L2): {profile_change_l2:.3e}")
            print(f"Initial minimum slope: {minimum_slope[0]:.3e}")
            print(f"Most negative slope: {np.min(minimum_slope):.3e}")
        if solitons == "2":
            c_fast = b + 4 * a * parameters["kappa_fast"]**2
            c_slow = b + 4 * a * parameters["kappa_slow"]**2
            collision_estimate = (
                parameters["center_slow"] - parameters["center_fast"]
            ) / (c_fast - c_slow)
            print(f"Estimated collision time: {collision_estimate:.4f}")
        if solitons in ("1", "2"):
            print(f"Final Linf error: {final_linf:.3e}")
            print(f"Final L2 error: {final_l2:.3e}")
        print(f"Maximum mass drift: {max_mass_drift:.3e}")
        print(f"Maximum L2-energy drift: {max_l2_drift:.3e}")

    if show_animation:
        fig, ax = plt.subplots(figsize=(8, 4.5))
        numerical_line, = ax.plot(x, numerical[0], label="Numerical")
        if solitons == "3":
            exact_line, = ax.plot(
                x, u0, "--", label="Initial profile $\\cos(\\pi x)$"
            )
            case_title = "Zabusky-Kruskal experiment"
        else:
            exact_line, = ax.plot(
                x, exact_kdv_solution(x, 0.0, solitons, a, b, parameters),
                "--", label="Exact KdV solution",
            )
            case_title = f"KdV {solitons}-soliton solution"
        ax.set_xlim(0, L)
        padding = 0.08 * max(1.0, np.max(np.abs(numerical)))
        ax.set_ylim(
            np.min(numerical) - padding, np.max(numerical) + padding
        )
        ax.set_xlabel("x")
        ax.set_ylabel("u(t, x)")
        ax.legend()
        title = ax.set_title(f"{case_title}, t = 0.00")

        frame_ids = np.unique(
            np.linspace(0, Nt, min(Nt + 1, 240), dtype=int)
        )

        def update(frame_id):
            t = times[frame_id]
            numerical_line.set_ydata(numerical[frame_id])
            if solitons in ("1", "2"):
                exact_line.set_ydata(
                    exact_kdv_solution(x, t, solitons, a, b, parameters)
                )
            title.set_text(f"{case_title}, t = {t:.2f}")
            return numerical_line, exact_line, title

        animation = FuncAnimation(
            fig, update, frames=frame_ids, interval=35, blit=False,
            repeat=True,
        )
        fig._milestone3_animation = animation
        plt.tight_layout()
        plt.show()

    return {
        "x": x,
        "times": times,
        "solution": numerical,
        "linf_error": final_linf,
        "l2_error": final_l2,
        "mass_drift": max_mass_drift,
        "l2_energy_drift": max_l2_drift,
        "minimum_slope": minimum_slope,
        "profile_change_l2": profile_change_l2,
        "final_profile": numerical[-1],
    }


def time_refinement_study(solitons=solitons, dts=(0.004, 0.002, 0.001)):
    """Measure temporal order at fixed spatial resolution and final time."""
    if solitons == "3":
        raise ValueError(
            "The Zabusky-Kruskal case has no exact solution for this "
            "error-based time refinement study."
        )
    errors = []
    for dt in dts:
        result = run_milestone3_case(
            solitons=solitons, show_animation=False, dt=dt, report=False
        )
        errors.append(result["l2_error"])

    orders = [
        np.log(errors[i] / errors[i + 1])
        / np.log(dts[i] / dts[i + 1])
        for i in range(len(dts) - 1)
    ]
    print(f"Temporal refinement for the {solitons}-soliton case")
    for i, dt in enumerate(dts):
        print(f"dt={dt:g}: final L2 error={errors[i]:.3e}")
        if i < len(orders):
            print(f"  observed order to next step: {orders[i]:.3f}")
    return {"dts": dts, "errors": errors, "orders": orders}


def test_selected_milestone3_case():
    """Basic regression check for the selected Milestone 3 experiment."""
    result = run_milestone3_case(solitons=solitons, report=False)
    if solitons == "3":
        assert np.all(np.isfinite(result["final_profile"]))
        assert result["profile_change_l2"] > 1e-3
    else:
        tolerance = 5e-2
        assert np.isfinite(result["linf_error"]), "Linf error is not finite"
        assert result["linf_error"] < tolerance, (
            f"Final Linf error {result['linf_error']:.3e} "
            f"exceeds {tolerance:.1e}"
        )
    return result


if __name__ == "__main__":
    run_milestone3_case(solitons=solitons, show_animation=True)
