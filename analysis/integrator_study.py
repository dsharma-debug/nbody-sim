"""Headless integrator study: WHY Velocity Verlet beats Euler.

Runs the same physics core as the interactive app (no pygame) and saves three
figures to figures/:

  1. energy_drift.png      relative energy error vs time, same dt for all methods
  2. convergence.png       global position error vs dt (log-log) -> order p
  3. work_precision.png    error vs force evaluations: accuracy per unit of cost

Run from the project root:
    python -m analysis.integrator_study
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")                      # render to files, never open a window
import matplotlib.pyplot as plt            # noqa: E402  (must come after use())
import numpy as np                         # noqa: E402

from nbody.integrators import INTEGRATORS, rk4                     # noqa: E402
from nbody.physics import total_energy                             # noqa: E402
from nbody.presets import two_body                                 # noqa: E402

FIG_DIR = Path(__file__).resolve().parent.parent / "figures"
FORCE_EVALS = {"Forward Euler": 1, "Symplectic Euler": 1, "Velocity Verlet": 2, "RK4": 4}
ORDER = {"Forward Euler": 1, "Symplectic Euler": 1, "Velocity Verlet": 2, "RK4": 4}
COLORS = {"Forward Euler": "#d1495b", "Symplectic Euler": "#edae49",
          "Velocity Verlet": "#00798c", "RK4": "#30638e"}


def integrate(step, pos, vel, mass, dt, n_steps, record_every=0):
    """Advance n_steps. If record_every > 0, also return energy samples (t, E)."""
    times, energies = [], []
    for k in range(n_steps):
        if record_every and k % record_every == 0:
            times.append(k * dt)
            energies.append(total_energy(pos, vel, mass))
        pos, vel = step(pos, vel, mass, dt)
    return pos, vel, np.array(times), np.array(energies)


def orbital_period(pos, vel, mass):
    """Kepler's third law for the two-body problem: T = 2*pi*sqrt(a^3 / (G M)).
    Semi-major axis a from the vis-viva energy: E_rel = -G M / (2a)."""
    total = mass.sum()
    r = np.linalg.norm(pos[1] - pos[0])
    v = np.linalg.norm(vel[1] - vel[0])
    a = 1.0 / (2.0 / r - v**2 / total)          # G = 1
    return 2 * np.pi * np.sqrt(a**3 / total)


def energy_drift_study(dt=0.5, n_orbits=40):
    pos0, vel0, mass = two_body()
    period = orbital_period(pos0, vel0, mass)
    n_steps = int(n_orbits * period / dt)
    e0 = total_energy(pos0, vel0, mass)
    fig, ax = plt.subplots(figsize=(8, 4.8))
    print(f"\n[1] Energy drift: eccentric two-body, dt = {dt}, {n_orbits} orbits "
          f"(period {period:.1f}, {n_steps} steps)")
    for name, step in INTEGRATORS:
        _, _, t, e = integrate(step, pos0, vel0, mass, dt, n_steps, record_every=5)
        rel = np.abs((e - e0) / e0)
        rel[rel == 0] = np.nan                   # log axis cannot show exact zeros
        ax.semilogy(t / period, rel, color=COLORS[name], lw=1.2, label=name)
        print(f"    {name:17s} final |dE/E| = {rel[-1]:.2e}   max = {np.nanmax(rel):.2e}")
    ax.set_xlabel("time (orbits)")
    ax.set_ylabel("relative energy error |ΔE / E₀|")
    ax.set_title(f"Energy error over {n_orbits} orbits (same dt = {dt})")
    ax.grid(True, which="major", alpha=0.3)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "energy_drift.png", dpi=150)
    plt.close(fig)


def convergence_study(n_orbits=0.3):
    """Global error vs dt over a SHORT, NON-PERIODIC window.

    Two traps this avoids (both found while building this script):
    - Over several orbits Forward Euler's error saturates at the size of the
      orbit, so it never reaches its asymptotic O(dt) regime.
    - Measured at a whole number of orbits, Symplectic Euler's first-order
      error cancels and it falsely looks second order.
    """
    pos0, vel0, mass = two_body()
    t_end = n_orbits * orbital_period(pos0, vel0, mass)
    dts = t_end / np.array([25, 50, 100, 200, 400, 800, 1600, 3200])   # exact divisors of t_end
    ref_steps = 64000
    ref_pos, *_ = integrate(rk4, pos0, vel0, mass, t_end / ref_steps, ref_steps)
    results = {}
    print(f"\n[2] Convergence: position error after {n_orbits} orbits vs dt "
          f"(reference: RK4 with {ref_steps} steps)")
    for name, step in INTEGRATORS:
        errs = []
        for dt in dts:
            pos, *_ = integrate(step, pos0, vel0, mass, dt, round(t_end / dt))
            errs.append(np.max(np.abs(pos - ref_pos)))
        errs = np.array(errs)
        # Fit log(err) = p log(dt) + c, using only points above the float64
        # round-off floor (~1e-12 here), where RK4's error stops shrinking.
        ok = errs > 1e-10
        p = np.polyfit(np.log(dts[ok]), np.log(errs[ok]), 1)[0]
        results[name] = (dts, errs, p)
        print(f"    {name:17s} fitted order p = {p:.2f}   (theory {ORDER[name]})")

    fig, ax = plt.subplots(figsize=(7, 5))
    for name, (d, e, p) in results.items():
        ax.loglog(d, e, "o-", color=COLORS[name], label=f"{name}  (p ≈ {p:.2f})")
    for order, style in [(1, ":"), (2, "--"), (4, "-.")]:      # reference slopes
        anchor = dts[0], results["Velocity Verlet"][1][0] * 3
        ax.loglog(dts, anchor[1] * (dts / anchor[0])**order, "k" + style, lw=0.8, alpha=0.5)
        ax.annotate(f"slope {order}", (dts[-1], anchor[1] * (dts[-1] / anchor[0])**order),
                    fontsize=8, alpha=0.6)
    ax.axhline(1e-12, color="grey", lw=0.8, alpha=0.5)
    ax.annotate("float64 round-off floor", (dts[-1], 1.6e-12), fontsize=8, alpha=0.7)
    ax.set_xlabel("timestep dt")
    ax.set_ylabel(f"max position error after {n_orbits} orbits")
    ax.set_title("Convergence: error ∝ dtᵖ")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "convergence.png", dpi=150)
    plt.close(fig)
    return results, t_end


def work_precision_plot(results, t_end):
    """Same data as the convergence plot, but x = total force evaluations.
    That is the fair comparison: RK4 costs 4 force evaluations per step."""
    fig, ax = plt.subplots(figsize=(7, 5))
    print("\n[3] Work-precision: force evaluations needed for error < 1e-4")
    for name, (d, e, _) in results.items():
        evals = FORCE_EVALS[name] * t_end / d
        ax.loglog(evals, e, "o-", color=COLORS[name], label=name)
        good = evals[e < 1e-4]
        print(f"    {name:17s} {f'{good.min():.0f}' if len(good) else 'not reached in this range'}")
    ax.set_xlabel("force evaluations (cost)")
    ax.set_ylabel("max position error after 0.3 orbits")
    ax.set_title("Work-precision: accuracy per unit of compute")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "work_precision.png", dpi=150)
    plt.close(fig)


def main():
    FIG_DIR.mkdir(exist_ok=True)
    energy_drift_study()
    results, t_end = convergence_study()
    work_precision_plot(results, t_end)
    print(f"\nFigures saved in {FIG_DIR}")


if __name__ == "__main__":
    main()
