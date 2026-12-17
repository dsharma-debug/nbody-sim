"""Benchmark: direct O(N^2) summation vs Barnes-Hut.

Saves two figures to figures/:
  bh_scaling.png    force-evaluation time vs N (log-log) with fitted slopes
  bh_accuracy.png   force error and time vs the opening angle theta

Run from the project root:
    python -m analysis.barnes_hut_benchmark
"""

import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt            # noqa: E402
import numpy as np                         # noqa: E402

from nbody.barnes_hut import accelerations_bh                      # noqa: E402
from nbody.physics import accelerations                            # noqa: E402

FIG_DIR = Path(__file__).resolve().parent.parent / "figures"
DIRECT_COLOR, BH_COLOR = "#d1495b", "#00798c"


def bodies(n, seed=0):
    """A Gaussian blob of equal-mass bodies: clustered, like a real star system."""
    rng = np.random.default_rng(seed)
    return rng.normal(0.0, 100.0, size=(n, 2)), np.ones(n)


def best_time(f, repeats):
    """Minimum wall time over a few runs: the least noisy estimate of the true cost."""
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        f()
        times.append(time.perf_counter() - t0)
    return min(times)


def scaling_study():
    direct_n = np.array([250, 500, 1000, 2000, 4000, 8000])
    bh_n = np.array([250, 500, 1000, 2000, 4000, 8000, 16000, 32000])
    print("[1] Time per force evaluation (theta = 0.5)")
    t_direct = []
    for n in direct_n:
        pos, mass = bodies(n)
        t_direct.append(best_time(lambda: accelerations(pos, mass), 3 if n <= 2000 else 1))
    t_bh = []
    for n in bh_n:
        pos, mass = bodies(n)
        t_bh.append(best_time(lambda: accelerations_bh(pos, mass, theta=0.5), 3))
    t_direct, t_bh = np.array(t_direct), np.array(t_bh)
    for n, t in zip(bh_n, t_bh):
        td = t_direct[direct_n == n]
        direct_txt = f"{1000 * td[0]:9.1f} ms" if len(td) else "        n/a"
        ratio = f"{td[0] / t:6.1f}x" if len(td) else ""
        print(f"    N = {n:6d}   direct {direct_txt}   Barnes-Hut {1000 * t:8.1f} ms   {ratio}")

    # Asymptotic slopes from the larger N (small N is dominated by fixed overheads).
    # Direct: fit 1000-4000 only. At N = 8000 its (N, N, 2) temporaries exceed
    # 1 GB and it becomes memory-bound, so that point sits ABOVE the N^2 line.
    fit = (direct_n >= 1000) & (direct_n <= 4000)
    s_direct = np.polyfit(np.log(direct_n[fit]), np.log(t_direct[fit]), 1)[0]
    s_bh = np.polyfit(np.log(bh_n[-4:]), np.log(t_bh[-4:]), 1)[0]
    print(f"    fitted slope: direct {s_direct:.2f} (theory 2),  "
          f"Barnes-Hut {s_bh:.2f} (theory ~1, N log N)")

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.loglog(direct_n, 1000 * t_direct, "o-", color=DIRECT_COLOR,
              label=f"direct sum  (slope {s_direct:.2f})")
    ax.loglog(bh_n, 1000 * t_bh, "o-", color=BH_COLOR,
              label=f"Barnes-Hut θ=0.5  (slope {s_bh:.2f})")
    ax.annotate("memory-bound:\n(N,N,2) arrays > 1 GB", (direct_n[-1], 1000 * t_direct[-1]),
                xytext=(-150, -10), textcoords="offset points", fontsize=8, alpha=0.7,
                arrowprops=dict(arrowstyle="->", alpha=0.5))
    ax.set_xlabel("number of bodies N")
    ax.set_ylabel("time per force evaluation (ms)")
    ax.set_title("Direct O(N²) vs Barnes-Hut O(N log N)")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "bh_scaling.png", dpi=150)
    plt.close(fig)


def accuracy_study(n=4000):
    pos, mass = bodies(n, seed=1)
    exact = accelerations(pos, mass)
    norm = np.linalg.norm(exact, axis=1)
    thetas = np.array([0.15, 0.25, 0.35, 0.5, 0.7, 1.0])
    med, p99, times = [], [], []
    print(f"\n[2] Accuracy vs theta (N = {n}, reference = direct sum)")
    for th in thetas:
        approx = accelerations_bh(pos, mass, theta=th)
        err = np.linalg.norm(approx - exact, axis=1) / norm
        med.append(np.median(err))
        p99.append(np.percentile(err, 99))
        times.append(best_time(lambda: accelerations_bh(pos, mass, theta=th), 3))
        print(f"    theta {th:4.2f}: median error {med[-1]:.2e}   99th pct {p99[-1]:.2e}   "
              f"{1000 * times[-1]:6.1f} ms")
    slope = np.polyfit(np.log(thetas), np.log(med), 1)[0]
    print(f"    error ~ theta^{slope:.2f}  (monopole theory: 2)")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
    ax1.loglog(thetas, med, "o-", color=BH_COLOR, label="median")
    ax1.loglog(thetas, p99, "s--", color=BH_COLOR, alpha=0.6, label="99th percentile")
    ax1.loglog(thetas, med[3] * (thetas / thetas[3]) ** 2, "k:", alpha=0.5, label="θ² reference")
    ax1.set_xlabel("opening angle θ")
    ax1.set_ylabel("relative force error")
    ax1.set_title(f"Force error vs θ (fitted slope {slope:.2f})")
    ax1.grid(True, which="both", alpha=0.25)
    ax1.legend(frameon=False)
    ax2.plot(thetas, 1000 * np.array(times), "o-", color=BH_COLOR)
    ax2.set_xlabel("opening angle θ")
    ax2.set_ylabel("time per force evaluation (ms)")
    ax2.set_title(f"Cost vs θ (N = {n})")
    ax2.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "bh_accuracy.png", dpi=150)
    plt.close(fig)


def main():
    FIG_DIR.mkdir(exist_ok=True)
    scaling_study()
    accuracy_study()
    print(f"\nFigures saved in {FIG_DIR}")


if __name__ == "__main__":
    main()
