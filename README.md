# Interactive N-Body Gravity Simulator

A real-time gravitational N-body simulator in Python (NumPy + Pygame) with four
switchable time integrators, live conservation-law diagnostics, and a headless
numerical study that measures **why** symplectic integrators beat Euler.

![Figure-eight three-body orbit](figures/screenshot_figure_eight.png)

**Highlights**

- Vectorised O(N²) gravity with Plummer softening: **~65× faster** than the reference loop implementation.
- Forward Euler, Symplectic Euler, Velocity Verlet and RK4, **switchable live**. The HUD shows each one's energy and angular-momentum drift in real time.
- Measured convergence orders **0.99 / 1.00 / 2.00 / 3.94** (theory 1 / 1 / 2 / 4), plus energy-drift and work-precision studies.
- Click-and-drag to launch bodies, momentum-conserving collisions, pan/zoom camera, trails, and four presets including the Chenciner–Montgomery figure-eight.
- 35 unit tests. They check physics against hand calculations, force against the gradient of the potential (by finite differences), conservation laws, convergence orders, and that the figure-eight is periodic.

---

## Quick start

Requires Python 3.11+ (developed on 3.15).

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python main.py                                # interactive simulator
python -m pytest -v                           # run the test suite
python -m analysis.integrator_study           # regenerate the figures below
```

The project uses [`pygame-ce`](https://pyga.me/), the maintained community
edition of Pygame. It ships wheels for new Python versions; the original
`pygame` 2.6.1 does not build on Python 3.15. The code still does `import pygame`.

## Controls

| Input | Action |
|---|---|
| **1 – 4** | Scenario: two-body orbit, sun + planets, figure-eight, galaxy collision |
| **Left-drag** | Place a body; the drag arrow sets its velocity |
| **Mouse wheel** | Zoom about the cursor |
| **Right-drag** / **WASD** | Pan |
| **I** | Cycle integrator (Euler → Symplectic Euler → Verlet → RK4) |
| **Space** / **N** | Pause / single physics step while paused |
| **↑ / ↓** | Speed ×2 / ×½ (more steps per frame; **dt never changes**) |
| **R** | Reset current scenario |
| **T** / **C** | Toggle / clear trails |

---

## Physics

Each body obeys $\dot{\mathbf x}_i = \mathbf v_i$, $\dot{\mathbf v}_i = \mathbf a_i$ with softened Newtonian gravity

$$
\mathbf a_i = G\sum_{j\ne i}\frac{m_j\,(\mathbf x_j-\mathbf x_i)}{\left(|\mathbf x_j-\mathbf x_i|^2+\varepsilon^2\right)^{3/2}},
\qquad
U = -G\sum_{i<j}\frac{m_i m_j}{\sqrt{|\mathbf x_j-\mathbf x_i|^2+\varepsilon^2}} .
$$

- **Units.** Simulation units with $G = 1$ and softening $\varepsilon = 1$.
- **Softening.** Removes the $r \to 0$ singularity. The energy diagnostic uses the *same* softened potential, so the force is exactly $-\nabla U$; `test_force_is_minus_gradient_of_potential` verifies this numerically. Otherwise the HUD would report a fake "error" even for a perfect integrator.
- **Diagnostics.** Total energy $E$, linear momentum $\mathbf P$ and angular momentum $L$ are conserved by the exact dynamics. Their drift is therefore a direct measure of numerical error. Placing a body or a collision genuinely changes $E$, so both reset the baseline.
- **Collisions.** Bodies with $|\mathbf x_i - \mathbf x_j| < R_i + R_j$ (where $R \propto m^{1/3}$) merge at their centre of mass with the centre-of-mass velocity. This is perfectly inelastic: mass and momentum are conserved exactly, and the kinetic energy of the relative motion is lost.

## Integrators

| Method | Update | Order | Force evals / step | Symplectic |
|---|---|---|---|---|
| Forward Euler | $x' = x + h v,\; v' = v + h a(x)$ | 1 | 1 | no |
| Symplectic Euler | $v' = v + h a(x),\; x' = x + h v'$ | 1 | 1 | **yes** |
| Velocity Verlet | half kick, drift, half kick | 2 | 2* | **yes** |
| RK4 | classic 4-stage Runge–Kutta on $(x, v)$ | 4 | 4 | no |

\* A production code caches $a(x_{n+1})$ for the next step (1 eval/step). This code keeps every integrator a pure function, so it doesn't cache.

All integrators share one signature, `step(pos, vel, mass, dt, accel) -> (pos, vel)`, and never mutate their inputs. The app, the tests and the analysis script use them interchangeably.

---

## Results

All three figures come from `analysis/integrator_study.py` on an eccentric two-body orbit.

### 1. Energy error: bounded vs. drifting

![Energy drift](figures/energy_drift.png)

At the same `dt = 0.5` over 40 orbits:

- **Forward Euler** jumps at every pericentre passage and reaches 90 % error.
- **Symplectic Euler** and **Velocity Verlet** spike at pericentre and then *return*. Their error is bounded (peaks of 2 % and 0.07 %) and does not grow with time. This is the signature of a symplectic method, which exactly conserves a nearby "shadow" Hamiltonian.
- **RK4** is far more accurate per step, but its error ratchets upward every orbit. It is still smaller after 40 orbits, but it grows linearly while Verlet's never does.

### 2. Convergence order

![Convergence](figures/convergence.png)

The global position error scales as $\Delta t^p$. The measured slopes, **p = 0.99, 1.00, 2.00, 3.94**, match theory. RK4 flattens at about $10^{-12}$, the float64 round-off floor, so the fit only uses points above it.

Two pitfalls came up while building this study, and the script documents both:

- Measured over several orbits, Forward Euler's error **saturates** at the size of the orbit and never reaches its asymptotic regime (apparent p ≈ 0.5).
- Measured at a **whole number of orbits**, Symplectic Euler's first-order error cancels by symmetry and it falsely looks second-order (p ≈ 2.0).

The fix is a short, non-periodic window (0.3 orbits).

### 3. Work–precision

![Work-precision](figures/work_precision.png)

Plotting error against *cost* (force evaluations) is the fair comparison. To reach a position error below $10^{-4}$:

| Method | Force evaluations |
|---|---|
| RK4 | 100 |
| Velocity Verlet | 800 |
| Either Euler | not reached within 3,200 |

**Takeaway:** RK4 is best for short, high-accuracy integrations. Symplectic methods like Verlet are the right choice for long-term dynamics, because their energy error stays bounded however long you run. That is why they are the standard in celestial mechanics and molecular dynamics.

![Galaxy collision](figures/screenshot_galaxy.png)

---

## Design decisions

- **Pure physics core.** `state`, `physics`, `integrators`, `presets`, `collisions`, `camera` and `trails` never import Pygame. The headless study and the tests reuse exactly the code the app runs.
- **Fixed timestep with an accumulator.** Real frame time is banked and paid out in fixed `dt` steps, capped to avoid the "spiral of death". Results are reproducible and independent of frame rate. Changing the speed changes how many steps run per frame, never `dt`, so watching faster never changes the accuracy.
- **Structure of arrays.** Positions, velocities and masses are `(N, 2)`, `(N, 2)` and `(N,)` NumPy arrays. Pairwise interactions come from broadcasting `(N, 1, 2) - (1, N, 2)`.
- **World coordinates everywhere.** The drag start, trails and bodies are all stored in world units. The camera converts to pixels only at draw time, so pan and zoom needed no changes elsewhere.
- **Ring-buffer trails.** A single `(T, N, 2)` array gives O(1) appends and lets one vectorised call transform every trail point. Trail columns are widened when bodies are added and removed when bodies merge.
- **Centre-of-mass frame.** Every preset is boosted so that $\mathbf P = 0$, so the system doesn't drift off screen.

## Performance

| | N = 100 | N = 300 |
|---|---|---|
| Python double loop | 28 ms | 259 ms |
| NumPy broadcasting | 0.45 ms | 3.9 ms |
| **Speed-up** | **62×** | **66×** |

The direct method is O(N²) in time and memory: the `(N, N, 2)` displacement array takes 16 MB at N = 1,000 and 1.6 GB at N = 10,000. The 202-body galaxy collision runs at about 11 ms per frame. Profiling showed anti-aliased trail drawing was the largest cost, so trails switch to plain lines above 50 bodies.

## Tests

```
tests/test_physics.py       vectorised == loop, total force = 0, hand-computed forces and energy,
                            force = -grad U (finite differences), momentum / angular momentum
tests/test_integrators.py   momentum conserved (all), L conserved exactly (symplectic),
                            convergence order 1 / 1 / 2 / 4
tests/test_presets.py       CoM frame for every preset; figure-eight returns to its start after one period
tests/test_collisions.py    mass and momentum conservation, merge threshold, purity
tests/test_camera.py        world <-> screen round trip, y-axis up, zoom keeps the cursor point fixed, pan
tests/test_trails.py        ring-buffer order, NaN history for new bodies, column removal
```

## Project structure

```
main.py                      entry point
nbody/
  app.py                     Pygame loop, input, HUD, drawing (the only Pygame module)
  state.py                   SimState: pos / vel / mass arrays
  physics.py                 accelerations, energy, momentum, angular momentum
  integrators.py             Euler, Symplectic Euler, Verlet, RK4 + registry
  presets.py                 scenario builders (CoM frame)
  collisions.py              momentum-conserving merges
  camera.py                  world <-> screen, zoom about cursor, pan
  trails.py                  ring-buffer trail history
analysis/integrator_study.py headless study -> figures/
tests/                       pytest suite
```

## Future work

- **Barnes–Hut tree** for O(N log N) forces, benchmarked against the direct sum.
- Force caching in Velocity Verlet (1 evaluation per step).
- Adaptive or individual timesteps, so close encounters get small steps and everything else large ones.
- Higher-order symplectic integrators (Yoshida 4th order) to complete the work–precision picture.

## References

- C. Moore, *Braids in classical dynamics*, Phys. Rev. Lett. 70 (1993).
- A. Chenciner & R. Montgomery, *A remarkable periodic solution of the three-body problem in the case of equal masses*, Annals of Mathematics 152 (2000).
- E. Hairer, C. Lubich & G. Wanner, *Geometric Numerical Integration*, Springer (2006).
- H. C. Plummer, *On the problem of distribution in globular star clusters*, MNRAS 71 (1911).
