# Interactive N-Body Gravity Simulator

A real-time gravitational N-body simulator in Python (NumPy + Pygame) with four
switchable time integrators, live conservation-law diagnostics, and a headless
numerical study that measures **why** symplectic integrators beat Euler.

![Figure-eight three-body orbit](figures/screenshot_figure_eight.png)

**Highlights**

- Vectorised O(N²) gravity with Plummer softening: **~65× faster** than the reference loop implementation.
- **Vectorised Barnes–Hut tree code** (O(N log N)): **20× faster than the direct sum at N = 8,000**, with a controllable force error that scales as θ² (measured exponent 2.2).
- Forward Euler, Symplectic Euler, Velocity Verlet and RK4, **switchable live**. The HUD shows each one's energy and angular-momentum drift in real time.
- Measured convergence orders **0.99 / 1.00 / 2.00 / 3.94** (theory 1 / 1 / 2 / 4), plus energy-drift and work-precision studies.
- Click-and-drag to launch bodies, momentum-conserving collisions, pan/zoom camera, trails, and four presets including the Chenciner–Montgomery figure-eight.
- 52 unit tests. They check physics against hand calculations, force against the gradient of the potential (by finite differences), conservation laws, convergence orders, that the figure-eight is periodic, that Barnes–Hut at θ = 0 equals the direct sum exactly, and that its error follows the θ² law.

---

## Quick start

Requires Python 3.11+ (developed on 3.15).

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python main.py                                # interactive simulator
python -m pytest -v                           # run the test suite
python -m analysis.integrator_study           # integrator figures
python -m analysis.barnes_hut_benchmark       # Barnes–Hut figures
```

The project uses [`pygame-ce`](https://pyga.me/), the maintained community
edition of Pygame. It ships wheels for new Python versions; the original
`pygame` 2.6.1 does not build on Python 3.15. The code still does `import pygame`.

## Controls

| Input | Action |
|---|---|
| **1 – 5** | Scenario: two-body orbit, sun + planets, figure-eight, galaxy collision, big galaxy collision (1,002 bodies) |
| **B** | Toggle forces: direct sum ↔ Barnes–Hut (θ = 0.5) |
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
- **Collisions.** Bodies with $|\mathbf x_i - \mathbf x_j| < R_i + R_j$ (where $R \propto m^{1/3}$) merge at their centre of mass with the centre-of-mass velocity. This is perfectly inelastic: mass and momentum are conserved exactly, and the kinetic energy of the relative motion is lost. Candidate pairs come from **sweep and prune**: sort by x, and only bodies within $2R_{max}$ in x can touch. That keeps the check exact at about 1.5 ms for 1,002 bodies, versus about 25 ms all-pairs.
- **Known modelling limitation.** In the galaxy presets the stars' collision radius is large compared with their spacing. Neighbouring stars on slightly different circular orbits slowly overtake each other and stick (a classic "sticky particle" artefact), so many star–star merges occur. The direct sum and Barnes–Hut agree on this (448 vs 461 merges by t = 200), so it comes from the collision model, not the numerics.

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

## Barnes–Hut tree code (O(N log N))

Distant groups of bodies are replaced by a single point mass at their centre of mass. Space is recursively split into a **quadtree** (leaves hold ≤ 8 bodies), and a group is accepted when

$$\frac{\text{side}}{d} < \theta ,$$

where $d$ is the distance from the group's centre of mass to the nearest point of the target leaf's box.

**Implementation: why it is fast in Python.** A textbook per-body recursive walk would be about 100× slower in pure Python and would lose to the NumPy direct sum. Instead:

- **Tree order.** Bodies are reordered so every node owns a *contiguous slice*. A leaf's bodies are then a NumPy slice.
- **Group walk, vectorised across leaves.** Each *leaf* walks the tree for all its bodies at once, and every leaf walks *simultaneously*. The frontier is an array of (leaf, node) pairs, each classified as accept, direct, or open with array operations. The only Python loop is over tree depth (about 15 levels).
- **Scatter-add.** Far-field and near-field contributions are expanded into per-body pair lists (`np.repeat` and cumsum arithmetic) and accumulated with `np.bincount`.

![Barnes-Hut scaling](figures/bh_scaling.png)

| N | Direct | Barnes–Hut (θ = 0.5) | Speed-up |
|---|---|---|---|
| 1,000 | 45 ms | 20 ms | 2.2× |
| 2,000 | 177 ms | 44 ms | 4.0× |
| 4,000 | 749 ms | 97 ms | 7.7× |
| 8,000 | 4,372 ms | 215 ms | **20×** |
| 32,000 | (needs 16 GB) | 1,057 ms | — |

Fitted slopes: direct **1.99** (theory 2), Barnes–Hut **1.13** (theory ~1). At N = 8,000 the direct sum sits above its N² line because its `(N, N, 2)` temporaries exceed 1 GB and it becomes memory-bound. The crossover is at N ≈ 350.

![Barnes-Hut accuracy](figures/bh_accuracy.png)

**Accuracy.** The median force error is 0.9 % at θ = 0.5 and falls as **θ^2.2**. This matches theory for a monopole expansion: about the centre of mass the dipole term vanishes, so the leading error is the quadrupole $\sim(s/d)^2$. θ trades accuracy for speed: θ = 0.15 gives 0.06 % error at 4.4× the cost of θ = 0.5.

**Trade-offs worth knowing.**
- **Momentum.** Barnes–Hut does not conserve momentum exactly, because body A may see body B's *group* while B sees A *individually*, so the forces are no longer equal and opposite. You can see it in the HUD: $|\mathbf P|$ grows to about $10^{-1}$ instead of staying at $10^{-12}$.
- **Live app.** With 1,002 bodies, the app runs at about 5 FPS with the direct sum and about 10 FPS with Barnes–Hut. Above 500 bodies, trails are switched off and the O(N²) energy diagnostic is refreshed every 15 frames.

![Big galaxy collision with Barnes-Hut](figures/screenshot_big_galaxy.png)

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
tests/test_collisions.py    mass and momentum conservation, merge threshold, purity,
                            sweep-and-prune == all-pairs
tests/test_camera.py        world <-> screen round trip, y-axis up, zoom keeps the cursor point fixed, pan
tests/test_trails.py        ring-buffer order, NaN history for new bodies, column removal
tests/test_barnes_hut.py    tree invariants (mass sums, bodies in boxes), theta = 0 == direct sum,
                            error < 1.5 % at theta = 0.5, error ~ theta^2 scaling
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
  barnes_hut.py              quadtree + vectorised Barnes–Hut forces
analysis/integrator_study.py    integrator study -> figures/
analysis/barnes_hut_benchmark.py Barnes–Hut scaling + accuracy -> figures/
tests/                       pytest suite
```

## Future work

- Quadrupole moments in the Barnes–Hut nodes (error ~θ³ at little extra cost), and rebuilding the tree less often than every force evaluation.
- A capture criterion for collisions (merge only if the pair is gravitationally bound) to remove the sticky-particle artefact.
- Force caching in Velocity Verlet (1 evaluation per step).
- Adaptive or individual timesteps, so close encounters get small steps and everything else large ones.
- Higher-order symplectic integrators (Yoshida 4th order) to complete the work–precision picture.

## References

- C. Moore, *Braids in classical dynamics*, Phys. Rev. Lett. 70 (1993).
- A. Chenciner & R. Montgomery, *A remarkable periodic solution of the three-body problem in the case of equal masses*, Annals of Mathematics 152 (2000).
- E. Hairer, C. Lubich & G. Wanner, *Geometric Numerical Integration*, Springer (2006).
- J. Barnes & P. Hut, *A hierarchical O(N log N) force-calculation algorithm*, Nature 324 (1986).
- H. C. Plummer, *On the problem of distribution in globular star clusters*, MNRAS 71 (1911).
