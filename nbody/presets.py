"""Preset scenarios. Each builder returns (pos, vel, mass) as NumPy arrays,
already shifted to the centre-of-mass frame (CoM at origin, total momentum 0).
Pure NumPy, no pygame: the analysis script can use them too.
"""

import numpy as np

from nbody.physics import G


def to_com_frame(pos, vel, mass):
    """Put the centre of mass at the origin and make the total momentum zero."""
    total = mass.sum()
    pos = pos - (mass @ pos) / total
    vel = vel - (mass @ vel) / total
    return pos, vel, mass


def circular_speed(central_mass, r):
    """Speed of a circular orbit of radius r around a (much heavier) mass: sqrt(GM/r)."""
    return np.sqrt(G * central_mass / r)


def two_body():
    """Two equal stars on an eccentric (elliptical) mutual orbit."""
    m, d = 500.0, 120.0                     # each mass, starting separation
    v_circ = np.sqrt(G * m / (2 * d))       # each star's speed for a CIRCULAR orbit
    v = 0.75 * v_circ                       # slower than circular -> ellipse
    pos = np.array([[-d / 2, 0.0], [d / 2, 0.0]])
    vel = np.array([[0.0, -v], [0.0, v]])   # opposite directions: counterclockwise
    return to_com_frame(pos, vel, np.array([m, m]))


def sun_and_planets():
    """A heavy sun and four light planets on circular orbits."""
    sun = 1000.0
    radii = np.array([60.0, 100.0, 160.0, 250.0])
    masses = np.array([0.5, 1.0, 3.0, 10.0])
    angles = np.array([0.0, 2.0, 4.0, 1.0])            # starting angles (radians)
    unit = np.column_stack([np.cos(angles), np.sin(angles)])
    tangent = np.column_stack([-np.sin(angles), np.cos(angles)])   # 90 deg ahead: CCW
    pos = np.vstack([[0.0, 0.0], radii[:, None] * unit])
    vel = np.vstack([[0.0, 0.0], circular_speed(sun, radii)[:, None] * tangent])
    return to_com_frame(pos, vel, np.concatenate([[sun], masses]))


def figure_eight():
    """Three equal masses chasing each other along one figure-eight curve.

    Initial conditions from Chenciner & Montgomery (2000), found numerically by
    Moore (1993), in units G = m = 1 with period T' = 6.3259. We rescale to our
    units with length L and mass M: positions * L, velocities * sqrt(GM/L),
    so the period becomes T' * sqrt(L^3 / (GM)) ~ 200 time units.
    """
    L, M = 100.0, 1000.0
    x1 = np.array([0.97000436, -0.24308753])
    v3 = np.array([-0.93240737, -0.86473146])
    pos = L * np.array([x1, -x1, [0.0, 0.0]])
    vel = np.sqrt(G * M / L) * np.array([-v3 / 2, -v3 / 2, v3])
    return to_com_frame(pos, vel, np.full(3, M))


def galaxy_collision(n_stars=100, seed=0):
    """Two 'galaxies' (heavy core + disk of light stars) on a collision course.

    Stars are so light that the disks barely pull on anything: the drama comes
    from the two cores' tides tearing the disks apart. One disk spins with its
    orbit, the other against it, so their tails look different.
    """
    rng = np.random.default_rng(seed)       # seeded: same galaxies every time
    core, star = 1000.0, 0.01
    pos_parts, vel_parts, mass_parts = [], [], []
    for center, bulk_vel, spin in [((-220.0, -70.0), (0.9, 0.0), 1.0),
                                   ((220.0, 70.0), (-0.9, 0.0), -1.0)]:
        center, bulk_vel = np.array(center), np.array(bulk_vel)
        r = rng.uniform(30.0, 90.0, n_stars)
        theta = rng.uniform(0.0, 2 * np.pi, n_stars)
        unit = np.column_stack([np.cos(theta), np.sin(theta)])
        tangent = np.column_stack([-np.sin(theta), np.cos(theta)])
        pos_parts += [center[None, :], center + r[:, None] * unit]
        vel_parts += [bulk_vel[None, :],
                      bulk_vel + spin * circular_speed(core, r)[:, None] * tangent]
        mass_parts += [[core], np.full(n_stars, star)]
    return to_com_frame(np.vstack(pos_parts), np.vstack(vel_parts), np.concatenate(mass_parts))


# Number keys 1-4 pick these. (name, builder, camera scale in pixels per world unit)
PRESETS = [
    ("Two-body orbit", two_body, 2.5),
    ("Sun + planets", sun_and_planets, 1.4),
    ("Figure-eight (3-body)", figure_eight, 2.5),
    ("Galaxy collision", galaxy_collision, 1.2),
]


def big_galaxy_collision():                                        # STEP 13c
    """The galaxy collision with 500 stars per galaxy (1002 bodies).
    Too slow for smooth direct summation: press B in the app for Barnes-Hut."""
    return galaxy_collision(n_stars=500, seed=1)


PRESETS.append(("Big galaxy collision", big_galaxy_collision, 1.2))   # STEP 13c: key 5
