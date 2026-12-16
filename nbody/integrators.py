"""Time integrators for dx/dt = v, dv/dt = a(x).

Every integrator has the same signature:
    step(pos, vel, mass, dt, accel=accelerations) -> (new_pos, new_vel)
They are pure functions: inputs are never modified. That lets the app,
the tests and the headless analysis script all share them.
"""

from nbody.physics import accelerations


def euler(pos, vel, mass, dt, accel=accelerations):
    """Forward (explicit) Euler. Both updates use the OLD state:
        x_{n+1} = x_n + dt * v_n
        v_{n+1} = v_n + dt * a(x_n)
    Order 1. Not symplectic: energy drifts steadily.
    Returns (new_pos, new_vel); inputs are not modified.
    """
    a = accel(pos, mass)
    new_pos = pos + dt * vel
    new_vel = vel + dt * a
    return new_pos, new_vel


def symplectic_euler(pos, vel, mass, dt, accel=accelerations):   # STEP 9
    """Symplectic (semi-implicit) Euler: kick, then drift with the NEW velocity.
        v_{n+1} = v_n + dt * a(x_n)
        x_{n+1} = x_n + dt * v_{n+1}
    Order 1, but symplectic: energy error stays bounded instead of growing.
    1 force evaluation per step.
    """
    new_vel = vel + dt * accel(pos, mass)
    new_pos = pos + dt * new_vel
    return new_pos, new_vel


def velocity_verlet(pos, vel, mass, dt, accel=accelerations):    # STEP 9
    """Velocity Verlet (kick-drift-kick leapfrog):
        v_half  = v_n + dt/2 * a(x_n)
        x_{n+1} = x_n + dt * v_half
        v_{n+1} = v_half + dt/2 * a(x_{n+1})
    Order 2, symplectic and time-reversible. The workhorse of N-body codes.
    2 force evaluations here; a production code caches a(x_{n+1}) for the
    next step's first kick, making it 1 per step.
    """
    v_half = vel + 0.5 * dt * accel(pos, mass)
    new_pos = pos + dt * v_half
    new_vel = v_half + 0.5 * dt * accel(new_pos, mass)
    return new_pos, new_vel


def rk4(pos, vel, mass, dt, accel=accelerations):                # STEP 9
    """Classic 4th-order Runge-Kutta on the state y = (x, v), y' = (v, a(x)).
    Order 4: tiny error per step, but NOT symplectic, so energy still drifts
    slowly over long runs. 4 force evaluations per step.
    """
    k1x, k1v = vel, accel(pos, mass)
    k2x, k2v = vel + 0.5 * dt * k1v, accel(pos + 0.5 * dt * k1x, mass)
    k3x, k3v = vel + 0.5 * dt * k2v, accel(pos + 0.5 * dt * k2x, mass)
    k4x, k4v = vel + dt * k3v, accel(pos + dt * k3x, mass)
    new_pos = pos + dt / 6 * (k1x + 2 * k2x + 2 * k3x + k4x)
    new_vel = vel + dt / 6 * (k1v + 2 * k2v + 2 * k3v + k4v)
    return new_pos, new_vel


# STEP 9: ordered registry, used by the app's I key and by the analysis script.
INTEGRATORS = [
    ("Forward Euler", euler),
    ("Symplectic Euler", symplectic_euler),
    ("Velocity Verlet", velocity_verlet),
    ("RK4", rk4),
]
