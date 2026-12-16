from nbody.physics import accelerations


def euler(pos, vel, mass, dt, accel=accelerations):
    """Forward (explicit) Euler. Both updates use the OLD state:
        x_{n+1} = x_n + dt * v_n
        v_{n+1} = v_n + dt * a(x_n)
    Returns (new_pos, new_vel); inputs are not modified.
    """
    a = accel(pos, mass)
    new_pos = pos + dt * vel
    new_vel = vel + dt * a
    return new_pos, new_vel