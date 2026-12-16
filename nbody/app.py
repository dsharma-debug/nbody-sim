import numpy as np
import pygame

from nbody.camera import Camera
from nbody.integrators import INTEGRATORS                         # STEP 9: was "euler"
from nbody.physics import angular_momentum, momentum, total_energy  # STEP 8
from nbody.state import SimState
from nbody.trails import Trails                                    # STEP 7

WIDTH, HEIGHT = 1200, 800
BG_COLOR = (10, 10, 20)
BODY_COLOR = (255, 220, 120)
TARGET_FPS = 60
PHYSICS_DT = 0.5            # fixed simulation timestep
TIME_SCALE = 60.0           # default simulation time units per real second
MAX_STEPS_PER_FRAME = 200   # cap to avoid the "spiral of death"
NEW_BODY_MASS = 5.0         # STEP 6: mass of bodies placed with the mouse
DRAG_VELOCITY_SCALE = 0.05  # STEP 6: velocity per world unit of drag
ARROW_COLOR = (120, 200, 255)  # STEP 6
TRAIL_LENGTH = 300          # STEP 7: snapshots kept per body
TRAIL_EVERY = 4             # STEP 7: record a snapshot every 4 physics steps (= 2 time units)
TRAIL_COLOR = (80, 90, 140)    # STEP 7
HUD_COLOR = (220, 220, 230)    # STEP 7
HELP_COLOR = (120, 120, 150)   # STEP 7
HELP_TEXT = ("Space: pause   N: step   R: reset   Up/Down: speed   I: integrator   "
             "T: trails   C: clear trails   Drag: add body   Esc: quit")  # STEP 7, I added in STEP 9
DEFAULT_INTEGRATOR = 2      # STEP 9: index into INTEGRATORS (2 = Velocity Verlet)


def body_radius(mass):                                             # STEP 6
    """Drawn radius in pixels: proportional to mass^(1/3), at least 2 px."""
    return np.maximum(2, 2 * np.cbrt(mass))


def relative_change(now, ref):                                     # STEP 8
    """(now - ref) / |ref| as a signed percentage string, e.g. '+0.0123 %'."""
    if abs(ref) < 1e-12:
        return "n/a"            # reference is ~0: a relative change is meaningless
    pct = 100 * (now - ref) / abs(ref)
    if abs(pct) < 0.01:         # STEP 9: tiny errors (Verlet, RK4) in scientific notation
        return f"{pct:+.2e} %"
    return f"{pct:+.4f} %"


class App:
    def __init__(self):
        pygame.init()
        self.screen = pygame.display.set_mode((WIDTH, HEIGHT))
        pygame.display.set_caption("N-Body Simulator")             # STEP 7: info moved to HUD
        self.font = pygame.font.Font(None, 22)                     # STEP 7: default font, 22 px
        self.clock = pygame.time.Clock()
        self.running = True

        self.camera = Camera(WIDTH, HEIGHT, scale=2.0)
        self.state = SimState()
        self.paused = False                 # STEP 5
        self.time_scale = TIME_SCALE        # STEP 5: current speed, changed by arrow keys
        self.drag_start = None              # STEP 6: world point where a mouse drag began
        self.trails = Trails(TRAIL_LENGTH)  # STEP 7
        self.show_trails = True             # STEP 7
        self.set_integrator(DEFAULT_INTEGRATOR)  # STEP 9: was a fixed "Forward Euler" label
        self.load_scenario()

    def set_integrator(self, index):                               # STEP 9 (new method)
        """Select INTEGRATORS[index]; wraps around so the I key can cycle."""
        self.integrator_index = index % len(INTEGRATORS)
        self.integrator_name, self.integrator = INTEGRATORS[self.integrator_index]                # STEP 5: body setup moved into its own method

    def load_scenario(self):                                       # STEP 5 (new method)
        """Clear all bodies and set up the starting ones. Used at startup and on reset."""
        self.state.clear()
        self.state.add_body([0, 0], [0, 0], 1000)         # sun
        self.state.add_body([100, 0], [0, 3.162], 1)      # inner planet, v = sqrt(1000/100)
        self.state.add_body([-250, 0], [0, -2.0], 10)     # outer planet, v = sqrt(1000/250)
        p_total = self.state.mass @ self.state.vel        # total momentum
        self.state.vel -= p_total / self.state.mass.sum() # center-of-mass frame
        self.accumulator = 0.0
        self.step_count = 0                               # STEP 7: physics steps since reset
        self.trails.clear()                               # STEP 7
        self.reset_baselines()                            # STEP 8

    def reset_baselines(self):                                     # STEP 8 (new method)
        """Remember E and L right now; the HUD shows drift relative to these."""
        s = self.state
        self.energy0 = total_energy(s.pos, s.vel, s.mass)
        self.ang_mom0 = angular_momentum(s.pos, s.vel, s.mass)

    def run(self):
        while self.running:
            frame_dt = self.clock.tick(TARGET_FPS) / 1000.0
            self.handle_events()
            self.update(frame_dt)
            self.draw()
        pygame.quit()

    def handle_events(self):
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.running = False
            elif event.type == pygame.KEYDOWN:                     # STEP 5: all key controls
                if event.key == pygame.K_ESCAPE:
                    self.running = False
                elif event.key == pygame.K_SPACE:
                    self.paused = not self.paused
                elif event.key == pygame.K_r:
                    self.load_scenario()
                elif event.key == pygame.K_UP:
                    self.time_scale = min(self.time_scale * 2, TIME_SCALE * 16)
                elif event.key == pygame.K_DOWN:
                    self.time_scale = max(self.time_scale / 2, TIME_SCALE / 16)
                elif event.key == pygame.K_n and self.paused:
                    self.step_physics()                            # single step while paused
                elif event.key == pygame.K_t:                      # STEP 7
                    self.show_trails = not self.show_trails
                elif event.key == pygame.K_c:                      # STEP 7
                    self.trails.clear()
                elif event.key == pygame.K_i:                      # STEP 9: cycle integrator
                    self.set_integrator(self.integrator_index + 1)
                    self.reset_baselines()  # measure the NEW method's drift from this moment
            elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:   # STEP 6
                self.drag_start = self.camera.screen_to_world(event.pos)
            elif event.type == pygame.MOUSEBUTTONUP and event.button == 1:     # STEP 6
                if self.drag_start is not None:
                    end = self.camera.screen_to_world(event.pos)
                    vel = (end - self.drag_start) * DRAG_VELOCITY_SCALE
                    self.state.add_body(self.drag_start, vel, NEW_BODY_MASS)
                    self.drag_start = None
                    self.reset_baselines()  # STEP 8: a new body changes E and L for real

    def update(self, frame_dt):
        if self.paused:                                            # STEP 5
            return
        self.accumulator += frame_dt * self.time_scale             # STEP 5: was TIME_SCALE
        steps = 0
        while self.accumulator >= PHYSICS_DT and steps < MAX_STEPS_PER_FRAME:
            self.step_physics()
            self.accumulator -= PHYSICS_DT
            steps += 1
        if steps == MAX_STEPS_PER_FRAME:
            self.accumulator = 0.0  # fell behind: drop the backlog

    def step_physics(self):
        s = self.state
        s.pos, s.vel = self.integrator(s.pos, s.vel, s.mass, PHYSICS_DT)  # STEP 9
        s.time += PHYSICS_DT
        self.step_count += 1                                       # STEP 7
        if self.step_count % TRAIL_EVERY == 0:                     # STEP 7
            self.trails.record(s.pos)

    def draw(self):
        self.screen.fill(BG_COLOR)
        self.draw_trails()                                         # STEP 7: under the bodies
        self.draw_bodies()
        self.draw_drag_arrow()                                     # STEP 6
        self.draw_hud()                                            # STEP 7: on top of everything
        pygame.display.flip()

    def draw_trails(self):                                         # STEP 7 (new method)
        if not self.show_trails or self.trails.count < 2:
            return
        pts = self.camera.world_to_screen(self.trails.ordered())   # (T, N, 2) pixels, one call
        for i in range(pts.shape[1]):
            body_pts = pts[:, i]
            body_pts = body_pts[~np.isnan(body_pts[:, 0])]         # skip never-filled slots
            if len(body_pts) >= 2:
                pygame.draw.aalines(self.screen, TRAIL_COLOR, False, body_pts.tolist())

    def draw_hud(self):                                            # STEP 7 (new method)
        lines = [
            f"FPS: {self.clock.get_fps():.0f}",
            f"Bodies: {self.state.n}",
            f"Integrator: {self.integrator_name}",
            f"dt: {PHYSICS_DT:g}    speed: x{self.time_scale / TIME_SCALE:g}",
            f"t = {self.state.time:.0f}",
        ]
        s = self.state                                             # STEP 8: conservation checks
        energy = total_energy(s.pos, s.vel, s.mass)
        p = momentum(s.vel, s.mass)
        lines += [
            f"Energy error: {relative_change(energy, self.energy0)}",
            f"Ang. mom. error: {relative_change(angular_momentum(s.pos, s.vel, s.mass), self.ang_mom0)}",
            f"|P|: {np.hypot(p[0], p[1]):.2e}",
        ]
        if self.paused:
            lines.append("PAUSED")
        for i, text in enumerate(lines):
            self.screen.blit(self.font.render(text, True, HUD_COLOR), (10, 10 + 20 * i))
        self.screen.blit(self.font.render(HELP_TEXT, True, HELP_COLOR), (10, HEIGHT - 26))

    def draw_bodies(self):
        screen_pos = self.camera.world_to_screen(self.state.pos)
        radii = body_radius(self.state.mass)                       # STEP 6: shared helper
        for (x, y), r in zip(screen_pos, radii):
            pygame.draw.circle(self.screen, BODY_COLOR, (x, y), r)

    def draw_drag_arrow(self):                                     # STEP 6 (new method)
        """While dragging: outline of the new body plus an arrow showing its velocity."""
        if self.drag_start is None:
            return
        start = self.camera.world_to_screen(self.drag_start)
        end = np.array(pygame.mouse.get_pos(), dtype=float)
        pygame.draw.circle(self.screen, BODY_COLOR, start, body_radius(NEW_BODY_MASS), width=1)
        pygame.draw.line(self.screen, ARROW_COLOR, start, end, 2)
        d = end - start
        length = np.hypot(d[0], d[1])
        if length > 10:                            # too short for a visible arrowhead
            u = d / length                         # unit vector along the arrow
            perp = np.array([-u[1], u[0]])         # unit vector perpendicular to it
            head = [end, end - 10 * u + 5 * perp, end - 10 * u - 5 * perp]
            pygame.draw.polygon(self.screen, ARROW_COLOR, head)
