import numpy as np
import pygame

from nbody.camera import Camera
from nbody.integrators import euler
from nbody.state import SimState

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


def body_radius(mass):                                             # STEP 6
    """Drawn radius in pixels: proportional to mass^(1/3), at least 2 px."""
    return np.maximum(2, 2 * np.cbrt(mass))


class App:
    def __init__(self):
        pygame.init()
        self.screen = pygame.display.set_mode((WIDTH, HEIGHT))
        self.clock = pygame.time.Clock()
        self.running = True

        self.camera = Camera(WIDTH, HEIGHT, scale=2.0)
        self.state = SimState()
        self.paused = False                 # STEP 5
        self.time_scale = TIME_SCALE        # STEP 5: current speed, changed by arrow keys
        self.drag_start = None              # STEP 6: world point where a mouse drag began
        self.load_scenario()                # STEP 5: body setup moved into its own method

    def load_scenario(self):                                       # STEP 5 (new method)
        """Clear all bodies and set up the starting ones. Used at startup and on reset."""
        self.state.clear()
        self.state.add_body([0, 0], [0, 0], 1000)         # sun
        self.state.add_body([100, 0], [0, 3.162], 1)      # inner planet, v = sqrt(1000/100)
        self.state.add_body([-250, 0], [0, -2.0], 10)     # outer planet, v = sqrt(1000/250)
        p_total = self.state.mass @ self.state.vel        # total momentum
        self.state.vel -= p_total / self.state.mass.sum() # center-of-mass frame
        self.accumulator = 0.0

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
            elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:   # STEP 6
                self.drag_start = self.camera.screen_to_world(event.pos)
            elif event.type == pygame.MOUSEBUTTONUP and event.button == 1:     # STEP 6
                if self.drag_start is not None:
                    end = self.camera.screen_to_world(event.pos)
                    vel = (end - self.drag_start) * DRAG_VELOCITY_SCALE
                    self.state.add_body(self.drag_start, vel, NEW_BODY_MASS)
                    self.drag_start = None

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
        s.pos, s.vel = euler(s.pos, s.vel, s.mass, PHYSICS_DT)
        s.time += PHYSICS_DT

    def draw(self):
        self.screen.fill(BG_COLOR)
        self.draw_bodies()
        self.draw_drag_arrow()                                     # STEP 6
        fps = self.clock.get_fps()
        speed = self.time_scale / TIME_SCALE                       # STEP 5
        status = " | PAUSED" if self.paused else ""                # STEP 5
        pygame.display.set_caption(                                # STEP 5
            f"N-Body Simulator | {fps:.0f} FPS | speed x{speed:g} | t = {self.state.time:.0f}{status}"
        )
        pygame.display.flip()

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
