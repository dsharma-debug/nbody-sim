from functools import partial                                     # STEP 13c

import numpy as np
import pygame

from nbody.barnes_hut import accelerations_bh                     # STEP 13c
from nbody.camera import Camera
from nbody.collisions import merge_collisions, physical_radius    # STEP 10
from nbody.integrators import INTEGRATORS                         # STEP 9: was "euler"
from nbody.physics import accelerations, angular_momentum, momentum, total_energy  # STEP 8
from nbody.presets import PRESETS                                 # STEP 10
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
HELP_LINES = [                 # STEP 10: two lines now (was HELP_TEXT)
    "Space: pause   N: step   R: reset   Up/Down: speed   I: integrator   "
    "T: trails   C: clear trails   Esc: quit",
    "1-5: scenarios   B: Barnes-Hut on/off   Left-drag: add body   Wheel: zoom   "
    "Right-drag or WASD: pan",
]
DEFAULT_INTEGRATOR = 2      # STEP 9: index into INTEGRATORS (2 = Velocity Verlet)
DEFAULT_PRESET = 1          # STEP 10: index into PRESETS (1 = Sun + planets)
ZOOM_STEP = 1.1             # STEP 10: zoom factor per mouse-wheel notch
PAN_SPEED = 600.0           # STEP 10: WASD pan speed, pixels per real second
PRESET_KEYS = {pygame.K_1: 0, pygame.K_2: 1, pygame.K_3: 2, pygame.K_4: 3,
               pygame.K_5: 4}  # STEP 10, key 5 added in STEP 13c
AA_TRAIL_LIMIT = 50         # STEP 10: smooth trails only up to this many bodies
BH_THETA = 0.5              # STEP 13c: Barnes-Hut opening angle (~1% force error)
BIG_N = 500                 # STEP 13c: above this, no trails and throttled E/L
DIAG_EVERY = 15             # STEP 13c: for big N, recompute E and L every 15 frames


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
        self.set_integrator(DEFAULT_INTEGRATOR)  # STEP 9
        self.preset_index = DEFAULT_PRESET  # STEP 10
        self.use_bh = False                 # STEP 13c: B key toggles Barnes-Hut forces
        self.frame_count = 0                # STEP 13c: for throttling the HUD diagnostics
        self.diag_cache = []                # STEP 13c
        self.load_scenario()                # STEP 5

    def set_integrator(self, index):                               # STEP 9 (new method)
        """Select INTEGRATORS[index]; wraps around so the I key can cycle."""
        self.integrator_index = index % len(INTEGRATORS)
        self.integrator_name, self.integrator = INTEGRATORS[self.integrator_index]

    def load_scenario(self):                                       # STEP 5, rewritten STEP 10
        """Load the current preset from scratch. Used at startup, on R and on 1-5."""
        name, build, scale = PRESETS[self.preset_index]
        self.preset_name = name
        self.state.clear()                                # also resets time to 0
        self.state.pos, self.state.vel, self.state.mass = build()
        self.camera.center = np.zeros(2)                  # STEP 10: reset the view too
        self.camera.scale = scale
        self.accumulator = 0.0
        self.step_count = 0                               # STEP 7: physics steps since reset
        self.merges = 0                                   # STEP 10: collisions since reset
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
            self.pan_with_keys(frame_dt)                           # STEP 10: works while paused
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
                elif event.key in PRESET_KEYS:                     # STEP 10: 1-5 pick a scenario
                    self.preset_index = PRESET_KEYS[event.key]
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
                elif event.key == pygame.K_b:                      # STEP 13c: force method
                    self.use_bh = not self.use_bh
                    self.reset_baselines()  # new force law: measure drift from here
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
            elif event.type == pygame.MOUSEWHEEL:                  # STEP 10: zoom at the cursor
                self.camera.zoom_at(pygame.mouse.get_pos(), ZOOM_STEP ** event.y)
            elif event.type == pygame.MOUSEMOTION and event.buttons[2]:       # STEP 10: right-drag
                self.camera.pan_pixels(*event.rel)

    def pan_with_keys(self, frame_dt):                             # STEP 10 (new method)
        """WASD panning by POLLING: moves smoothly for as long as a key is held."""
        keys = pygame.key.get_pressed()
        dx = (keys[pygame.K_a] - keys[pygame.K_d]) * PAN_SPEED * frame_dt   # A: see more left
        dy = (keys[pygame.K_w] - keys[pygame.K_s]) * PAN_SPEED * frame_dt   # W: see more up
        if dx or dy:
            self.camera.pan_pixels(dx, dy)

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
        accel = partial(accelerations_bh, theta=BH_THETA) if self.use_bh else accelerations
        s.pos, s.vel = self.integrator(s.pos, s.vel, s.mass, PHYSICS_DT, accel=accel)  # STEP 13c
        s.time += PHYSICS_DT
        pos, vel, mass, keep = merge_collisions(s.pos, s.vel, s.mass)      # STEP 10
        if not keep.all():
            s.pos, s.vel, s.mass = pos, vel, mass
            self.trails.remove(keep)     # drop merged-away bodies' trails, keep the rest aligned
            self.merges += int((~keep).sum())
            self.reset_baselines()       # a merge really changes E (and L): new reference
        self.step_count += 1                                       # STEP 7
        if self.step_count % TRAIL_EVERY == 0:                     # STEP 7
            self.trails.record(s.pos)

    def draw(self):
        self.frame_count += 1                                      # STEP 13c
        self.screen.fill(BG_COLOR)
        self.draw_trails()                                         # STEP 7: under the bodies
        self.draw_bodies()
        self.draw_drag_arrow()                                     # STEP 6
        self.draw_hud()                                            # STEP 7: on top of everything
        pygame.display.flip()

    def draw_trails(self):                                         # STEP 7 (new method)
        if not self.show_trails or self.trails.count < 2 or self.state.n > BIG_N:  # STEP 13c
            return
        pts = self.camera.world_to_screen(self.trails.ordered())   # (T, N, 2) pixels, one call
        # STEP 10: anti-aliased lines look nicer but cost ~2.3x more; above
        # AA_TRAIL_LIMIT bodies (the galaxy) plain lines keep the frame rate up.
        draw_line = pygame.draw.aalines if pts.shape[1] <= AA_TRAIL_LIMIT else pygame.draw.lines
        for i in range(pts.shape[1]):
            body_pts = pts[:, i]
            body_pts = body_pts[~np.isnan(body_pts[:, 0])]         # skip never-filled slots
            if len(body_pts) >= 2:
                draw_line(self.screen, TRAIL_COLOR, False, body_pts.tolist())

    def draw_hud(self):                                            # STEP 7 (new method)
        lines = [
            f"FPS: {self.clock.get_fps():.0f}",
            f"Scenario: {self.preset_name}",                       # STEP 10
            f"Bodies: {self.state.n}    merges: {self.merges}",    # STEP 10: merges added
            f"Integrator: {self.integrator_name}",
            "Forces: " + (f"Barnes-Hut (theta = {BH_THETA})" if self.use_bh
                          else "direct sum O(N^2)"),               # STEP 13c
            f"dt: {PHYSICS_DT:g}    speed: x{self.time_scale / TIME_SCALE:g}",
            f"t = {self.state.time:.0f}    zoom: {self.camera.scale:.2f} px/unit",  # STEP 10
        ]
        # STEP 13c: E and L are O(N^2) to compute; for big N refresh them every
        # DIAG_EVERY frames instead of every frame.
        if self.state.n <= BIG_N or not self.diag_cache or self.frame_count % DIAG_EVERY == 0:
            self.diag_cache = self.conservation_lines()
        lines += self.diag_cache
        if self.state.n > BIG_N:
            lines.append(f"N > {BIG_N}: trails off, E/L refreshed every {DIAG_EVERY} frames")
        if self.paused:
            lines.append("PAUSED")
        for i, text in enumerate(lines):
            self.screen.blit(self.font.render(text, True, HUD_COLOR), (10, 10 + 20 * i))
        for i, text in enumerate(HELP_LINES):                      # STEP 10: two help lines
            y = HEIGHT - 26 - 20 * (len(HELP_LINES) - 1 - i)
            self.screen.blit(self.font.render(text, True, HELP_COLOR), (10, y))

    def conservation_lines(self):                                  # STEP 13c: moved out of draw_hud
        """HUD text for energy, angular momentum and momentum drift (Step 8 + 10 logic)."""
        s = self.state                                             # STEP 8: conservation checks
        energy = total_energy(s.pos, s.vel, s.mass)
        p = momentum(s.vel, s.mass)
        ang = angular_momentum(s.pos, s.vel, s.mass)
        # STEP 10: some systems (the figure-eight) have total L = 0 exactly. Then a
        # *relative* error divides rounding noise by ~0 and is meaningless, so show
        # the absolute value instead. "~0" is judged against sum(m |x| |v|), the
        # size L could have if all bodies' contributions lined up.
        ang_scale = np.sum(s.mass * np.linalg.norm(s.pos, axis=1) * np.linalg.norm(s.vel, axis=1))
        if abs(self.ang_mom0) < 1e-9 * ang_scale:
            ang_text = f"Ang. mom.: {ang:+.2e}  (exactly 0 in theory)"
        else:
            ang_text = f"Ang. mom. error: {relative_change(ang, self.ang_mom0)}"
        return [
            f"Energy error: {relative_change(energy, self.energy0)}",
            ang_text,
            f"|P|: {np.hypot(p[0], p[1]):.2e}",
        ]

    def draw_bodies(self):
        screen_pos = self.camera.world_to_screen(self.state.pos)
        # STEP 10: never draw a body smaller than its real collision size at this zoom
        radii = np.maximum(body_radius(self.state.mass),
                           physical_radius(self.state.mass) * self.camera.scale)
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
