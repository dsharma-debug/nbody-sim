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
TIME_SCALE = 60.0           # simulation time units per real second
MAX_STEPS_PER_FRAME = 200   # cap to avoid the "spiral of death"


class App:
    def __init__(self):
        pygame.init()
        self.screen = pygame.display.set_mode((WIDTH, HEIGHT))
        self.clock = pygame.time.Clock()
        self.running = True

        self.camera = Camera(WIDTH, HEIGHT, scale=2.0)          
        self.state = SimState()                                 
        self.state.add_body([0, 0], [0, 0], 1000)         # sun
        self.state.add_body([100, 0], [0, 3.162], 1)      # inner planet, v = sqrt(1000/100)
        self.state.add_body([-250, 0], [0, -2.0], 10)     # outer planet, v = sqrt(1000/250)
        p_total = self.state.mass @ self.state.vel        # total momentum, shape (2,)
        self.state.vel -= p_total / self.state.mass.sum() # shift to center-of-mass frame
        self.accumulator = 0.0                            # banked simulation time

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
            elif event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                self.running = False

    def update(self, frame_dt):
        self.accumulator += frame_dt * TIME_SCALE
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
        fps = self.clock.get_fps()
        pygame.display.set_caption(f"N-Body Simulator | {fps:.0f} FPS")
        pygame.display.flip()

    def draw_bodies(self):                                      
        screen_pos = self.camera.world_to_screen(self.state.pos)
        radii = np.maximum(2, 2 * np.cbrt(self.state.mass))
        for (x, y), r in zip(screen_pos, radii):
            pygame.draw.circle(self.screen, BODY_COLOR, (x, y), r)