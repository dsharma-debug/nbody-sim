import numpy as np                      
import pygame

from nbody.camera import Camera         
from nbody.state import SimState        

WIDTH, HEIGHT = 1200, 800
BG_COLOR = (10, 10, 20)
BODY_COLOR = (255, 220, 120)            
TARGET_FPS = 60


class App:
    def __init__(self):
        pygame.init()
        self.screen = pygame.display.set_mode((WIDTH, HEIGHT))
        self.clock = pygame.time.Clock()
        self.running = True

        self.camera = Camera(WIDTH, HEIGHT, scale=2.0)          
        self.state = SimState()                                 
        self.state.add_body([0, 0], [0, 0], 1000)     
        self.state.add_body([150, 0], [0, 2.6], 1)    
        self.state.add_body([-80, 60], [0, 0], 50)    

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
        pass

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