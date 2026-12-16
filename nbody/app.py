import pygame

WIDTH, HEIGHT = 1200, 800
BG_COLOR = (10, 10, 20)
TARGET_FPS = 60


class App:
    def __init__(self):
        pygame.init()
        self.screen = pygame.display.set_mode((WIDTH, HEIGHT))
        self.clock = pygame.time.Clock()
        self.running = True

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
        fps = self.clock.get_fps()
        pygame.display.set_caption(f"N-Body Simulator | {fps:.0f} FPS")
        pygame.display.flip()