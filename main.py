import os
import pickle
import sys
import math
from collections import deque
import pygame
import neat

pygame.init()
screen = pygame.display.set_mode((949, 460))

clock = pygame.time.Clock()
font = pygame.font.SysFont(None, 28)
track = pygame.image.load('track1.png').convert()
W, H = track.get_size()
pygame.display.set_caption('Saharsh the goat')
# masks, built once
road_mask = pygame.mask.from_threshold(track, (112, 146, 190), (60, 80, 100, 255))
wall_mask = road_mask.copy()
wall_mask.invert()

START = (60, 300)
START_ANGLE = 90          # facing down
RAY_LEN = 100
MAX_SPEED = 5
MAX_FRAMES = 1500         # time limit per generation
GEN = 0

# progress / stop settings
GAIN_NEEDED = 15          # px of new progress required...
GAIN_WINDOW = 120         # ...every this many frames
GEN_PATIENCE = 400        # end generation if nobody improves for this long

_rot_cache = {}           # rotated image + mask per whole-degree angle


# ---------- progress map (built once) ----------
STEP = 2                  # grid cell size in px
GW, GH = W // STEP, H // STEP


def build_progress_map():
    hx = math.cos(math.radians(START_ANGLE))
    hy = math.sin(math.radians(START_ANGLE))

    road = [[road_mask.get_at((gx * STEP, gy * STEP)) for gx in range(GW)]
            for gy in range(GH)]

    # thin barrier just behind the start so the loop only counts one way
    for gy in range(GH):
        for gx in range(GW):
            dx, dy = gx * STEP - START[0], gy * STEP - START[1]
            along = dx * hx + dy * hy
            lateral = -dx * hy + dy * hx
            if -32 < along < -24 and abs(lateral) < 100:
                road[gy][gx] = 0

    dist = [[-1] * GW for _ in range(GH)]
    sx, sy = START[0] // STEP, START[1] // STEP
    if not road[sy][sx]:
        print("WARNING: START is not on the road!")
    dist[sy][sx] = 0
    queue = deque([(sx, sy)])
    while queue:
        x, y = queue.popleft()
        for nx, ny in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
            if 0 <= nx < GW and 0 <= ny < GH and road[ny][nx] and dist[ny][nx] < 0:
                dist[ny][nx] = dist[y][x] + 1
                queue.append((nx, ny))
    return dist


PROGRESS = build_progress_map()
print("track length (px):", max(max(row) for row in PROGRESS) * STEP)


def progress_at(x, y):
    gx, gy = int(x) // STEP, int(y) // STEP
    if 0 <= gx < GW and 0 <= gy < GH:
        return PROGRESS[gy][gx] * STEP    # -STEP if unreachable
    return -1


def hit(x, y):
    """True if this point is a wall or outside the image."""
    x, y = int(x), int(y)
    if not (0 <= x < W and 0 <= y < H):
        return True
    return bool(wall_mask.get_at((x, y)))


class Car:
    def __init__(self, x, y, w=30, h=16):
        self.surf = pygame.Surface((w, h), pygame.SRCALPHA)
        self.surf.fill("orange")
        self.x, self.y = x, y
        self.speed = 0
        self.angle = START_ANGLE
        self.alive = True
        self.age = 0
        self.best = 0          # farthest progress reached (px)
        self.mark = 0          # progress at last "good gain"
        self.mark_age = 0      # frame of last good gain

    def sense(self):
        """3 ray readings (0 = clear, ~1 = wall close) + normalized speed."""
        readings = []
        for offset in (-45, 0, 45):
            a = math.radians(self.angle + offset)
            d = 0
            while d < RAY_LEN and not hit(self.x + math.cos(a) * d,
                                          self.y + math.sin(a) * d):
                d += 2
            readings.append(1 - d / RAY_LEN)
        return readings + [self.speed / MAX_SPEED]

    def rotated(self):
        key = int(round(self.angle)) % 360
        if key not in _rot_cache:
            img = pygame.transform.rotate(self.surf, -key)
            _rot_cache[key] = (img, pygame.mask.from_surface(img))
        img, mask = _rot_cache[key]
        rect = img.get_rect(center=(self.x, self.y))
        return img, mask, rect

    def update(self, steer, throttle):
        self.speed = max(0, min(MAX_SPEED, self.speed + throttle * 0.2))
        self.angle += steer * 4
        rad = math.radians(self.angle)
        self.x += math.cos(rad) * self.speed
        self.y += math.sin(rad) * self.speed
        self.age += 1

        # crash check
        img, mask, rect = self.rotated()
        off_screen = not screen.get_rect().contains(rect)
        if off_screen or wall_mask.overlap(mask, rect.topleft):
            self.alive = False
            return

        # progress check
        p = progress_at(self.x, self.y)
        if p > self.best:
            self.best = p
        if self.best >= self.mark + GAIN_NEEDED:
            self.mark = self.best
            self.mark_age = self.age
        if self.age - self.mark_age > GAIN_WINDOW:
            self.alive = False            # no progress for too long

    def draw(self, surface):
        img, _, rect = self.rotated()
        surface.blit(img, rect)


def eval_genomes(genomes, config):
    global GEN
    GEN += 1

    nets, cars = [], []
    for _, genome in genomes:
        nets.append(neat.nn.FeedForwardNetwork.create(genome, config))
        cars.append(Car(*START))
        genome.fitness = 0

    best_all, last_improve = 0, 0
    for frame in range(MAX_FRAMES):
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                sys.exit()

        alive = 0
        for car, net in zip(cars, nets):
            if car.alive:
                steer, throttle = net.activate(car.sense())
                car.update(steer, throttle)
                alive += 1
                if car.best > best_all:
                    best_all, last_improve = car.best, frame

        # stop when everyone is dead, or nobody is getting anywhere
        if alive == 0 or frame - last_improve > GEN_PATIENCE:
            break

        screen.blit(track, (0, 0))
        for car in cars:
            if car.alive:
                car.draw(screen)
        label = f"Gen {GEN}   alive {alive}/{len(cars)}   best {int(best_all)}px"
        screen.blit(font.render(label, True, "white"), (10, 10))
        pygame.display.flip()
        clock.tick(60)

    for (_, genome), car in zip(genomes, cars):
        genome.fitness = car.best


def run(config_path):
    config = neat.Config(neat.DefaultGenome, neat.DefaultReproduction,
                         neat.DefaultSpeciesSet, neat.DefaultStagnation,
                         config_path)
    pop = neat.Population(config)
    pop.add_reporter(neat.StdOutReporter(True))
    pop.add_reporter(neat.StatisticsReporter())

    winner = pop.run(eval_genomes, 100)            # up to 100 generations
    with open("winner.pkl", "wb") as f:
        pickle.dump(winner, f)


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    run(os.path.join(here, "neat_config.txt"))