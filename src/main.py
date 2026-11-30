import pygame
import math
import random
import sounddevice as sd
import numpy as np
import os

# ===== SETTINGS =====
CELL = 5
ROWS = 120
COLS = 192
STATES = 10        # 0 = empty, 1 = alive, 2 to 9 = dying cells that slowly fade
SLOW = 2           # the cells update once every 2 frames
THRESHOLD = 0.01   # sounds louder than this launch a firework
LOUDEST = 1.5      # the loudest sound we expect from the mic
SMALL = 7          # firework size for the quietest sound
BIG = 16           # firework size for the loudest sound
LOW_PITCH = 300    # Hz, a deep, dark sound
HIGH_PITCH = 8000  # Hz, a sharp, bright sound
glow = [[0] * COLS for r in range(ROWS)]


# ===== OOP CLASS 1: Spark, the rocket that flies up before the burst =====
class Spark:
    def __init__(self, row, col, dr, dc, energy):
        self.row = row
        self.col = col
        self.dr = dr
        self.dc = dc
        self.energy = energy

    def step(self):
        self.row = self.row + self.dr
        self.col = self.col + self.dc
        self.energy = self.energy - 1


# ===== OOP CLASS 2: LifeBurst, the CELLULAR AUTOMATON =====
# A grid of cells. Each cell has a state: 0 = empty, 1 = alive, 2 to 9 = dying.
# Every step, each cell looks at its 8 neighbours and follows Conway's Game of Life rules.
class LifeBurst:
    def __init__(self, rows, cols):
        self.rows = rows
        self.cols = cols
        self.state = [[0] * cols for r in range(rows)]        # the CA grid
        self.age = 0
        self.life = 0
        self.hue = 0
        self.birth = (3,)                                     # Game of Life: an empty cell is born with 3 neighbours
        self.survive = (2, 3)                                 # Game of Life: a living cell survives with 2 or 3 neighbours

    # Start a burst: the signal decides the size and the colour (behaviour parameters)
    def ignite(self, r, c, size, hue):
        for i in range(r - size, r + size + 1):
            for j in range(c - size, c + size + 1):
                inside = (i - r) ** 2 + (j - c) ** 2 <= size * size
                if 0 <= i < self.rows and 0 <= j < self.cols and inside and random.random() < 0.5:
                    self.state[i][j] = 1                                     # about half the cells start alive
        self.age = 0
        self.life = size * 8                                  # louder sound: the cells dance for longer
        self.hue = hue                                        # the sound decides the colour

    # CA neighbourhood: count living cells among the 8 neighbours (Moore neighbourhood)
    def alive_neighbours(self, r, c):
        n = 0
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                if (dr != 0 or dc != 0) and 0 <= r + dr < self.rows and 0 <= c + dc < self.cols:
                    if self.state[r + dr][c + dc] == 1:
                        n = n + 1
        return n

    # CA update rule: build the next generation from the current one
    def step(self):
        if self.age > self.life + STATES:
            return
        self.age = self.age + 1
        ending = self.age >= self.life                        # time is up: no new cells, everything fades
        new = [[0] * self.cols for i in range(self.rows)]
        for r in range(self.rows):
            for c in range(self.cols):
                s = self.state[r][c]
                n = self.alive_neighbours(r, c)
                if s == 1:
                    if n in self.survive and not ending:
                        new[r][c] = 1                         # the cell survives
                    else:
                        new[r][c] = 2
                elif n in self.birth and not ending:
                    new[r][c] = 1                             # a new cell is born
                elif s >= 2 and s + 1 < STATES:
                    new[r][c] = s + 1                         # a dying cell fades a little more
        self.state = new

    # Turn a cell state into a colour for drawing
    def colour(self, s, base):
        bright = pygame.Color(0)
        bright.hsla = (self.hue, 100, 60, 100)
        if s == 1:
            return bright
        k = (s - 1) / (STATES - 1)
        return base.lerp(bright, 1 - k)                       # dying cells melt into the background


# ===== OOP CLASS 3: MicSignal, REAL-TIME SIGNAL ACQUISITION and ANALYSIS =====
class MicSignal:
    def __init__(self):
        self.level = 0
        self.pitch = 0
        self.stream = sd.InputStream(channels = 1, samplerate = 44100, blocksize = 2048, callback = self.listen)
        self.stream.start()                                   # the microphone keeps sending sound in the background

    def listen(self, indata, frames, time, status):
        samples = indata[:, 0]                                # one block of raw sound samples
        samples = samples - np.mean(samples)                  # PRE-PROCESSING: remove the DC offset
        self.level = float(np.sqrt(np.mean(samples ** 2)))    # FEATURE 1: RMS loudness
        window = np.hanning(len(samples))                     # PRE-PROCESSING: smooth the edges of the block before the FFT
        spectrum = np.abs(np.fft.rfft(samples * window))      # how strong each frequency is
        freqs = np.fft.rfftfreq(len(samples), 1 / 44100)      # the frequency of each part, in Hz
        self.pitch = float(np.sum(freqs * spectrum) / (np.sum(spectrum) + 1e-9))   # FEATURE 2: spectral centroid, how bright the sound is

    def read(self):
        return self.level, self.pitch


# ===== MAPPING 1: loudness -> burst size (and how long the cells live) =====
def sound_to_size(level):
    t = (level - THRESHOLD) / (LOUDEST - THRESHOLD)   # normalise: 0 = just above threshold, 1 = loudest
    t = max(0, min(1, t))
    return round(SMALL + t * (BIG - SMALL))


# ===== MAPPING 2: brightness of the sound -> colour of the burst =====
def pitch_to_hue(pitch):
    t = (pitch - LOW_PITCH) / (HIGH_PITCH - LOW_PITCH)   # 0 = deep sound, 1 = bright sound
    t = max(0, min(1, t))
    return int(t * 270)                                   # deep sounds are red and orange, bright sounds are blue and purple


# ===== VISUALISATION: recolour the background picture for the night sky =====
def night_colour(colour):
    r, g, b = colour.r, colour.g, colour.b
    if r > b + 40:
        return (r, g, b)                                  # warm windows keep their own colour
    light = (r + g + b) / 3
    return (int(light * 0.45 + 10), int(light * 0.75 + 18), min(255, int(light * 1.2 + 40)))


# ===== VISUALISATION: set up the window and the dot-matrix background =====
pygame.init()
screen = pygame.display.set_mode((COLS * CELL, ROWS * CELL))
clock = pygame.time.Clock()
image = pygame.image.load(os.path.join(os.path.dirname(__file__), "background.png")).convert()   # the picture sits next to this file
small = pygame.transform.scale(image, (COLS, ROWS))                     # shrink it to one pixel per cell
background = pygame.Surface((COLS * CELL, ROWS * CELL))
background.fill((4, 6, 14))
for r in range(ROWS):
    for c in range(COLS):
        small.set_at((c, r), night_colour(small.get_at((c, r))))
        centre = (c * CELL + CELL // 2, r * CELL + CELL // 2)
        pygame.draw.aacircle(background, small.get_at((c, r)), centre, CELL * 0.4)   # one round dot per cell

# Create one object from each class
rocket = Spark(ROWS - 1, COLS // 2, -1, 0, 70)
cells = LifeBurst(ROWS, COLS)
mic = MicSignal()
size = 8
hue = 40
frame = 0


# ===== MAIN LOOP: signal -> analysis -> cellular automaton -> picture, 30 times a second =====
running = True
while running:
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False

    # Rocket flies up, then bursts into living cells
    if rocket.energy > 0:
        rocket.step()
        glow[rocket.row][rocket.col] = 255
        if rocket.energy == 0:
            cells.ignite(rocket.row, rocket.col, size, hue)

    # Cellular automaton update
    frame = frame + 1
    if frame % SLOW == 0:
        cells.step()

    # Signal analysis: a sound above the threshold launches a new rocket
    level, pitch = mic.read()
    if level > THRESHOLD and rocket.energy == 0:
        rocket = Spark(ROWS - 1, random.randint(20, COLS - 20), -1, 0, 70)
        size = sound_to_size(level)
        hue = pitch_to_hue(pitch)
    if rocket.energy > 0:
        louder = sound_to_size(level)
        if louder > size:                                     # peak hold: remember the loudest moment
            size = louder
            hue = pitch_to_hue(pitch)                         # and how bright the sound was at that moment

    # Visualisation: draw every cell as a round dot
    screen.blit(background, (0, 0))
    for r in range(ROWS):
        for c in range(COLS):
            b = glow[r][c]
            s = cells.state[r][c]
            centre = (c * CELL + CELL // 2, r * CELL + CELL // 2)
            if s > 0:
                pygame.draw.aacircle(screen, cells.colour(s, small.get_at((c, r))), centre, CELL * 0.4)
            elif b > 20:
                base = small.get_at((c, r))
                colour = (min(255, base[0] + int(b * 1.1)),
                          min(255, base[1] + int(b * b / 300)),
                          min(255, base[2] + int(b * b * b / 65025 * 0.6)))
                pygame.draw.aacircle(screen, colour, centre, CELL * 0.4)
            glow[r][c] = glow[r][c] * 0.88

    pygame.display.flip()
    clock.tick(30)

pygame.quit()