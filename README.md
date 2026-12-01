# Living Fireworks

## 1. Introduction

When I first learned about cellular automata and the Game of Life in class, I thought they would fit well with fireworks. A Game of Life pattern grows, splits and dies by itself, a bit like a firework in the sky.

So in this project, the laptop microphone listens in real time. When a sound is loud enough, a rocket flies up over a night city and bursts into a group of living cells. Then the cells follow Conway's Game of Life rules and move on their own. Dead cells fade out slowly and leave a trail.

The sound controls each burst in two ways:
- loudness (RMS) sets how big the burst is and how long it lives
- brightness of the sound (spectral centroid) sets the colour

I wanted it to look nice but different from normal fireworks, because the shape is never planned. It comes from the rules.

## 2. Background

The Game of Life was made by John Conway and became well known through Gardner (1970). The idea of cellular automata goes back to von Neumann (1966), and Wolfram (2002) showed how simple rules can make very complex patterns. Shiffman (2024) was useful for how to code a grid and update it step by step.

The visual idea came from a website I found while making my own personal website. It shows the Game of Life as round dots, and dead cells fade out over a few steps, so the shapes leave trails when they move. When I saw this I felt it was exactly the look I wanted.

For the sound, I used RMS for loudness (Lerch, 2012) and the spectral centroid for how bright a sound is (Grey and Gordon, 1978; Peeters, 2004). I also used a Hann window before the FFT (Harris, 1978).

What I added: the Game of Life usually just runs by itself forever. Here it becomes a firework. Each burst is started by a person's sound and has a start, a short life and an end. The sound sets the size, life and colour, but not the shape, so the same clap never gives the same firework twice.

## 3. Implementation

### 3.1 System Architecture

Everything is in `src/main.py`, split into three classes and two mapping functions:
- `MicSignal` reads the microphone and gives two numbers (loudness and brightness)
- `sound_to_size` and `pitch_to_hue` turn these numbers into settings for a burst
- `Spark` is the rocket
- `LifeBurst` is the cellular automaton

The main loop runs 30 times a second. It reads the mic, moves the rocket, updates the cells and draws them with pygame.

```mermaid
flowchart LR
    A[Microphone] --> B[MicSignal<br/>acquisition]
    B --> C[Pre-processing<br/>DC offset removal<br/>Hann window]
    C --> D[Feature extraction<br/>RMS loudness<br/>spectral centroid]
    D --> E[Mapping<br/>sound_to_size<br/>pitch_to_hue]
    E --> F[Spark<br/>rocket]
    F --> G[LifeBurst<br/>cellular automaton]
    G --> H[Visualisation<br/>pygame dot matrix]
```

### 3.2 Signal Processing

I used the microphone instead of a fake signal because it feels more interactive. You clap and the sky answers.

`sounddevice` gives blocks of 2048 samples at 44100 Hz. Each block goes to `listen()`, which removes the DC offset, then works out the RMS and the spectral centroid.

```python
def listen(self, indata, frames, time, status):
    samples = indata[:, 0]
    samples = samples - np.mean(samples)                  # PRE-PROCESSING: remove the DC offset
    self.level = float(np.sqrt(np.mean(samples ** 2)))    # FEATURE 1: RMS loudness
    window = np.hanning(len(samples))
    spectrum = np.abs(np.fft.rfft(samples * window))
    freqs = np.fft.rfftfreq(len(samples), 1 / 44100)
    self.pitch = float(np.sum(freqs * spectrum) / (np.sum(spectrum) + 1e-9))   # FEATURE 2: spectral centroid
```

A sound counts only if the RMS is above `THRESHOLD = 0.01`. Then a new rocket is launched.

This part took a lot of testing. A quiet room was about 0.001 to 0.003, and I first thought a clap was only about 0.006. But then every firework came out at the biggest size. After printing the values I found a clap can reach about 1.4. A log formula didn't help either (soft and hard claps looked the same). In the end I scaled the value between the threshold and `LOUDEST = 1.5`.

Another problem: the rocket launched as soon as the sound passed the threshold, so the size was always small. I added a peak hold, so while the rocket goes up it keeps the loudest moment:

```python
if rocket.energy > 0:
    louder = sound_to_size(level)
    if louder > size:                  # peak hold: remember the loudest moment
        size = louder
        hue = pitch_to_hue(pitch)
```

### 3.3 Cellular Automata

The grid is a 2D list `self.state` (120 rows x 192 columns). Each cell is:
- 0 = empty (dead)
- 1 = alive
- 2 to 9 = dying, fading out

Each cell checks its 8 neighbours. The rules are the Game of Life plus fading: a live cell stays alive with 2 or 3 live neighbours, otherwise it starts fading. An empty cell is born with exactly 3. The rules are saved as `self.birth` and `self.survive`, so they can be changed.

```python
if s == 1:
    if n in self.survive and not ending:
        new[r][c] = 1          # the cell survives
    else:
        new[r][c] = 2          # it starts to die
elif n in self.birth and not ending:
    new[r][c] = 1              # a new cell is born
elif s >= 2 and s + 1 < STATES:
    new[r][c] = s + 1          # a dying cell fades a little more
```

`ignite()` fills a circle with random live cells (50% chance each). Each burst has a life time. When it ends, no new cells are born and everything fades away.

I changed the design many times. My first version had sparks moving out with gravity, but it looked like a normal firework made of squares. I also tried an "Amoeba" rule and gliders, but the Game of Life with fading trails looked the most alive. The look also changed from 8 pixel squares, to round dots, to smaller 5 pixel smooth dots. The background was too bright, then too dark, so I wrote `night_colour()` to make it night blue but keep the warm windows.

### 3.4 Interface Design

The signal controls three things of each burst:
- **Loudness → size and life.** `sound_to_size()` gives a radius of 7 to 16 cells. Life is `size * 8` steps, so louder = bigger and longer.
- **Brightness → colour.** `pitch_to_hue()` maps 300 Hz to 5000 Hz onto hue 0 (red) to 270 (purple).

```python
def sound_to_size(level):
    t = (level - THRESHOLD) / (LOUDEST - THRESHOLD)
    t = max(0, min(1, t))
    return round(SMALL + t * (BIG - SMALL))

def pitch_to_hue(pitch):
    t = (pitch - LOW_PITCH) / (HIGH_PITCH - LOW_PITCH)
    t = max(0, min(1, t))
    return int(t * 270)
```

Louder = bigger feels natural. For colour, people tend to link sounds and colours in similar ways, for example higher sounds with brighter colours (Marks, 1974; Spence, 2011). We also say a deep voice is "warm" and a sharp sound is "cold". So deep sounds give red and orange, and sharp sounds like claps give blue and purple. It's a design choice, but it has a reason.

So the person controls when, how big, how long and what colour. The Game of Life controls the shape. It is predictable overall but never exactly the same.

## 4. Results

The video shows the program running with my laptop microphone. When I clap, a rocket flies up and bursts into Game of Life cells. The cells move around for a few seconds and then fade into the night sky. A soft clap makes a small burst that ends quickly. A loud clap makes a bigger burst that lives longer. The colour changes with the sound, deeper sounds are warmer and sharper sounds are colder.

Video: https://youtu.be/cMYSeMMPxu0

## 5. Reflection

None of the steps were easy for me. I often had format problems like indentation, and one wrong line could break the program. Signal acquisition and processing took the longest. I asked classmates, read websites and watched a lot of other people's examples and videos before I could work out my idea step by step.

I think the project does what I wanted. The mic controls the cells in real time and the link is easy to feel. What I like most is that you don't draw the firework, you start it and watch it grow by itself.

Limitations: my knowledge is still limited. The grid uses plain Python loops, so I can't make the cells much smaller without it slowing down. Only one rocket can fly at a time. The threshold was tuned for my laptop and room, so another mic may need different numbers. And the colour mapping may not feel the same to everyone.

With one more week I would improve the interaction and the visuals, for example several bursts at once, auto-measuring how quiet the room is at the start, and better colours. But overall I'm quite happy with this project.

## 6. References

Gardner, M. (1970) 'Mathematical Games: The fantastic combinations of John Conway's new solitaire game "life"', *Scientific American*, 223(4), pp. 120–123.

Grey, J.M. and Gordon, J.W. (1978) 'Perceptual effects of spectral modifications on musical timbres', *The Journal of the Acoustical Society of America*, 63(5), pp. 1493–1500.

Harris, F.J. (1978) 'On the use of windows for harmonic analysis with the discrete Fourier transform', *Proceedings of the IEEE*, 66(1), pp. 51–83.

Lerch, A. (2012) *An Introduction to Audio Content Analysis: Applications in Signal Processing and Music Informatics*. Hoboken, NJ: Wiley-IEEE Press.

Marks, L.E. (1974) 'On associations of light and sound: the mediation of brightness, pitch, and loudness', *The American Journal of Psychology*, 87(1/2), pp. 173–188.

Peeters, G. (2004) *A large set of audio features for sound description (similarity and classification) in the CUIDADO project*. Technical report. Paris: IRCAM.

Shiffman, D. (2024) *The Nature of Code*. 2nd edn. San Francisco: No Starch Press. Chapter 7: Cellular Automata.

Spence, C. (2011) 'Crossmodal correspondences: A tutorial review', *Attention, Perception, & Psychophysics*, 73(4), pp. 971–995.

von Neumann, J. (1966) *Theory of Self-Reproducing Automata*. Edited by A.W. Burks. Urbana: University of Illinois Press.

Wolfram, S. (2002) *A New Kind of Science*. Champaign, IL: Wolfram Media.

## How to Run

```bash
pip install -r requirements.txt
python src/main.py
```
