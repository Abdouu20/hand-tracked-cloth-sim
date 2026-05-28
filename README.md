# Hand Cloth — real-time hand-tracked cloth simulation

Grab, stretch, throw and tear a GPU-simulated cloth in real time using just your
webcam and your hands. Computer vision tracks 21 hand landmarks per frame, the
hand is reconstructed as a set of capsule colliders, and a position-based
dynamics solver runs a soft-body cloth that you can interact with — all rendered
through a custom iridescent GLSL shader at 30+ FPS.

> Pinch a handful of fabric and move it, hold it between both hands and pull it
> apart until it tears, blow it with an open-palm gust, or freeze it mid-air with
> a fist.

*(Add a demo GIF here, e.g. `docs/demo.gif`.)*

## How it works

```
Webcam ─▶ MediaPipe Hand Landmarker (CNN, 21 pts)   src/hand_tracker.py  (threaded)
            │
            ▼  hand pose
        Coupler: pinch detection + capsule colliders src/coupling.py
            │
            ▼  grabs, capsules, gestures
        XPBD cloth solver (Taichi, GPU/CPU kernels)  src/cloth_sim.py
            │     distance + bending constraints, capsule collision,
            │     region grab, tearing, wind, gravity
            ▼  vertex + normal buffers
        Renderer: webcam bg + cloth + fresnel shader src/renderer.py + src/shaders/
            │
            ▼
        Native window (GLFW)                          main.py
```

- **Hand tracking** runs on its own thread so capture/inference never blocks the
  render loop.
- **Region grab** — a pinch latches every cloth particle within a radius and
  moves them rigidly with your hand, so a whole handful of fabric follows your
  fingers instead of a single point.
- **Hand collision** — each finger phalanx and the palm becomes a capsule
  primitive; cloth particles are projected out of them (the same approach used in
  VR hand-tracking), so the cloth drapes over and wraps around your hand.
- **Orthographic camera** keeps the cloth, the webcam image, and the hand
  skeleton in one shared 2D space — what you see your hand touch is what the
  physics touches.

## Tech stack

| Concern | Library |
|---|---|
| Hand tracking | `mediapipe` (Tasks API, HandLandmarker) |
| Physics | `taichi` (XPBD kernels, GPU or CPU) |
| Rendering | `moderngl` + GLSL, `glfw` window |
| Camera / math | `opencv-python`, `numpy`, `pyrr` |

## Setup

Requires **Python 3.11** (MediaPipe wheels + Taichi support).

```bash
python -m venv .venv
# Windows:  .\.venv\Scripts\Activate.ps1
# macOS/Linux:  source .venv/bin/activate
pip install -r requirements.txt
python main.py
```

On first run the MediaPipe model (`hand_landmarker.task`) is downloaded into
`models/`. If your network can't reach Google's CDN, download it manually from
`https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task`
and place it at `models/hand_landmarker.task`.

### Choosing a Taichi backend

Taichi auto-selects a GPU backend (Vulkan by default). If you hit a GPU driver
crash, force a backend with an environment variable:

```bash
# Windows PowerShell
$env:TAICHI_ARCH = "cpu"   # or "vulkan", "cuda", "opengl"
python main.py
```

The CPU backend is plenty fast for the default 48×48 cloth.

## Controls

**Hands (in front of the camera):**

| Gesture | Effect |
|---|---|
| Pinch (thumb + index) | Grab a handful of cloth and carry it |
| Pinch with both hands | Hold and stretch the cloth between your grips |
| Pull hard while pinched | Tear the cloth |
| Flick + release a pinch | Throw the cloth |
| Open palm, push fast | Directional wind gust |
| Make a fist | Freeze the cloth mid-air (fist again to release) |
| Spread both hands fast | Ripple shockwave |

**Keyboard:** `1`/`2`/`3` fabric presets (silk / rubber / leather) · `W` wind ·
`H` tracking overlay · `R` reset.

## License

MIT
