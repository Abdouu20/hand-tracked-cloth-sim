"""Entry point: webcam -> hand tracking -> cloth physics -> render."""
import faulthandler
import sys
import time

import glfw
import moderngl

from src.cloth_sim import ClothSim
from src.coupling import HandCoupler
from src.hand_tracker import HandTracker
from src.renderer import ClothRenderer

faulthandler.enable()  # GPU backends can crash at the C level; print a stack if so

WIDTH, HEIGHT = 1280, 720
CLOTH_N = 48
WORLD_SCALE = 1.6   # maps the full camera frame to world/screen (hand + ortho bounds)
CLOTH_SIZE = 1.0    # physical cloth size (< WORLD_SCALE so you can see yourself around it)
CLOTH_Y = 0.28      # raise the sheet so it hangs from near the top of the frame

CONTROLS = """
============================ HAND CLOTH — CONTROLS ============================
  HAND (in front of the camera):
    Pinch (thumb + index)     grab a handful of cloth; move your hand to carry it
    Pinch with BOTH hands     hold and stretch the cloth between your two grips
    Pull hard while pinched   tear the cloth (press R to restore it)
    Flick + release a pinch   throw the cloth (it flies with momentum)
    Open palm, push fast      blow a directional wind gust through the cloth
    Make a fist               freeze the cloth mid-air (fist again to release)
    Spread both hands fast     send a ripple shockwave outward

  KEYBOARD:
    1 / 2 / 3   fabric preset: 1=silk  2=rubber  3=leather
    W           toggle ambient wind on/off
    H           toggle the hand-tracking skeleton overlay
    R           reset the cloth (clears tears, restores shape)
    Esc / close window to quit
==============================================================================
"""


def main():
    if not glfw.init():
        sys.exit("GLFW init failed")
    glfw.window_hint(glfw.CONTEXT_VERSION_MAJOR, 3)
    glfw.window_hint(glfw.CONTEXT_VERSION_MINOR, 3)
    glfw.window_hint(glfw.OPENGL_PROFILE, glfw.OPENGL_CORE_PROFILE)
    glfw.window_hint(glfw.OPENGL_FORWARD_COMPAT, True)
    glfw.window_hint(glfw.SAMPLES, 4)

    window = glfw.create_window(WIDTH, HEIGHT, "Hand Cloth", None, None)
    if not window:
        glfw.terminate()
        sys.exit("Window creation failed")
    glfw.make_context_current(window)
    glfw.swap_interval(0)  # vsync off for lowest latency

    ctx = moderngl.create_context()

    ui_state = {"show_skeleton": True, "wind_base": 0.8}

    def on_key(win, key, scancode, action, mods):
        if action != glfw.PRESS:
            return
        if key == glfw.KEY_H:
            ui_state["show_skeleton"] = not ui_state["show_skeleton"]
        elif key == glfw.KEY_W:
            if cloth.wind_strength > 0.0:
                ui_state["wind_base"] = cloth.wind_strength
                cloth.wind_strength = 0.0
            else:
                cloth.wind_strength = ui_state["wind_base"]
        elif key in (glfw.KEY_1, glfw.KEY_2, glfw.KEY_3):
            name = {glfw.KEY_1: "silk", glfw.KEY_2: "rubber", glfw.KEY_3: "leather"}[key]
            cloth.set_preset(name)
            renderer.set_material(cloth.tint, cloth.metallic)
        elif key == glfw.KEY_R:
            cloth.reset()

    glfw.set_key_callback(window, on_key)

    tracker = HandTracker()
    tracker.start()
    coupler = HandCoupler(cloth_size=WORLD_SCALE, depth_scale=0.5)
    cloth = ClothSim(n=CLOTH_N, size=CLOTH_SIZE, y_offset=CLOTH_Y, bounds=WORLD_SCALE * 0.5 - 0.02)
    renderer = ClothRenderer(ctx, n=CLOTH_N, width=WIDTH, height=HEIGHT, world_scale=WORLD_SCALE)
    renderer.set_material(cloth.tint, cloth.metallic)
    print(CONTROLS, flush=True)

    last = time.perf_counter()
    frames = 0
    fps = 0.0
    last_topo = cloth.topology_version

    try:
        while not glfw.window_should_close(window):
            landmarks = tracker.latest()
            frame = tracker.latest_frame()
            grabs, capsules, gestures = coupler.update(landmarks)

            for g in gestures:
                if g["type"] == "freeze":
                    cloth.freeze()
                elif g["type"] == "gust":
                    cloth.gust(g["dir"], g["strength"])
                elif g["type"] == "ripple":
                    cloth.ripple(g["center"], g["strength"])

            cloth.step(grabs, capsules)

            if cloth.topology_version != last_topo:
                last_topo = cloth.topology_version
                renderer.update_indices(cloth.get_alive_indices())

            positions, normals = cloth.get_buffers()
            renderer.set_background(frame)
            renderer.set_skeleton(landmarks if ui_state["show_skeleton"] else None)
            renderer.draw(positions, normals)

            glfw.swap_buffers(window)
            glfw.poll_events()

            frames += 1
            now = time.perf_counter()
            if now - last >= 1.0:
                fps = frames / (now - last)
                frames = 0
                last = now
                glfw.set_window_title(
                    window,
                    f"Hand Cloth — {fps:.1f} FPS  |  pinch=grab  1/2/3=fabric  H=tracking  W=wind  R=reset",
                )
    finally:
        tracker.stop()
        glfw.terminate()


if __name__ == "__main__":
    main()
