"""ModernGL renderer: webcam background pass + dynamic cloth mesh with fresnel/iridescent shader."""
from pathlib import Path

import moderngl
import numpy as np
from pyrr import Matrix44

SHADER_DIR = Path(__file__).parent / "shaders"

# Standard MediaPipe hand skeleton connections (pairs of the 21 landmarks).
HAND_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4),        # thumb
    (0, 5), (5, 6), (6, 7), (7, 8),        # index
    (5, 9), (9, 10), (10, 11), (11, 12),   # middle
    (9, 13), (13, 14), (14, 15), (15, 16), # ring
    (13, 17), (17, 18), (18, 19), (19, 20),# pinky
    (0, 17),                               # palm base
)


class ClothRenderer:
    def __init__(self, ctx, n, width, height, cam_size=(640, 480), world_scale=1.6):
        self.ctx = ctx
        self.n = n
        self.width = width
        self.height = height
        self.cam_size = cam_size
        self.world_scale = world_scale

        # ---- Background pass: fullscreen webcam ----
        bg_vs = (SHADER_DIR / "bg.vert").read_text(encoding="utf-8")
        bg_fs = (SHADER_DIR / "bg.frag").read_text(encoding="utf-8")
        self.bg_prog = ctx.program(vertex_shader=bg_vs, fragment_shader=bg_fs)
        # Single oversized triangle that covers the NDC square.
        bg_verts = np.array([-1.0, -1.0, 3.0, -1.0, -1.0, 3.0], dtype=np.float32)
        self.bg_vbo = ctx.buffer(bg_verts.tobytes())
        self.bg_vao = ctx.vertex_array(self.bg_prog, [(self.bg_vbo, "2f", "in_pos")])
        self.bg_texture = ctx.texture(cam_size, 3)
        self.bg_texture.repeat_x = False
        self.bg_texture.repeat_y = False
        self.bg_texture.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self.bg_prog["u_tex"].value = 0
        self._has_bg = False

        # ---- Cloth pass ----
        vs = (SHADER_DIR / "cloth.vert").read_text(encoding="utf-8")
        fs = (SHADER_DIR / "cloth.frag").read_text(encoding="utf-8")
        self.prog = ctx.program(vertex_shader=vs, fragment_shader=fs)

        idx = []
        for r in range(n - 1):
            for c in range(n - 1):
                i00 = r * n + c
                i10 = r * n + (c + 1)
                i01 = (r + 1) * n + c
                i11 = (r + 1) * n + (c + 1)
                idx.extend([i00, i10, i11, i00, i11, i01])
        self.index_count = len(idx)
        self.ibo = ctx.buffer(np.array(idx, dtype=np.uint32).tobytes())

        self.vbo = ctx.buffer(reserve=n * n * 6 * 4, dynamic=True)
        self.vao = ctx.vertex_array(
            self.prog,
            [(self.vbo, "3f 3f", "in_pos", "in_normal")],
            self.ibo,
        )

        ctx.enable(moderngl.DEPTH_TEST | moderngl.BLEND)
        ctx.blend_func = (moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA)

        # Orthographic so world (x, y) maps to the screen exactly like the webcam &
        # the 2D hand skeleton — what you see your hand touch is what the physics touches.
        half = world_scale * 0.5
        proj = Matrix44.orthogonal_projection(-half, half, -half, half, 0.1, 50.0, dtype="f4")
        view = Matrix44.look_at(
            (0.0, 0.0, 2.4), (0.0, 0.0, 0.0), (0.0, 1.0, 0.0), dtype="f4"
        )
        self.prog["u_proj"].write(proj.tobytes())
        self.prog["u_view"].write(view.tobytes())
        self.prog["u_camera_pos"].value = (0.0, 0.0, 3.0)
        self.prog["u_tint"].value = (0.55, 0.55, 0.95)
        self.prog["u_metallic"].value = 1.0
        self._t = 0.0

        # ---- Skeleton pass: tracked hand landmarks in 2D image space (lines + joints) ----
        sk_vs = (SHADER_DIR / "skeleton.vert").read_text(encoding="utf-8")
        sk_fs = (SHADER_DIR / "skeleton.frag").read_text(encoding="utf-8")
        self.sk_prog = ctx.program(vertex_shader=sk_vs, fragment_shader=sk_fs)
        max_hands = 2
        self.sk_line_vbo = ctx.buffer(reserve=len(HAND_CONNECTIONS) * 2 * max_hands * 2 * 4, dynamic=True)
        self.sk_line_vao = ctx.vertex_array(self.sk_prog, [(self.sk_line_vbo, "2f", "in_uv")])
        self.sk_point_vbo = ctx.buffer(reserve=21 * max_hands * 2 * 4, dynamic=True)
        self.sk_point_vao = ctx.vertex_array(self.sk_prog, [(self.sk_point_vbo, "2f", "in_uv")])
        self._n_line_verts = 0
        self._n_point_verts = 0
        ctx.enable(moderngl.PROGRAM_POINT_SIZE)

    def set_background(self, rgb_frame):
        """Upload an RGB ndarray to the background texture."""
        if rgb_frame is None:
            return
        h, w = rgb_frame.shape[:2]
        if (w, h) != self.cam_size:
            # Reallocate if the camera resolution doesn't match what we expected.
            self.bg_texture.release()
            self.bg_texture = self.ctx.texture((w, h), 3)
            self.bg_texture.repeat_x = False
            self.bg_texture.repeat_y = False
            self.bg_texture.filter = (moderngl.LINEAR, moderngl.LINEAR)
            self.cam_size = (w, h)
        self.bg_texture.write(np.ascontiguousarray(rgb_frame).tobytes())
        self._has_bg = True

    def set_material(self, tint, metallic):
        self.prog["u_tint"].value = tuple(tint)
        self.prog["u_metallic"].value = float(metallic)

    def update_indices(self, idx_array):
        """Replace the triangle index buffer (used when the cloth tears). Count only shrinks."""
        self.ibo.write(idx_array.tobytes())
        self.index_count = len(idx_array)

    def set_skeleton(self, hands_landmarks):
        """hands_landmarks: list of (21, >=2) normalized image-space arrays, or None to hide.

        Uses only the x,y image coords so the skeleton overlays the webcam exactly.
        """
        if not hands_landmarks:
            self._n_line_verts = 0
            self._n_point_verts = 0
            return
        line_v = []
        point_v = []
        for lm in hands_landmarks:
            for i, j in HAND_CONNECTIONS:
                line_v.append((lm[i, 0], lm[i, 1]))
                line_v.append((lm[j, 0], lm[j, 1]))
            for k in range(21):
                point_v.append((lm[k, 0], lm[k, 1]))
        line_arr = np.asarray(line_v, dtype=np.float32)
        point_arr = np.asarray(point_v, dtype=np.float32)
        self.sk_line_vbo.write(line_arr.tobytes())
        self.sk_point_vbo.write(point_arr.tobytes())
        self._n_line_verts = len(line_v)
        self._n_point_verts = len(point_v)

    def draw(self, positions, normals):
        self.ctx.viewport = (0, 0, self.width, self.height)
        self.ctx.clear(0.02, 0.02, 0.03, 1.0)

        if self._has_bg:
            self.ctx.disable(moderngl.DEPTH_TEST)
            self.bg_texture.use(0)
            self.bg_vao.render(moderngl.TRIANGLES, vertices=3)
            self.ctx.enable(moderngl.DEPTH_TEST)

        verts = np.empty((positions.shape[0], 6), dtype=np.float32)
        verts[:, 0:3] = positions
        verts[:, 3:6] = normals
        self.vbo.write(verts.tobytes())

        self._t += 0.016
        self.prog["u_time"].value = self._t
        self.vao.render(moderngl.TRIANGLES, vertices=self.index_count)

        # Skeleton overlay on top (no depth test so tracking is always visible).
        if self._n_line_verts > 0:
            self.ctx.disable(moderngl.DEPTH_TEST)
            self.sk_prog["u_color"].value = (0.10, 1.0, 0.65)
            self.sk_prog["u_is_point"].value = 0
            self.sk_line_vao.render(moderngl.LINES, vertices=self._n_line_verts)
            self.sk_prog["u_is_point"].value = 1
            self.sk_prog["u_point_size"].value = 13.0
            self.sk_prog["u_color"].value = (1.0, 0.85, 0.2)
            self.sk_point_vao.render(moderngl.POINTS, vertices=self._n_point_verts)
            self.ctx.enable(moderngl.DEPTH_TEST)
