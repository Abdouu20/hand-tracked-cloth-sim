"""GPU cloth simulation via Taichi: XPBD-style distance constraints + attractor pinning."""
import os

import numpy as np
import taichi as ti

# Allow override: e.g. TAICHI_ARCH=vulkan python main.py
_arch_map = {"cuda": ti.cuda, "vulkan": ti.vulkan, "opengl": ti.opengl, "cpu": ti.cpu}
_requested = os.environ.get("TAICHI_ARCH", "vulkan").lower()
_arch = _arch_map.get(_requested, ti.vulkan)
ti.init(arch=_arch, default_fp=ti.f32)


@ti.data_oriented
class ClothSim:
    def __init__(self, n=48, size=1.6, dt=1 / 60.0, substeps=4, iters=8,
                 y_offset=0.0, bounds=0.78):
        self.n = n
        self.size = size
        self.dt = dt
        self.substeps = substeps
        self.iters = iters
        self.y_offset = y_offset  # initial vertical placement
        self.bounds = bounds      # half-extent of the on-screen containment box (x, y)

        N = n * n
        self.N = N
        self.x = ti.Vector.field(3, dtype=ti.f32, shape=N)
        self.v = ti.Vector.field(3, dtype=ti.f32, shape=N)
        self.x_pred = ti.Vector.field(3, dtype=ti.f32, shape=N)
        self.inv_mass = ti.field(dtype=ti.f32, shape=N)
        self.normals = ti.Vector.field(3, dtype=ti.f32, shape=N)

        h = size / (n - 1)
        sqrt2 = float(np.sqrt(2))
        cons = []          # (i, j, rest_length)
        cons_break = []    # 1 = structural/shear (can tear), 0 = bending (never tears)
        for r in range(n):
            for c in range(n):
                i = r * n + c
                if c + 1 < n:
                    cons.append((i, r * n + (c + 1), h)); cons_break.append(1)
                if r + 1 < n:
                    cons.append((i, (r + 1) * n + c, h)); cons_break.append(1)
                if r + 1 < n and c + 1 < n:
                    cons.append((i, (r + 1) * n + (c + 1), h * sqrt2)); cons_break.append(1)
                    cons.append((r * n + (c + 1), (r + 1) * n + c, h * sqrt2)); cons_break.append(1)
                if c + 2 < n:
                    cons.append((i, r * n + (c + 2), 2 * h)); cons_break.append(0)
                if r + 2 < n:
                    cons.append((i, (r + 2) * n + c, 2 * h)); cons_break.append(0)
        self.M = len(cons)
        self.c_i = ti.field(dtype=ti.i32, shape=self.M)
        self.c_j = ti.field(dtype=ti.i32, shape=self.M)
        self.c_rest = ti.field(dtype=ti.f32, shape=self.M)
        self.breakable = ti.field(dtype=ti.i32, shape=self.M)
        self.broken = ti.field(dtype=ti.i32, shape=self.M)
        self.break_count = ti.field(dtype=ti.i32, shape=())
        c_arr = np.array(cons, dtype=np.float32)
        self.c_i.from_numpy(c_arr[:, 0].astype(np.int32))
        self.c_j.from_numpy(c_arr[:, 1].astype(np.int32))
        self.c_rest.from_numpy(c_arr[:, 2].astype(np.float32))
        self.breakable.from_numpy(np.array(cons_break, dtype=np.int32))

        # Edge -> constraint index, for deciding which triangles to drop when torn.
        edge_to_cons = {}
        for k, (a, b, _) in enumerate(cons):
            edge_to_cons[(min(a, b), max(a, b))] = k
        self._quad_cons = []  # per cell: constraint indices whose break tears that quad
        for r in range(n - 1):
            for c in range(n - 1):
                i00, i10 = r * n + c, r * n + c + 1
                i01, i11 = (r + 1) * n + c, (r + 1) * n + c + 1
                edges = [(i00, i10), (i10, i11), (i11, i01), (i01, i00), (i00, i11)]
                ks = [edge_to_cons[(min(a, b), max(a, b))]
                      for a, b in edges if (min(a, b), max(a, b)) in edge_to_cons]
                self._quad_cons.append(ks)
        self.tear_ratio = 3.5  # break a constraint stretched past this × its rest length
        self.topology_version = 0
        self._last_break_count = 0

        # Region grab: a pinch latches every particle within grab_radius and moves
        # them rigidly with the hand, so a whole handful of cloth follows your fingers.
        self.MAX_ATTRACTORS = 256
        self.attr_pos = ti.Vector.field(3, dtype=ti.f32, shape=self.MAX_ATTRACTORS)
        self.attr_idx = ti.field(dtype=ti.i32, shape=self.MAX_ATTRACTORS)
        self.n_attr = ti.field(dtype=ti.i32, shape=())
        self.grab_radius = 0.10  # radius of the cloth patch grabbed by one pinch

        # Hand capsules: each has two endpoints + radius. Two hands × 16 bones = 32 max.
        self.MAX_CAPSULES = 64
        self.cap_a = ti.Vector.field(3, dtype=ti.f32, shape=self.MAX_CAPSULES)
        self.cap_b = ti.Vector.field(3, dtype=ti.f32, shape=self.MAX_CAPSULES)
        self.cap_r = ti.field(dtype=ti.f32, shape=self.MAX_CAPSULES)
        self.n_cap = ti.field(dtype=ti.i32, shape=())

        self.gravity_y = -1.2     # gentle: free cloth sinks slowly so it's easy to handle
        self.gravity = ti.Vector.field(3, dtype=ti.f32, shape=())
        self.gravity[None] = ti.Vector([0.0, self.gravity_y, 0.0])
        self.damping = 1.8        # per-second velocity damping (settles swing, kills jitter)
        self.wind_strength = 0.3  # 0 = still air; ambient breeze that flutters the cloth
        self.stiffness = 0.5      # distance-constraint relaxation (lower = stretchier fabric)
        self._time = 0.0

        # Fabric presets: tint + metallic are read by the renderer via set_material().
        self.PRESETS = {
            "silk": dict(gravity=-0.8, damping=1.2, wind=0.6, stiffness=0.45,
                         tint=(0.55, 0.55, 0.95), metallic=1.0),
            "rubber": dict(gravity=-1.4, damping=2.2, wind=0.2, stiffness=0.22,
                           tint=(0.85, 0.30, 0.35), metallic=0.4),
            "leather": dict(gravity=-1.8, damping=3.5, wind=0.1, stiffness=0.6,
                            tint=(0.45, 0.28, 0.16), metallic=0.25),
        }
        self.tint = (0.55, 0.55, 0.95)
        self.metallic = 1.0
        self.throw_boost = 1.6  # velocity multiplier applied to a particle on pinch release
        self.frozen = False     # fist gesture toggles this; holds the cloth mid-air

        self._held = {}  # hand_id -> cloth particle index, while a pinch is active

        self._init_particles()

    @ti.kernel
    def _init_particles(self):
        h = self.size / (self.n - 1)
        for r, c in ti.ndrange(self.n, self.n):
            i = r * self.n + c
            self.x[i] = ti.Vector([
                (c - (self.n - 1) * 0.5) * h,
                (r - (self.n - 1) * 0.5) * h + self.y_offset,
                0.0,
            ])
            self.v[i] = ti.Vector([0.0, 0.0, 0.0])
            self.inv_mass[i] = 1.0  # free cloth: no fixed anchors

    @ti.kernel
    def _predict(self, dt: ti.f32, t: ti.f32, wind: ti.f32):
        damp = ti.max(0.0, 1.0 - self.damping * dt)
        for i in self.x:
            if self.inv_mass[i] > 0.0:
                self.v[i] *= damp
                # Ambient breeze: spatially+temporally varying so the sheet ripples.
                w = ti.Vector([
                    0.35 * ti.sin(t * 1.3 + self.x[i].y * 3.0),
                    0.10 * ti.sin(t * 1.7 + self.x[i].x * 2.0),
                    0.30 + 0.50 * ti.sin(t * 0.9 + self.x[i].x * 2.5),
                ]) * wind
                self.v[i] += (self.gravity[None] + w) * dt
                self.x_pred[i] = self.x[i] + self.v[i] * dt
            else:
                # Pinned: keep position, zero velocity.
                self.v[i] = ti.Vector([0.0, 0.0, 0.0])
                self.x_pred[i] = self.x[i]

    @ti.kernel
    def _solve_distance(self):
        # Jacobi-style parallel projection: races on x_pred are intentional;
        # convergence comes from running multiple iterations per substep.
        for k in range(self.M):
            if self.broken[k] == 0:
                i = self.c_i[k]
                j = self.c_j[k]
                wi = self.inv_mass[i]
                wj = self.inv_mass[j]
                w = wi + wj
                if w > 0.0:
                    d = self.x_pred[i] - self.x_pred[j]
                    l = d.norm() + 1e-8
                    n = d / l
                    C = l - self.c_rest[k]
                    s = self.stiffness
                    self.x_pred[i] += -wi / w * C * n * s
                    self.x_pred[j] += wj / w * C * n * s

    @ti.kernel
    def _pin_held(self):
        # Hard-pin held particles to their pinch-target every solver iteration.
        # The distance constraints stretch the rest of the mesh around the held point.
        for a in range(self.n_attr[None]):
            idx = self.attr_idx[a]
            if idx >= 0:
                self.x_pred[idx] = self.attr_pos[a]

    @ti.kernel
    def _solve_capsules(self):
        # For every free cloth particle, project it out of any hand capsule it has penetrated.
        n = self.n_cap[None]
        for i in self.x_pred:
            if self.inv_mass[i] > 0.0:
                for c in range(n):
                    a = self.cap_a[c]
                    b = self.cap_b[c]
                    r = self.cap_r[c]
                    ab = b - a
                    ab_len2 = ab.dot(ab) + 1e-8
                    t = (self.x_pred[i] - a).dot(ab) / ab_len2
                    t = ti.max(0.0, ti.min(1.0, t))
                    closest = a + ab * t
                    d = self.x_pred[i] - closest
                    dist = d.norm() + 1e-8
                    if dist < r:
                        n_dir = d / dist
                        self.x_pred[i] = closest + n_dir * r

    @ti.kernel
    def _solve_bounds(self, half: ti.f32):
        # Keep the free cloth inside the visible frame; floor at y=-half catches it.
        for i in self.x_pred:
            for d in ti.static(range(2)):  # x, y
                if self.x_pred[i][d] < -half:
                    self.x_pred[i][d] = -half
                elif self.x_pred[i][d] > half:
                    self.x_pred[i][d] = half
            if self.x_pred[i][2] < -0.5:
                self.x_pred[i][2] = -0.5
            elif self.x_pred[i][2] > 0.5:
                self.x_pred[i][2] = 0.5

    @ti.kernel
    def _update_velocity(self, dt: ti.f32):
        for i in self.x:
            self.v[i] = (self.x_pred[i] - self.x[i]) / dt
            self.x[i] = self.x_pred[i]

    @ti.kernel
    def _apply_tear(self, ratio: ti.f32):
        for k in range(self.M):
            if self.breakable[k] == 1 and self.broken[k] == 0:
                d = self.x[self.c_i[k]] - self.x[self.c_j[k]]
                if d.norm() > self.c_rest[k] * ratio:
                    self.broken[k] = 1
                    ti.atomic_add(self.break_count[None], 1)

    @ti.kernel
    def _freeze(self):
        for i in self.v:
            self.v[i] = ti.Vector([0.0, 0.0, 0.0])

    @ti.kernel
    def _boost(self, idx: ti.i32, factor: ti.f32):
        self.v[idx] *= factor

    @ti.kernel
    def _gust(self, d: ti.types.vector(3, ti.f32), strength: ti.f32):
        for i in self.x:
            if self.inv_mass[i] > 0.0:
                self.v[i] += d * strength

    @ti.kernel
    def _ripple(self, center: ti.types.vector(3, ti.f32), strength: ti.f32):
        for i in self.x:
            if self.inv_mass[i] > 0.0:
                off = self.x[i] - center
                dist = off.norm() + 1e-5
                # Outward + forward shove that falls off with distance.
                dir = off / dist
                falloff = ti.exp(-dist * 2.0)
                self.v[i] += (dir + ti.Vector([0.0, 0.0, 1.0])) * strength * falloff

    @ti.kernel
    def _compute_normals(self):
        for i in self.normals:
            self.normals[i] = ti.Vector([0.0, 0.0, 0.0])
        for r, c in ti.ndrange(self.n - 1, self.n - 1):
            i00 = r * self.n + c
            i10 = r * self.n + (c + 1)
            i01 = (r + 1) * self.n + c
            i11 = (r + 1) * self.n + (c + 1)
            e1 = self.x[i10] - self.x[i00]
            e2 = self.x[i01] - self.x[i00]
            cA = e1.cross(e2)
            nA = cA / (cA.norm() + 1e-8)  # safe for degenerate triangles
            self.normals[i00] += nA
            self.normals[i10] += nA
            self.normals[i01] += nA
            e3 = self.x[i01] - self.x[i11]
            e4 = self.x[i10] - self.x[i11]
            cB = e3.cross(e4)
            nB = cB / (cB.norm() + 1e-8)
            self.normals[i10] += nB
            self.normals[i01] += nB
            self.normals[i11] += nB
        for i in self.normals:
            self.normals[i] = self.normals[i] / (self.normals[i].norm() + 1e-8)

    def _update_grabs(self, grabs):
        """Region grab: each pinch latches a patch of particles and moves them rigidly.

        self._held maps hand_id -> (indices ndarray, offsets ndarray) captured at grab time.
        """
        active_ids = set()
        x_np = None  # lazily fetched if needed

        for g in grabs:
            hid = g["hand_id"]
            active_ids.add(hid)
            if hid not in self._held:  # new pinch -> grab a whole patch
                if x_np is None:
                    x_np = self.x.to_numpy()
                p = g["pos"]
                d2 = np.sum((x_np - p) ** 2, axis=1)
                within = np.where(d2 < self.grab_radius ** 2)[0]
                if len(within) > 0:
                    offsets = (x_np[within] - p).astype(np.float32)
                    self._held[hid] = (within.astype(np.int32), offsets)

        # Release: kick every freed particle so a flick throws the cloth.
        for hid in list(self._held.keys()):
            if hid not in active_ids:
                for idx in self._held[hid][0]:
                    self._boost(int(idx), self.throw_boost)
                del self._held[hid]

        # Build attractor arrays: target = current pinch point + the particle's grab-time offset.
        grab_pos = {g["hand_id"]: g["pos"] for g in grabs}
        idx_chunks, pos_chunks = [], []
        for hid, (indices, offsets) in self._held.items():
            if hid in grab_pos:
                idx_chunks.append(indices)
                pos_chunks.append(grab_pos[hid] + offsets)

        idx_arr = np.full(self.MAX_ATTRACTORS, -1, dtype=np.int32)
        pos_arr = np.zeros((self.MAX_ATTRACTORS, 3), dtype=np.float32)
        n = 0
        if idx_chunks:
            all_idx = np.concatenate(idx_chunks)
            all_pos = np.concatenate(pos_chunks)
            n = min(len(all_idx), self.MAX_ATTRACTORS)
            idx_arr[:n] = all_idx[:n]
            pos_arr[:n] = all_pos[:n]
        self.attr_idx.from_numpy(idx_arr)
        self.attr_pos.from_numpy(pos_arr)
        self.n_attr[None] = n

    def _set_capsules(self, capsules_np):
        """capsules_np: (M, 7) array — columns [ax, ay, az, bx, by, bz, radius]."""
        m = min(len(capsules_np), self.MAX_CAPSULES)
        a_arr = np.zeros((self.MAX_CAPSULES, 3), dtype=np.float32)
        b_arr = np.zeros((self.MAX_CAPSULES, 3), dtype=np.float32)
        r_arr = np.zeros(self.MAX_CAPSULES, dtype=np.float32)
        if m > 0:
            a_arr[:m] = capsules_np[:m, 0:3]
            b_arr[:m] = capsules_np[:m, 3:6]
            r_arr[:m] = capsules_np[:m, 6]
        self.cap_a.from_numpy(a_arr)
        self.cap_b.from_numpy(b_arr)
        self.cap_r.from_numpy(r_arr)
        self.n_cap[None] = m

    def step(self, grabs, capsules):
        """grabs: list of {hand_id, pos, newly_pinched}. capsules: (M, 7) ndarray."""
        if self.frozen:
            return  # held mid-air; positions/normals unchanged until unfrozen
        self._update_grabs(grabs)
        self._set_capsules(capsules)
        sub_dt = self.dt / self.substeps
        for _ in range(self.substeps):
            self._time += sub_dt
            self._predict(sub_dt, self._time, self.wind_strength)
            for _ in range(self.iters):
                self._solve_distance()
                self._solve_capsules()
                self._pin_held()
                self._solve_bounds(self.bounds)
            self._update_velocity(sub_dt)
        self._apply_tear(self.tear_ratio)
        # Bump topology version when new constraints have torn (drives IBO rebuild).
        bc = self.break_count[None]
        if bc != self._last_break_count:
            self._last_break_count = bc
            self.topology_version += 1
        self._compute_normals()

    # ---- Feature hooks (called from main on gesture / key events) ----

    def set_preset(self, name):
        p = self.PRESETS.get(name)
        if p is None:
            return
        self.gravity_y = p["gravity"]
        self.gravity[None] = ti.Vector([0.0, p["gravity"], 0.0])
        self.damping = p["damping"]
        self.wind_strength = p["wind"]
        self.stiffness = p["stiffness"]
        self.tint = p["tint"]
        self.metallic = p["metallic"]

    def freeze(self):
        self.frozen = not self.frozen
        if not self.frozen:
            self._freeze()  # zero residual velocity so it resumes from rest

    def gust(self, direction, strength):
        self._gust(ti.Vector([float(direction[0]), float(direction[1]), float(direction[2])]), float(strength))

    def ripple(self, center, strength):
        self._ripple(ti.Vector([float(center[0]), float(center[1]), float(center[2])]), float(strength))

    def reset(self):
        self.broken.fill(0)
        self.break_count[None] = 0
        self._last_break_count = 0
        self._held = {}
        self.n_attr[None] = 0
        self.frozen = False
        self._init_particles()
        self.topology_version += 1

    def get_alive_indices(self):
        """Triangle index array with torn quads removed."""
        broken = self.broken.to_numpy()
        n = self.n
        idx = []
        for q, ks in enumerate(self._quad_cons):
            if any(broken[k] for k in ks):
                continue
            r, c = divmod(q, n - 1)
            i00, i10 = r * n + c, r * n + c + 1
            i01, i11 = (r + 1) * n + c, (r + 1) * n + c + 1
            idx.extend((i00, i10, i11, i00, i11, i01))
        return np.array(idx, dtype=np.uint32)

    def get_buffers(self):
        return self.x.to_numpy(), self.normals.to_numpy()
