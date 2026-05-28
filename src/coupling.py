"""Map MediaPipe hand landmarks to (1) pinch grabs and (2) capsule colliders for the cloth."""
import numpy as np

WRIST = 0
THUMB_TIP = 4
INDEX_TIP = 8
MIDDLE_MCP = 9

# Pinch hysteresis: must close BELOW _ON to start a grab, must open ABOVE _OFF to release.
# The gap between them stops jitter from flickering the grab on/off.
PINCH_ON = 0.35   # thumb-index distance as fraction of palm length to START a pinch
PINCH_OFF = 0.60  # ... to RELEASE it

# Hand bones as (landmark_a, landmark_b, radius_as_fraction_of_palm_length).
# Smaller distal segments get thinner radii so cloth can fit between fingers.
_HAND_BONES = [
    # thumb: CMC -> MCP -> IP -> TIP
    (1, 2, 0.16), (2, 3, 0.14), (3, 4, 0.12),
    # index
    (5, 6, 0.14), (6, 7, 0.12), (7, 8, 0.10),
    # middle
    (9, 10, 0.16), (10, 11, 0.13), (11, 12, 0.11),
    # ring
    (13, 14, 0.14), (14, 15, 0.12), (15, 16, 0.10),
    # pinky
    (17, 18, 0.13), (18, 19, 0.11), (19, 20, 0.09),
]
_PALM_RADIUS_RATIO = 0.30  # palm capsule is fatter
_MCP_INDICES = (5, 9, 13, 17)
_FINGER_TIPS = (8, 12, 16, 20)   # index, middle, ring, pinky tips
_FINGER_MCPS = (5, 9, 13, 17)

# Gesture thresholds (openness = avg fingertip->MCP distance / palm length;
# ~0.8+ when fingers are extended, ~0.35 when curled into a fist).
OPEN_PALM = 0.80      # above this = fingers extended (open palm)
FIST = 0.50           # below this = fingers curled (fist)
GUST_SPEED = 0.10     # min palm world-speed/frame to fire a wind gust
SPREAD_SPEED = 0.12   # min growth/frame in two-hand distance to fire a ripple
GESTURE_COOLDOWN = 18  # frames between repeat firings of the same gesture


class HandCoupler:
    def __init__(self, cloth_size=1.6, depth_scale=1.5, smoothing=0.35):
        self.cloth_size = cloth_size
        self.depth_scale = depth_scale
        self.smoothing = smoothing
        self._prev_pos = {}
        self._pinch_state = {}  # hand_id -> bool, for pinch hysteresis
        self._fist_state = {}   # hand_id -> bool, for fist transition detection
        self._prev_palm = {}    # hand_id -> palm center (world) last frame
        self._prev_two_dist = None
        self._cool = {"gust": 0, "ripple": 0}

    def _to_world(self, lm):
        out = np.empty_like(lm)
        out[:, 0] = (lm[:, 0] - 0.5) * self.cloth_size
        out[:, 1] = (0.5 - lm[:, 1]) * self.cloth_size
        out[:, 2] = -lm[:, 2] * self.depth_scale
        return out

    def update(self, hands_landmarks):
        """Return (grabs, capsules, gestures).

        grabs: list of dicts {hand_id, pos, newly_pinched} for currently-pinching hands.
        capsules: ndarray (M, 7) where each row is [ax, ay, az, bx, by, bz, radius].
        gestures: list of dicts, e.g. {"type":"freeze"} / {"type":"gust","dir",...} / {"type":"ripple",...}.
        """
        for key in self._cool:
            if self._cool[key] > 0:
                self._cool[key] -= 1

        if not hands_landmarks:
            self._prev_pos = {}
            self._pinch_state = {}
            self._fist_state = {}
            self._prev_palm = {}
            self._prev_two_dist = None
            return [], np.empty((0, 7), dtype=np.float32), []

        grabs = []
        new_prev = {}
        new_pinch_state = {}
        new_fist_state = {}
        new_palm = {}
        cap_rows = []
        gestures = []
        palms = []  # palm_center_world per processed hand, for ripple

        for h_idx, lm in enumerate(hands_landmarks[:2]):
            world = self._to_world(lm)
            palm_len = float(np.linalg.norm(world[WRIST] - world[MIDDLE_MCP]))
            if palm_len < 1e-4:
                continue
            palm_px = float(np.linalg.norm(lm[WRIST, :2] - lm[MIDDLE_MCP, :2]))

            # --- Bone + palm capsules (always, regardless of gesture) ---
            for a_idx, b_idx, r_ratio in _HAND_BONES:
                a, b = world[a_idx], world[b_idx]
                cap_rows.append([a[0], a[1], a[2], b[0], b[1], b[2], r_ratio * palm_len])
            mcp_centroid = np.mean(world[list(_MCP_INDICES)], axis=0)
            cap_rows.append([
                world[WRIST, 0], world[WRIST, 1], world[WRIST, 2],
                mcp_centroid[0], mcp_centroid[1], mcp_centroid[2],
                _PALM_RADIUS_RATIO * palm_len,
            ])

            # --- Hand pose: openness + palm center/velocity ---
            openness = float(np.mean([
                np.linalg.norm(lm[t, :2] - lm[m, :2]) for t, m in zip(_FINGER_TIPS, _FINGER_MCPS)
            ]) / palm_px) if palm_px > 1e-4 else 1.0
            palm_center = world[list(_MCP_INDICES) + [WRIST]].mean(axis=0)
            new_palm[h_idx] = palm_center
            palms.append(palm_center)

            is_fist = openness < FIST
            new_fist_state[h_idx] = is_fist

            # Fist: toggle freeze on the open->fist transition. Suppresses pinch this frame.
            if is_fist:
                if not self._fist_state.get(h_idx, False):
                    gestures.append({"type": "freeze"})
                continue  # a fist neither pinches nor gusts

            # --- Pinch detection with hysteresis (image-space distance / palm length) ---
            pinch_px = float(np.linalg.norm(lm[THUMB_TIP, :2] - lm[INDEX_TIP, :2]))
            ratio = pinch_px / palm_px if palm_px > 1e-4 else 1.0
            if self._pinch_state.get(h_idx, False):
                is_pinching = ratio < PINCH_OFF
            else:
                is_pinching = ratio < PINCH_ON
            new_pinch_state[h_idx] = is_pinching

            if is_pinching:
                mid = (world[THUMB_TIP] + world[INDEX_TIP]) * 0.5
                pos = mid.astype(np.float32)
                prev = self._prev_pos.get(h_idx)
                if prev is not None:
                    pos = self.smoothing * prev + (1.0 - self.smoothing) * pos
                new_prev[h_idx] = pos
                grabs.append({
                    "hand_id": h_idx,
                    "pos": pos,
                    "newly_pinched": h_idx not in self._prev_pos,
                })

            # Open palm pushed fast -> directional wind gust.
            prev_palm = self._prev_palm.get(h_idx)
            if openness > OPEN_PALM and prev_palm is not None and self._cool["gust"] == 0:
                vel = palm_center - prev_palm
                speed = float(np.linalg.norm(vel))
                if speed > GUST_SPEED:
                    gestures.append({
                        "type": "gust",
                        "dir": (vel / speed).astype(np.float32),
                        "strength": min(speed * 30.0, 6.0),
                    })
                    self._cool["gust"] = GESTURE_COOLDOWN

        # Two hands spreading apart fast -> ripple shockwave from the midpoint.
        if len(palms) == 2:
            c0, c1 = palms[0], palms[1]
            dist = float(np.linalg.norm(c0 - c1))
            if self._prev_two_dist is not None and self._cool["ripple"] == 0:
                if dist - self._prev_two_dist > SPREAD_SPEED:
                    gestures.append({
                        "type": "ripple",
                        "center": ((c0 + c1) * 0.5).astype(np.float32),
                        "strength": 4.0,
                    })
                    self._cool["ripple"] = GESTURE_COOLDOWN
            self._prev_two_dist = dist
        else:
            self._prev_two_dist = None

        self._prev_pos = new_prev
        self._pinch_state = new_pinch_state
        self._fist_state = new_fist_state
        self._prev_palm = new_palm
        capsules = np.array(cap_rows, dtype=np.float32) if cap_rows else np.empty((0, 7), dtype=np.float32)
        return grabs, capsules, gestures
