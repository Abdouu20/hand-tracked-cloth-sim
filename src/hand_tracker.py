"""Threaded webcam capture + MediaPipe HandLandmarker (Tasks API)."""
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/latest/hand_landmarker.task"
)
MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "hand_landmarker.task"


def _ensure_model():
    if MODEL_PATH.exists():
        return MODEL_PATH
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    print(f"[hand_tracker] downloading {MODEL_URL}", flush=True)
    try:
        with urllib.request.urlopen(MODEL_URL, timeout=15) as resp, open(MODEL_PATH, "wb") as out:
            out.write(resp.read())
        print(f"[hand_tracker] saved {MODEL_PATH}", flush=True)
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        raise RuntimeError(
            "Failed to download hand_landmarker.task (Google CDN may be blocked).\n"
            f"  URL : {MODEL_URL}\n"
            f"  Save: {MODEL_PATH}\n"
            f"Download manually (browser/VPN/scp from another machine) and place the file at the path above."
        ) from e
    return MODEL_PATH


class HandTracker:
    def __init__(self, cam_index=0, max_hands=2, det_conf=0.6, track_conf=0.5):
        self.cam_index = cam_index
        self.max_hands = max_hands
        self.det_conf = det_conf
        self.track_conf = track_conf
        self._lock = threading.Lock()
        self._latest = None
        self._latest_frame = None  # RGB ndarray for renderer background
        self._stop = threading.Event()
        self._thread = None

    def start(self):
        # Resolve the model before threading so failures surface on the main thread.
        _ensure_model()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self):
        cap = cv2.VideoCapture(self.cam_index, cv2.CAP_DSHOW)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_FPS, 60)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        base_opts = mp_python.BaseOptions(model_asset_path=str(MODEL_PATH))
        options = mp_vision.HandLandmarkerOptions(
            base_options=base_opts,
            running_mode=mp_vision.RunningMode.VIDEO,
            num_hands=self.max_hands,
            min_hand_detection_confidence=self.det_conf,
            min_tracking_confidence=self.track_conf,
        )

        with mp_vision.HandLandmarker.create_from_options(options) as landmarker:
            t0 = time.perf_counter()
            while not self._stop.is_set():
                ok, frame = cap.read()
                if not ok:
                    continue
                frame = cv2.flip(frame, 1)
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                ts_ms = int((time.perf_counter() - t0) * 1000)
                result = landmarker.detect_for_video(mp_image, ts_ms)

                snapshot = None
                if result.hand_landmarks:
                    snapshot = [
                        np.array([[p.x, p.y, p.z] for p in lm_list], dtype=np.float32)
                        for lm_list in result.hand_landmarks
                    ]
                with self._lock:
                    self._latest = snapshot
                    self._latest_frame = rgb
        cap.release()

    def latest(self):
        with self._lock:
            return self._latest

    def latest_frame(self):
        with self._lock:
            return self._latest_frame

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=1.0)
