"""OBSBOT PTZ camera for data collection: video capture + pan/tilt/zoom client.

PTZCamera  grabs the camera's MJPEG stream with OpenCV (V4L2) in a background thread.
           - get_aligned(ts) decodes only the frames that observations need, at a reduced
             JPEG scale, so the 10 Hz loop stays cheap even at 1920x1080.
           - start_recording() pipes the original JPEG frames to ffmpeg (H.264), so the
             full-resolution video is written by a separate process with no re-decoding in
             Python. The capture time of every written frame is saved to a .npy file.
           It offers the parts of MultiRealsense's interface that RealEnv uses
           (start/stop/is_ready/n_cameras/restart_put/start_recording/stop_recording).

PTZClient  talks to pyobsbot/ptz_server.py over ZMQ (the OBSBOT SDK can't load on
           Ubuntu 20.04, so the server runs in Docker). Commands are absolute targets
           in degrees / zoom ratio; state is the measured gimbal motor angles + zoom.
           pan + = left, tilt + = down (SDK motor angles).
"""
import collections
import json
import os
import queue
import subprocess
import threading
import time
from typing import Optional

import cv2
import numpy as np
import zmq

from solar.panda_env.common.cv2_util import get_image_transform

# Gimbal limits (deg). Tilt is kept inside the -85..85 soft range: past ~-90 the
# Tiny 2 Lite ignores absolute tilt commands (see ptz_server.unstick_tilt).
PAN_LIMIT = 130.0
TILT_LIMIT = 85.0
ZOOM_MIN = 1.0


def find_obsbot_device(name="OBSBOT"):
    """Return the V4L2 index (int) of the OBSBOT capture node, found by name.

    Device numbers change when the camera re-enumerates (replug, SDK reset), and other
    cameras (RealSense) often take /dev/video0, so never hard-code it.
    """
    base = "/sys/class/video4linux"
    found = []
    for n in os.listdir(base) if os.path.isdir(base) else []:
        try:
            with open(f"{base}/{n}/name") as f:
                dev_name = f.read()
            with open(f"{base}/{n}/index") as f:
                index = f.read().strip()
        except OSError:
            continue
        if name.upper() in dev_name.upper() and index == "0" and n[5:].isdigit():
            found.append(int(n[5:]))
    if not found:
        raise RuntimeError(f"No {name} camera in {base}. Is it plugged in? (v4l2-ctl --list-devices)")
    return min(found)


def _parse_device(device):
    """None/'auto' -> auto-detect; '7' or 7 -> 7; '/dev/video7' -> 7."""
    if device is None or str(device).lower() == "auto":
        return find_obsbot_device()
    s = str(device)
    if s.startswith("/dev/video"):
        s = os.path.basename(os.path.realpath(s))[5:]
    return int(s)


_REDUCE_FLAGS = {1: cv2.IMREAD_COLOR, 2: cv2.IMREAD_REDUCED_COLOR_2,
                 4: cv2.IMREAD_REDUCED_COLOR_4, 8: cv2.IMREAD_REDUCED_COLOR_8}


class PTZCamera:
    n_cameras = 1

    def __init__(self,
                 device=None,
                 capture_resolution=(1920, 1080),
                 capture_fps=30,
                 obs_resolution=(640, 360),
                 buffer_size=90,
                 record_codec="libx264",
                 record_preset="veryfast",
                 record_crf=21,
                 verbose=False):
        self.device = _parse_device(device)
        self.capture_resolution = tuple(capture_resolution)
        self.capture_fps = capture_fps
        self.obs_resolution = tuple(obs_resolution)
        self.record_codec = record_codec
        self.record_preset = record_preset
        self.record_crf = record_crf
        self.verbose = verbose

        cw, ch = self.capture_resolution
        ow, oh = self.obs_resolution
        self.reduce = max(f for f in (1, 2, 4, 8) if cw // f >= ow and ch // f >= oh)
        self._obs_tf = get_image_transform(
            input_res=(cw // self.reduce, ch // self.reduce), output_res=self.obs_resolution, bgr_to_rgb=True)

        self._frames = collections.deque(maxlen=buffer_size)   # (timestamp, jpeg uint8 1-D)
        self._lock = threading.Lock()
        self._decoded = collections.OrderedDict()              # timestamp -> obs image (RGB)
        self._thread = None
        self._running = False
        self._error = None
        self._n_frames = 0

        # recording
        self._rec_lock = threading.Lock()
        self._rec_queue = None
        self._rec_thread = None
        self._rec_proc = None
        self._rec_start = None
        self._rec_ts = []
        self._rec_dropped = 0
        self._rec_ts_path = None
        self.next_timestamps_path = None   # set by the env before start_recording

    # ------------------------------------------------------------------ lifecycle
    @property
    def cameras(self):
        return [self]

    def start(self, wait=True):
        if self._thread is not None:
            return
        self._running = True
        self._thread = threading.Thread(target=self._capture_loop, name="ptz-capture", daemon=True)
        self._thread.start()
        if wait:
            self.start_wait()

    def start_wait(self, timeout=10.0):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self._error:
                raise RuntimeError(self._error)
            if self.is_ready:
                return
            time.sleep(0.05)
        raise RuntimeError(f"PTZ camera /dev/video{self.device} sent no frames in {timeout:.0f} s "
                           "(is another program, e.g. ffplay, using it?)")

    def stop(self, wait=True):
        self.stop_recording()
        self._running = False
        if wait:
            self.stop_wait()

    def stop_wait(self):
        if self._thread is not None:
            self._thread.join(timeout=3.0)
            self._thread = None

    @property
    def is_ready(self):
        with self._lock:
            return bool(self._frames) and time.time() - self._frames[-1][0] < 1.0

    # ------------------------------------------------------------------ capture
    def _capture_loop(self):
        cap = cv2.VideoCapture(self.device, cv2.CAP_V4L2)
        if not cap.isOpened():
            self._error = f"cannot open /dev/video{self.device}"
            return
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.capture_resolution[0])
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.capture_resolution[1])
        cap.set(cv2.CAP_PROP_FPS, self.capture_fps)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        cap.set(cv2.CAP_PROP_CONVERT_RGB, 0)   # hand back the camera's JPEG bytes, undecoded
        got = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        if got != self.capture_resolution:
            self._error = f"camera gave {got}, asked for {self.capture_resolution}"
            cap.release()
            return
        print(f"[PTZCamera] /dev/video{self.device} {got[0]}x{got[1]} MJPEG @ {self.capture_fps} fps, "
              f"obs {self.obs_resolution[0]}x{self.obs_resolution[1]} (decode 1/{self.reduce})", flush=True)
        try:
            while self._running:
                ok, buf = cap.read()
                t = time.time()
                if not ok or buf is None or buf.size < 4:
                    time.sleep(0.005)
                    continue
                jpeg = buf.reshape(-1).copy()
                with self._lock:
                    self._frames.append((t, jpeg))
                    self._n_frames += 1
                self._record_frame(t, jpeg)
        finally:
            cap.release()

    # ------------------------------------------------------------------ observations
    def _decode(self, t, jpeg):
        img = self._decoded.get(t)
        if img is None:
            bgr = cv2.imdecode(jpeg, _REDUCE_FLAGS[self.reduce])
            if bgr is None:
                return None
            img = np.ascontiguousarray(self._obs_tf(bgr))
            self._decoded[t] = img
            while len(self._decoded) > 16:
                self._decoded.popitem(last=False)
        return img

    def get_aligned(self, timestamps):
        """For each t, the latest frame captured before t (else the oldest held).

        Returns (images (k,H,W,3) uint8 RGB, frame_timestamps (k,)).
        """
        with self._lock:
            frames = list(self._frames)
        if not frames:
            raise RuntimeError("PTZ camera has no frames")
        ts = np.array([f[0] for f in frames])
        imgs, out_ts = [], []
        prev = None
        for t in timestamps:
            i = int(np.searchsorted(ts, t, side="left")) - 1
            i = max(i, 0)
            img = self._decode(*frames[i])
            # corrupt JPEG: fall back to a neighbour
            j = i
            while img is None and j > 0:
                j -= 1
                img = self._decode(*frames[j])
            if img is None:
                img = prev if prev is not None else np.zeros(
                    (self.obs_resolution[1], self.obs_resolution[0], 3), np.uint8)
            imgs.append(img)
            out_ts.append(frames[j][0])
            prev = img
        return np.stack(imgs), np.array(out_ts)

    def latest_timestamp(self):
        with self._lock:
            return self._frames[-1][0] if self._frames else None

    # ------------------------------------------------------------------ recording
    def restart_put(self, start_time):
        pass   # MultiRealsense API; frames are always buffered here

    def start_recording(self, video_path, start_time=None):
        if isinstance(video_path, (list, tuple)):
            video_path = video_path[0]
        self.stop_recording()
        cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
               "-f", "mjpeg", "-framerate", str(self.capture_fps), "-i", "pipe:0",
               "-c:v", self.record_codec]
        if self.record_codec == "libx264":
            cmd += ["-preset", self.record_preset, "-crf", str(self.record_crf)]
        cmd += ["-pix_fmt", "yuv420p", str(video_path)]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        q = queue.Queue(maxsize=4 * self.capture_fps)
        with self._rec_lock:
            self._rec_proc = proc
            self._rec_queue = q
            self._rec_start = time.time() if start_time is None else float(start_time)
            self._rec_ts = []
            self._rec_dropped = 0
            self._rec_ts_path = self.next_timestamps_path
            self._rec_path = str(video_path)
        self._rec_thread = threading.Thread(target=self._writer_loop, args=(proc, q), daemon=True)
        self._rec_thread.start()

    def _record_frame(self, t, jpeg):
        with self._rec_lock:
            if self._rec_queue is None or t < self._rec_start:
                return
            try:
                self._rec_queue.put_nowait(jpeg)
                self._rec_ts.append(t)
            except queue.Full:
                self._rec_dropped += 1

    @staticmethod
    def _writer_loop(proc, q):
        while True:
            jpeg = q.get()
            if jpeg is None:
                break
            try:
                proc.stdin.write(jpeg.tobytes())
            except (BrokenPipeError, ValueError):
                break

    def stop_recording(self):
        with self._rec_lock:
            proc, q = self._rec_proc, self._rec_queue
            ts, dropped, ts_path, path = self._rec_ts, self._rec_dropped, self._rec_ts_path, getattr(self, "_rec_path", None)
            self._rec_proc = self._rec_queue = None
        if proc is None:
            return
        q.put(None)
        if self._rec_thread is not None:
            self._rec_thread.join(timeout=10.0)
        try:
            proc.stdin.close()
        except OSError:
            pass
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()
        if ts_path:
            os.makedirs(os.path.dirname(ts_path), exist_ok=True)
            np.save(ts_path, np.asarray(ts, dtype=np.float64))
        msg = f"[PTZCamera] wrote {len(ts)} frames -> {path}"
        if len(ts) > 1:
            msg += f" ({(len(ts) - 1) / (ts[-1] - ts[0]):.1f} fps)"
        if dropped:
            msg += f"; dropped {dropped} (encoder too slow)"
        print(msg, flush=True)


class PTZClient:
    """ZMQ client for pyobsbot/ptz_server.py."""

    def __init__(self, cmd_endpoint="tcp://127.0.0.1:5570", state_endpoint="tcp://127.0.0.1:5571",
                 stale_seconds=0.5, zoom_max=2.0):
        self.stale_seconds = float(stale_seconds)
        self.zoom_max = float(zoom_max)
        self.ctx = zmq.Context()
        self.push = self.ctx.socket(zmq.PUSH)
        self.push.setsockopt(zmq.LINGER, 0)
        self.push.setsockopt(zmq.SNDHWM, 4)
        self.push.connect(cmd_endpoint)
        self.sub = self.ctx.socket(zmq.SUB)
        self.sub.setsockopt(zmq.LINGER, 0)
        self.sub.setsockopt(zmq.CONFLATE, 1)
        self.sub.setsockopt(zmq.SUBSCRIBE, b"")
        self.sub.connect(state_endpoint)
        self.endpoints = (cmd_endpoint, state_endpoint)
        self.latest = None
        self.last_target = None   # (pan, tilt, zoom) last sent with send_target, after clamping
        self._last_warn = 0.0

    def clamp(self, pan, tilt, zoom):
        return (float(np.clip(pan, -PAN_LIMIT, PAN_LIMIT)),
                float(np.clip(tilt, -TILT_LIMIT, TILT_LIMIT)),
                float(np.clip(zoom, ZOOM_MIN, self.zoom_max)))

    def poll(self):
        try:
            while True:
                msg = json.loads(self.sub.recv(flags=zmq.NOBLOCK))
                if msg.get("ok", True):
                    self.latest = msg
        except zmq.Again:
            pass
        return self.latest

    def is_fresh(self):
        s = self.poll()
        return s is not None and abs(time.time() - s["t"]) <= self.stale_seconds

    def wait_ready(self, timeout=10.0):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self.is_fresh():
                return self.latest
            time.sleep(0.05)
        raise RuntimeError(
            f"No PTZ state on {self.endpoints[1]} within {timeout:.0f} s. Start the server first:\n"
            "    cd ~/Project/PTZ-Camera/PTZ-Camera/pyobsbot && ./docker-run.sh python3 ptz_server.py")

    def state(self):
        """(pan, tilt, zoom) measured, and its unix timestamp. NaN if no state yet."""
        s = self.poll()
        if s is None:
            return np.full(3, np.nan, np.float32), np.nan
        return np.array([s["pan"], s["tilt"], s["zoom"]], np.float32), float(s["t"])

    def _send(self, msg):
        try:
            self.push.send_string(json.dumps(msg), flags=zmq.NOBLOCK)
        except zmq.Again:
            now = time.time()
            if now - self._last_warn > 2.0:
                print("[PTZClient] command not sent (server not connected?)", flush=True)
                self._last_warn = now

    def send_target(self, pan, tilt, zoom):
        pan, tilt, zoom = self.clamp(pan, tilt, zoom)
        self.last_target = np.array([pan, tilt, zoom])
        self._send({"cmd": "target", "pan": pan, "tilt": tilt, "zoom": zoom})

    def home(self):
        self.last_target = np.array([0.0, 0.0, 1.0])
        self._send({"cmd": "home"})

    def set_ai(self, mode="none"):
        self._send({"cmd": "ai", "mode": mode})

    def close(self):
        self.push.close(0)
        self.sub.close(0)
        self.ctx.term()
