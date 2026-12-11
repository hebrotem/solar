"""GelSight Mini recorder. Replaces TactileRecorderR15; no ROS / rosbridge needed.

The sensor runs in its own process so that image processing can never slow down
the robot control loop. Uses the GelSight SDK (gsrobotics, Python >= 3.9).

get_obs() returns, for the newest frame:
    image     (240, 320, 3) uint8    BGR, like the R1.5 recorder
    shear3d   (7, 9, 3)     float32  [indent, dx, dy] per marker, dx/dy in pixels
    markers   (7, 9, 2)     float32  untouched marker positions (x, y)
    depth     (240, 320)    float32  only if depth is enabled
It returns {} if there is no fresh frame.

Test without the robot:
    python gelsight_mini_recorder.py --gsrobotics /path/to/gsrobotics
"""
import argparse
import glob
import multiprocessing as mp
import os
import queue
import signal
import sys
import threading
import time
import traceback

import cv2
import numpy as np

H, W = 240, 320
ROWS, COLS = 7, 9
WARMUP_FRAMES = 30      # let the camera exposure settle
DEPTH_ZERO_FRAMES = 50  # the SDK averages this many untouched frames
STALE_AFTER = 0.5       # seconds


def obs_example(enable_depth):
    out = {
        'image': np.zeros((H, W, 3), dtype=np.uint8),
        'shear3d': np.zeros((ROWS, COLS, 3), dtype=np.float32),
        'markers': np.zeros((ROWS, COLS, 2), dtype=np.float32),
    }
    if enable_depth:
        out['depth'] = np.zeros((H, W), dtype=np.float32)
    return out


def find_device(device=None):
    """Path of the GelSight Mini. device: None (auto), a path, or part of its name."""
    if device and os.path.exists(device):
        return device
    paths = sorted(glob.glob('/dev/v4l/by-id/*video-index0'))
    hits = [p for p in paths if (device or 'gelsight').lower() in os.path.basename(p).lower()]
    if len(hits) == 1:
        return hits[0]

    import subprocess
    for raw in sorted(glob.glob('/dev/video*')):
        try:
            info = subprocess.run(
                ['v4l2-ctl', '--device', raw, '--all'],
                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                text=True, timeout=1.0,
            )
            if 'GelSight' in info.stdout:
                return raw
        except Exception:
            pass

    raise RuntimeError(f"Expected 1 GelSight Mini, found {hits}. All cameras: {paths}. "
                       "Choose one with --gelsight-device.")


def order_grid(points_xy):
    """(63, 2) unordered (x, y) -> (7, 9, 2), rows top to bottom, columns left to right."""
    pts = np.asarray(points_xy, dtype=np.float32)
    if len(pts) != ROWS * COLS:
        raise ValueError(f"found {len(pts)} markers, expected {ROWS * COLS}")
    rows = pts[np.argsort(pts[:, 1])].reshape(ROWS, COLS, 2)
    for a, b in zip(rows[:-1], rows[1:]):
        if a[:, 1].max() >= b[:, 1].min():
            raise ValueError("marker rows overlap: something touches the gel or it is rotated")
    return np.stack([r[np.argsort(r[:, 0])] for r in rows])


def detect_markers(frame_rgb):
    from utilities.marker_tracker import MarkerTracker
    centers = MarkerTracker(np.float32(frame_rgb) / 255.0).initial_marker_center  # (row, col)
    return order_grid(np.asarray(centers)[:, ::-1])


class MarkerFlow:
    """Lucas-Kanade tracking, same settings as the SDK's demo_markertracker.py."""
    LK = dict(winSize=(15, 15), maxLevel=2,
              criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03))

    def __init__(self, frame_rgb):
        self.init = detect_markers(frame_rgb)
        self.pts = self.init.reshape(-1, 1, 2).copy()
        self.gray = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2GRAY)

    def update(self, frame_rgb):
        gray = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2GRAY)
        new, ok, _ = cv2.calcOpticalFlowPyrLK(self.gray, gray, self.pts, None, **self.LK)
        ok = ok.reshape(-1) == 1
        self.pts[ok] = new[ok]       # a lost marker keeps its last position
        self.gray = gray
        return self.pts.reshape(ROWS, COLS, 2)


class DepthWorker(threading.Thread):
    """Depth is slower than the camera, so it always works on the newest frame."""

    def __init__(self, sdk):
        super().__init__(daemon=True)
        from utilities.reconstruction import Reconstruction3D
        self.make = lambda: Reconstruction3D(image_width=W, image_height=H, use_gpu=False)
        self.model = os.path.join(sdk, 'models', 'nnmini.pt')
        self.frame = self.depth = self.error = None
        self.new = threading.Event()
        self.zero()

    def zero(self):
        rec = self.make()
        if rec.load_nn(self.model) is None:
            raise RuntimeError(f"cannot load {self.model}")
        self.rec, self.depth = rec, None

    def run(self):
        while True:
            self.new.wait()
            self.new.clear()
            rec, frame = self.rec, self.frame
            try:
                # the SDK's 3D demo feeds the network BGR; 0..70 masks the markers
                d = rec.get_depthmap(frame, markers_threshold=(0, 70))[0]
                if rec is self.rec and rec.depth_map_zero_counter > DEPTH_ZERO_FRAMES:
                    self.depth = np.nan_to_num(d).astype(np.float32)
            except Exception:
                self.error = traceback.format_exc()
                return


def _run(cfg, bufs, stamp, lock, stop, cmds):
    signal.signal(signal.SIGINT, signal.SIG_IGN)   # the parent handles Ctrl+C
    cv2.setNumThreads(1)
    views = {k: np.frombuffer(bufs[k], dtype=v.dtype).reshape(v.shape)
             for k, v in obs_example(cfg['enable_depth']).items()}
    sys.path.insert(0, cfg['sdk'])
    stream = writer = None
    try:
        from utilities.gelsightmini import Camera, GelSightMini
        if cfg['enable_depth']:
            import torch
            torch.set_num_threads(2)
            depth = DepthWorker(cfg['sdk'])
            depth.start()
        else:
            depth = None

        while not stop.is_set():
            try:
                stream = GelSightMini(target_width=W, target_height=H, border_fraction=0.15)
                # not select_device(): on Linux it lists every camera in random order
                path = find_device(cfg['device'])
                stream.camera = Camera(path)
                try:
                    stream.camera.open()
                except RuntimeError:
                    if stream.camera.cap is not None:
                        stream.camera.release()
                    raw_fallback = '/dev/video6'
                    if path != raw_fallback and os.path.exists(raw_fallback):
                        stream.camera = Camera(raw_fallback)
                        stream.camera.open()
                    else:
                        raise
                stream.camera.cap.set(cv2.CAP_PROP_FRAME_WIDTH, W)
                stream.camera.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, H)
                stream.camera.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                stream.start()
                print(f"[GelSightMini] opened {path}. Do not touch the gel...")
                flow, n, fails = None, 0, 0
                announced = False
                while not stop.is_set():
                    rgb = stream.update(0)
                    if rgb is None:
                        fails += 1
                        if fails > 30:
                            raise RuntimeError("camera stopped sending frames")
                        continue
                    fails, n = 0, n + 1
                    if n < WARMUP_FRAMES:
                        continue
                    try:
                        while True:
                            cmd, arg = cmds.get_nowait()
                            if cmd == 'zero':
                                flow, announced = None, False
                                with lock:
                                    stamp.value = 0.0
                                if depth:
                                    depth.zero()
                            if cmd in ('start', 'stop') and writer is not None:
                                writer.release()
                                writer = None
                            if cmd == 'start':
                                writer = cv2.VideoWriter(
                                    arg[0], cv2.VideoWriter_fourcc(*arg[2]), arg[1], (W, H))
                                if not writer.isOpened():
                                    print(f"[GelSightMini] cannot write {arg[0]}")
                    except queue.Empty:
                        pass

                    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                    if writer is not None:
                        writer.write(bgr)
                    if flow is None:
                        try:
                            flow = MarkerFlow(rgb)
                        except Exception as e:
                            if n % 30 == 0:
                                print(f"[GelSightMini] marker detection failed: {e}")
                            continue
                    now = flow.update(rgb)
                    if depth:
                        if depth.error:
                            raise RuntimeError(depth.error)
                        depth.frame = bgr
                        depth.new.set()
                        dm = depth.depth
                        if dm is None:      # still zeroing
                            continue
                        indent = cv2.remap(dm, now[..., 0], now[..., 1], cv2.INTER_LINEAR,
                                           borderMode=cv2.BORDER_REPLICATE)
                        indent = np.maximum(cfg['depth_sign'] * indent, 0.0)
                    else:
                        indent = np.zeros((ROWS, COLS), dtype=np.float32)
                    with lock:
                        views['image'][:] = bgr
                        views['shear3d'][..., 0] = indent
                        views['shear3d'][..., 1:] = now - flow.init
                        views['markers'][:] = flow.init
                        if depth:
                            views['depth'][:] = dm
                        stamp.value = time.time()
                    if not announced:
                        print("[GelSightMini] ready")
                        announced = True
            except Exception as e:
                if depth is not None and depth.error:
                    raise
                print(f"[GelSightMini] {e}. Retrying in 2 s")
                if stream is not None and stream.camera is not None:
                    stream.camera.release()
                stop.wait(2.0)
    except Exception:
        print("[GelSightMini] stopped:\n" + traceback.format_exc())
    finally:
        if writer is not None:
            writer.release()
        if stream is not None and stream.camera is not None:
            stream.camera.release()


class GelSightMiniRecorder:
    def __init__(self, sdk, device=None, enable_depth=True, depth_sign=-1.0):
        if sys.version_info < (3, 9):
            raise RuntimeError("the GelSight Mini SDK needs Python >= 3.9")
        sdk = os.path.abspath(os.path.expanduser(sdk))
        if not os.path.isfile(os.path.join(sdk, 'utilities', 'gelsightmini.py')):
            raise FileNotFoundError(f"no GelSight SDK in {sdk}")
        ctx = mp.get_context('spawn')
        self.example = obs_example(enable_depth)
        self._bufs = {k: ctx.RawArray('b', v.nbytes) for k, v in self.example.items()}
        self._stamp = ctx.RawValue('d', 0.0)
        self._lock, self._stop, self._cmds = ctx.Lock(), ctx.Event(), ctx.Queue()
        cfg = dict(sdk=sdk, device=device, enable_depth=enable_depth, depth_sign=float(depth_sign))
        self._proc = ctx.Process(target=_run, daemon=True, name='GelSightMini', args=(
            cfg, self._bufs, self._stamp, self._lock, self._stop, self._cmds))

    def start(self, wait=True):
        self._proc.start()
        if wait:
            self.start_wait()

    def start_wait(self, timeout=30.0):
        end = time.time() + timeout
        while time.time() < end:
            if self._stamp.value > 0:
                return
            if not self._proc.is_alive():
                raise RuntimeError("GelSight Mini process died, see the message above")
            time.sleep(0.05)
        raise TimeoutError("no GelSight Mini frames yet")

    def get_obs(self):
        with self._lock:
            if time.time() - self._stamp.value > STALE_AFTER:
                return {}
            return {k: np.frombuffer(self._bufs[k], dtype=v.dtype).reshape(v.shape).copy()
                    for k, v in self.example.items()}

    def zero(self):
        """Take the current, untouched gel as the new reference."""
        self._cmds.put(('zero', None))

    def start_recording(self, path, fps=30.0, codec=None):
        codec = codec or ('FFV1' if str(path).endswith('.mkv') else 'mp4v')
        self._cmds.put(('start', (str(path), float(fps), codec)))

    def stop_recording(self):
        self._cmds.put(('stop', None))

    def stop(self, wait=True):
        self._stop.set()
        if wait and self._proc.is_alive():
            self._proc.join(3.0)


def draw_quiver(img_bgr, markers, shear3d, scale=5.0, depth_max=4.0):
    """Arrows = marker motion. Green = light press, red = strong press."""
    out = img_bgr.copy()
    for (x, y), (z, dx, dy) in zip(markers.reshape(-1, 2), shear3d.reshape(-1, 3)):
        t = float(np.clip(z / depth_max, 0, 1))
        cv2.arrowedLine(out, (int(x), int(y)), (int(x + dx * scale), int(y + dy * scale)),
                        (0, int(255 * (1 - t)), int(255 * t)), 2, cv2.LINE_AA, tipLength=0.3)
    return out


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--gsrobotics', default=os.environ.get('GSROBOTICS', '~/Projects/gsrobotics'))
    ap.add_argument('--device', default=None)
    ap.add_argument('--no-depth', action='store_true')
    ap.add_argument('--depth-sign', type=float, default=-1.0)
    a = ap.parse_args()
    rec = GelSightMiniRecorder(a.gsrobotics, a.device, not a.no_depth, a.depth_sign)
    rec.start(wait=False)
    print("Press the gel: 'max indent' must go up. If it stays near 0, flip --depth-sign. "
          "[z] zero  [q] quit")
    t0 = 0
    try:
        while True:
            o = rec.get_obs()
            if o:
                cv2.imshow('gelsight mini', cv2.resize(
                    draw_quiver(o['image'], o['markers'], o['shear3d']), None, fx=2, fy=2))
                if time.time() - t0 > 1:
                    t0 = time.time()
                    print(f"max indent {o['shear3d'][..., 0].max():.2f}  "
                          f"max motion {np.linalg.norm(o['shear3d'][..., 1:], axis=-1).max():.2f} px")
            key = cv2.waitKey(20) & 0xFF
            if key == ord('q'):
                break
            if key == ord('z'):
                rec.zero()
    finally:
        rec.stop()
