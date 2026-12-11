import time
import io
from dataclasses import dataclass
from multiprocessing.managers import SharedMemoryManager
import cv2
import numpy as np
import zmq
from solar.panda_env.real_world.real_env_mini import RealEnv
from solar.panda_env.real_world.gelsight_mini_recorder import draw_quiver
from solar.panda_env.common.precise_sleep import precise_wait
from solar.panda_env.real_world.keystroke_counter import (
    KeystrokeCounter, Key, KeyCode
)

import argparse
import os

from deoxys.utils.input_utils import input2action
from deoxys.utils.io_devices.spacemouse import SpaceMouse


"""
Data collection with GelSight Mini / DM-Tac and success / failure labels.

Keys:
  a start
  y save success
  n save failure
  Backspace/c delete
  z zero GelSight
  q quit

One success/failure label is stored in replay_buffer.zarr/meta/episode_success.
"""


DMTAC_SCHEMA_VERSION = 1
DMTAC_RAW_SHAPE = (240, 320)
DMTAC_DEPTH_SHAPE = (240, 320)
DMTAC_SHEAR_SHAPE = (240, 320, 2)


@dataclass
class _DMTacSample:
    raw: np.ndarray
    depth: np.ndarray
    shear: np.ndarray
    timestamp: float

    def is_fresh(self, stale_seconds, now=None):
        if now is None:
            now = time.time()
        age = now - self.timestamp
        return np.isfinite(age) and -1.0 <= age <= stale_seconds


def _decode_dmtac_packet(payload):
    try:
        with np.load(io.BytesIO(payload), allow_pickle=False) as packet:
            schema = int(np.asarray(packet["schema_version"]).item())
            timestamp = float(np.asarray(packet["dmtac_timestamp"]).item())
            raw = np.asarray(packet["dmtac_raw"])
            depth = np.asarray(packet["dmtac_depth"], dtype=np.float32)
            shear = np.asarray(packet["dmtac_shear"], dtype=np.float32)
    except (KeyError, OSError, TypeError, ValueError) as exc:
        raise ValueError(f"invalid DM-Tac packet: {exc}") from exc

    if schema != DMTAC_SCHEMA_VERSION:
        raise ValueError(f"unsupported DM-Tac schema {schema}; expected {DMTAC_SCHEMA_VERSION}")
    if not np.isfinite(timestamp):
        raise ValueError("DM-Tac timestamp must be finite")
    if raw.shape != DMTAC_RAW_SHAPE or raw.dtype != np.uint8:
        raise ValueError(f"DM-Tac raw must be uint8 {DMTAC_RAW_SHAPE}, got {raw.dtype} {raw.shape}")
    if depth.shape != DMTAC_DEPTH_SHAPE:
        raise ValueError(f"DM-Tac depth must be {DMTAC_DEPTH_SHAPE}, got {depth.shape}")
    if shear.shape != DMTAC_SHEAR_SHAPE:
        raise ValueError(f"DM-Tac shear must be {DMTAC_SHEAR_SHAPE}, got {shear.shape}")
    if not np.isfinite(depth).all() or not np.isfinite(shear).all():
        raise ValueError("DM-Tac depth and shear must contain finite values")

    return _DMTacSample(
        raw=np.ascontiguousarray(raw, dtype=np.uint8),
        depth=np.ascontiguousarray(depth, dtype=np.float32),
        shear=np.ascontiguousarray(shear, dtype=np.float32),
        timestamp=timestamp,
    )


class _DMTacReceiver:
    def __init__(self, endpoint, stale_seconds):
        self.endpoint = str(endpoint)
        self.stale_seconds = float(stale_seconds)
        self.latest = None
        self.last_warning = 0.0
        self.context = zmq.Context()
        self.socket = self.context.socket(zmq.SUB)
        self.socket.setsockopt(zmq.LINGER, 0)
        self.socket.setsockopt(zmq.RCVHWM, 1)
        self.socket.setsockopt(zmq.CONFLATE, 1)
        self.socket.setsockopt(zmq.SUBSCRIBE, b"")
        self.socket.connect(self.endpoint)
        print(f"[DM-Tac receiver] subscribed to {self.endpoint}", flush=True)

    def get_observation(self):
        try:
            payload = self.socket.recv(flags=zmq.NOBLOCK)
            self.latest = _decode_dmtac_packet(payload)
        except zmq.Again:
            pass
        except ValueError as exc:
            now = time.time()
            if now - self.last_warning >= 2.0:
                print(f"[DM-Tac receiver] {exc}", flush=True)
                self.last_warning = now

        now = time.time()
        if self.latest is None:
            if now - self.last_warning >= 2.0:
                print(f"[DM-Tac receiver] waiting for packets on {self.endpoint}", flush=True)
                self.last_warning = now
            return {
                "dmtac_raw": np.zeros(DMTAC_RAW_SHAPE, dtype=np.uint8),
                "dmtac_depth": np.zeros(DMTAC_DEPTH_SHAPE, dtype=np.float32),
                "dmtac_shear": np.zeros(DMTAC_SHEAR_SHAPE, dtype=np.float32),
                "dmtac_timestamp": np.array(np.nan, dtype=np.float64),
            }

        if not self.latest.is_fresh(self.stale_seconds, now=now) and now - self.last_warning >= 2.0:
            print(f"[DM-Tac receiver] stream stale: latest packet {now - self.latest.timestamp:.3f}s old", flush=True)
            self.last_warning = now

        return {
            "dmtac_raw": self.latest.raw,
            "dmtac_depth": self.latest.depth,
            "dmtac_shear": self.latest.shear,
            "dmtac_timestamp": np.array(self.latest.timestamp, dtype=np.float64),
        }

    def close(self):
        self.socket.close(linger=0)
        self.context.term()


class _MiniTactileRealEnv(RealEnv):
    def __init__(self, *args, **kwargs):
        collector_args = kwargs["args"]
        self.tactile_sensor = collector_args.tactile_sensor
        self.args = collector_args
        self.dmtac_receiver = None
        super().__init__(*args, **kwargs)

    @property
    def uses_gelsight(self):
        return self.tactile_sensor in ("gelsight", "both")

    @property
    def uses_dmtac(self):
        return self.tactile_sensor in ("dmtac", "both")

    def start(self, wait=True):
        super().start(wait=wait)
        if self.uses_dmtac:
            self.dmtac_receiver = _DMTacReceiver(
                endpoint=self.args.dmtac_endpoint,
                stale_seconds=self.args.dmtac_stale_seconds,
            )

    def stop(self, wait=True):
        if self.dmtac_receiver is not None:
            self.dmtac_receiver.close()
            self.dmtac_receiver = None
        super().stop(wait=wait)

    def get_extra_obs(self):
        if not self.uses_dmtac:
            return {}
        return self.dmtac_receiver.get_observation()


def _preflight_gelsight(args, parser):
    if args.tactile_sensor not in ("gelsight", "both"):
        return

    supplied_sdk = os.path.expanduser(args.gsrobotics)
    if not os.path.isfile(os.path.join(supplied_sdk, "utilities", "gelsightmini.py")):
        fallback_sdk = next((p for p in (
            "/home/zhiyuan/Project/solar/gsrobotics",
            "/home/zhiyuan/Project/third_party/gsrobotics",
        ) if os.path.isfile(os.path.join(p, "utilities", "gelsightmini.py"))), None)
        if fallback_sdk is None:
            parser.error("GelSight SDK not found; pass a directory containing utilities/gelsightmini.py")
        print(f"[GelSight] SDK path {supplied_sdk} is invalid; using {fallback_sdk}", flush=True)
        args.gsrobotics = fallback_sdk

    gel_paths = []
    for path in (
        "/dev/v4l/by-id/usb-Arducam_Technology_Co.__Ltd._GelSight_Mini_R0B_28NT-DCBT_28NTDCBT-video-index0",
    ):
        if os.path.exists(path):
            gel_paths.append(path)
    if not gel_paths:
        parser.error(
            "GelSight Mini is not detected. Reseat/replace the USB cable or use "
            "--tactile-sensor none/dmtac. No stable GelSight video symlink is present."
        )


def main(vis_camera_idx=0, frequency=10):
    dt = 1 / frequency

    parser = argparse.ArgumentParser()
    parser.add_argument("--interface-cfg", type=str, default="third_party/deoxys_control/deoxys/config/charmander_panpan.yml")
    parser.add_argument("--controller-type", type=str, default="OSC_YAW")
    parser.add_argument("--vendor-id", type=int, default=9583)
    parser.add_argument("--product-id", type=int, default=50741)
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--gsrobotics", type=str,
        default=os.environ.get("GSROBOTICS", os.path.expanduser("~/Projects/gsrobotics")),
        help="path of the GelSight SDK on this PC")
    parser.add_argument("--gelsight-device", type=str, default=None,
        help="/dev path or part of the camera name (default: find it)")
    parser.add_argument("--gelsight-no-depth", action="store_true")
    parser.add_argument("--gelsight-depth-sign", type=float, default=-1.0)
    parser.add_argument("--gelsight-fps", type=float, default=20.0)
    parser.add_argument("--gelsight-video-ext", type=str, default="mp4", choices=["mp4", "mkv"])
    parser.add_argument("--gelsight-codec", type=str, default=None)
    parser.add_argument("--disable-gelsight", action="store_true",
        help="record without the GelSight")
    parser.add_argument("--tactile-sensor", type=str, default="gelsight",
        choices=["gelsight", "dmtac", "both", "none"],
        help="which tactile sensor to use")
    parser.add_argument("--dmtac-endpoint", type=str, default="tcp://127.0.0.1:5562")
    parser.add_argument("--dmtac-stale-seconds", type=float, default=0.5)
    parser.add_argument("--robot-launch-timeout", type=float, default=15.0)
    parser.add_argument("--save-combined-video", action="store_true",
        help="save side-by-side RealSense + GelSight preview")
    args = parser.parse_args()

    if args.disable_gelsight:
        args.tactile_sensor = "dmtac"
    if args.dmtac_stale_seconds <= 0:
        parser.error("--dmtac-stale-seconds must be positive")
    if args.robot_launch_timeout <= 0:
        parser.error("--robot-launch-timeout must be positive")

    _preflight_gelsight(args, parser)

    controller_type = args.controller_type

    with SharedMemoryManager() as shm_manager:
        with KeystrokeCounter() as key_counter, _MiniTactileRealEnv(
            output_dir=args.output_dir,
            obs_image_resolution=(640,480),
            enable_multi_cam_vis=True,
            record_raw_video=True,
            thread_per_video=3,
            video_crf=21,
            shm_manager=shm_manager,
            args=args,
            frequency=frequency,
            enable_gelsight=args.tactile_sensor in ("gelsight", "both"),
            gelsight_cfg=dict(
                sdk=args.gsrobotics,
                device=args.gelsight_device,
                enable_depth=not args.gelsight_no_depth,
                depth_sign=args.gelsight_depth_sign,
            ),
            gelsight_fps=args.gelsight_fps,
            gelsight_video_ext=args.gelsight_video_ext,
            gelsight_codec=args.gelsight_codec,
            save_combined_video=args.save_combined_video,
        ) as env:
            cv2.setNumThreads(1)

            GELSIGHT_WIN = "gelsight_image"
            if env.uses_gelsight:
                cv2.namedWindow(GELSIGHT_WIN, cv2.WINDOW_NORMAL)
                cv2.resizeWindow(GELSIGHT_WIN, 640, 480)

            env.realsense.set_exposure(exposure=120, gain=0)
            env.realsense.set_white_balance(white_balance=5900)

            time.sleep(1.0)
            print('Ready!', flush=True)
            print(f"Sensors: RealSense={len(env.realsense.cameras)}, tactile={args.tactile_sensor}", flush=True)
            if env.uses_gelsight:
                print(f"GelSight SDK: {args.gsrobotics}", flush=True)
            print("Controls: [a] start  [y] success  [n] failure  [Backspace/c] delete  [z] zero tactile  [q] quit", flush=True)

            t_start = time.monotonic()
            iter_idx = 0
            stop = False
            tactile_ok = not env.uses_gelsight
            tactile_lost = False

            def reset_robot():
                env.reset_pose()
                end = time.time() + 60
                while not env.is_reset_pose():
                    if time.time() > end:
                        raise RuntimeError('robot reset did not finish in 60 s')
                    time.sleep(0.1)
                key_counter.clear()
                print('Reset done.', flush=True)

            try:
                device = SpaceMouse(vendor_id=args.vendor_id, product_id=args.product_id, pos_sensitivity=0.8)
            except Exception as exc:
                raise RuntimeError(f"SpaceMouse not found, cannot teleoperate: {exc}")

            if device is not None:
                device.start_control()

            try:
                while not stop:
                    t_cycle_end = t_start + (iter_idx + 1) * dt
                    t_command_target = t_cycle_end + dt
                    obs = env.get_obs()

                    if obs is not None:
                        gs_ok = True
                        dmtac_ok = True
                        if env.uses_gelsight:
                            frame = obs.get("tactile_image")
                            gs_ok = frame is not None and np.asarray(frame[-1]).size > 0 and bool(np.asarray(frame[-1]).any())
                            if gs_ok:
                                disp = draw_quiver(frame[-1], obs["tactile_markers"][-1], obs["tactile_shear3d"][-1])
                            else:
                                tactile_lost = tactile_lost or env.is_recording
                                disp = np.zeros((240, 320, 3), dtype=np.uint8)
                                cv2.putText(disp, "NO GELSIGHT SIGNAL", (40, 120),
                                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 220), 2)
                            if env.is_recording:
                                cv2.circle(disp, (304, 16), 7, (0, 0, 220), -1)
                            cv2.imshow(GELSIGHT_WIN, disp)
                            cv2.waitKey(1)

                        if env.uses_dmtac:
                            stamp_arr = np.asarray(obs.get("dmtac_timestamp", np.array(np.nan)))
                            stamp = float(stamp_arr[-1]) if stamp_arr.size else np.nan
                            dmtac_ok = np.isfinite(stamp) and abs(time.time() - stamp) <= args.dmtac_stale_seconds

                        tactile_ok = gs_ok and dmtac_ok

                    if obs is not None:
                        camera_rgb = next((v for k, v in obs.items()
                                           if k.startswith("camera_") and np.asarray(v).ndim == 4), None)
                        if camera_rgb is not None:
                            bgr = cv2.cvtColor(np.asarray(camera_rgb[-1]), cv2.COLOR_RGB2BGR)
                            cv2.imshow("RealSense", bgr)
                            cv2.waitKey(1)

                    needs_reset = False
                    press_events = key_counter.get_press_events()
                    for key_stroke in press_events:
                        if key_stroke == KeyCode(char='q'):
                            stop = True
                        elif key_stroke == KeyCode(char='a'):
                            if env.is_recording:
                                print('Already recording.', flush=True)
                            elif not tactile_ok:
                                print('Required tactile stream(s) have no fresh signal; not recording.', flush=True)
                            else:
                                tactile_lost = False
                                env.start_episode(t_start + (iter_idx + 2) * dt - time.monotonic() + time.time())
                                key_counter.clear()
                                print('Recording! End with [y] success or [n] failure.', flush=True)
                        elif key_stroke in (KeyCode(char='y'), KeyCode(char='n')):
                            if not env.is_recording:
                                print('Not recording.', flush=True)
                                continue
                            env.end_episode(success=(key_stroke == KeyCode(char='y')))
                            if tactile_lost:
                                print('[WARN] GelSight signal was lost in this episode. Press Backspace to delete it.', flush=True)
                            needs_reset = True
                        elif key_stroke in (Key.backspace, KeyCode(char='c')):
                            needs_reset = env.is_recording
                            env.drop_episode()
                        elif key_stroke == KeyCode(char='z'):
                            if env.is_recording:
                                print('Cannot zero during recording.', flush=True)
                            elif not env.uses_gelsight:
                                print('GelSight is not enabled in this tactile mode.', flush=True)
                            else:
                                env.zero_gelsight()
                                print('Zeroing GelSight: do not touch the gel.', flush=True)

                    if stop:
                        break
                    if needs_reset:
                        reset_robot()
                        t_start, iter_idx = time.monotonic(), 0
                        continue

                    stage = key_counter[Key.space]
                    action, _grasp = input2action(
                        device=device,
                        controller_type=controller_type,
                        gripper_open_val=-1.0,
                        gripper_close_val=-0.04,
                    )
                    if action is not None:
                        env.exec_actions(
                            actions=[action],
                            timestamps=[t_command_target-time.monotonic()+time.time()],
                            stages=[stage],
                        )
                    try:
                        precise_wait(t_cycle_end)
                    except KeyboardInterrupt:
                        stop = True
                    iter_idx += 1

            except KeyboardInterrupt:
                stop = True
            except Exception as loop_err:
                print(f"[panda_data_collect_mini] Main loop error: {loop_err}", flush=True)
                stop = True
                raise
            finally:
                if device is not None:
                    try:
                        device.stop()
                    except Exception:
                        pass
                cv2.destroyAllWindows()


if __name__ == '__main__':
    # if os.path.isdir('/dev/shm'):
    #     os.makedirs('/dev/shm', exist_ok=True)
    #     os.environ.setdefault('TMPDIR', '/dev/shm')
    #     os.environ.setdefault('TMP', '/dev/shm')
    #     os.environ.setdefault('TEMP', '/dev/shm')

    main()
