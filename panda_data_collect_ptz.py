"""
Panda data collection with an OBSBOT PTZ camera (instead of RealSense) and
GelSight Mini / DM-Tac, with success / failure labels.

The camera's pan / tilt / zoom are teleoperated from the keyboard and saved as
3 extra action dims and 3 extra state dims:

  action     (10,) = [robot 7 (SpaceMouse, OSC_YAW) | ptz target pan, tilt, zoom]
  ptz_state  (3,)  = measured pan, tilt, zoom      camera_0 = RGB 640x360 (default)

Before running, start the PTZ server (the OBSBOT SDK needs Docker on Ubuntu 20.04):
  cd ~/Project/PTZ-Camera/PTZ-Camera/pyobsbot && ./docker-run.sh python3 ptz_server.py

Keys:
  a start          y save success     n save failure     Backspace/c delete
  z zero GelSight  q quit
  arrows  pan / tilt camera (hold)     = / -  zoom in / out (hold)
  h       camera to its start pose (--ptz-init)

See README_ptz.md.
"""
import argparse
import os
import time
from multiprocessing.managers import SharedMemoryManager

import cv2
import numpy as np

from deoxys.utils.input_utils import input2action
from deoxys.utils.io_devices.spacemouse import SpaceMouse

from panda_data_collect_mini import _DMTacReceiver, _preflight_gelsight
from solar.panda_env.common.precise_sleep import precise_wait
from solar.panda_env.real_world.gelsight_mini_recorder import draw_quiver
from solar.panda_env.real_world.keystroke_counter import Key, KeyCode
from solar.panda_env.real_world.ptz_camera import PAN_LIMIT, TILT_LIMIT, ZOOM_MIN
from solar.panda_env.real_world.ptz_env import HeldKeyCounter, ptz_key_delta
from solar.panda_env.real_world.real_env_ptz import RealEnvPTZ


class _PTZTactileRealEnv(RealEnvPTZ):
    """RealEnvPTZ + optional DM-Tac over ZeroMQ (same as panda_data_collect_mini)."""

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
        obs = super().get_extra_obs()          # ptz_state, ptz_timestamp
        if self.uses_dmtac:
            obs.update(self.dmtac_receiver.get_observation())
        return obs


def _parse_wh(text):
    w, h = text.lower().split("x")
    return int(w), int(h)


def _parse_ptz(text):
    vals = [float(v) for v in text.split(",")]
    if len(vals) != 3:
        raise argparse.ArgumentTypeError("expected pan,tilt,zoom")
    return np.array(vals, dtype=np.float64)


def main(frequency=10):
    dt = 1 / frequency

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--interface-cfg", type=str, default="third_party/deoxys_control/deoxys/config/charmander_panpan.yml")
    parser.add_argument("--controller-type", type=str, default="OSC_YAW")
    parser.add_argument("--vendor-id", type=int, default=9583)
    parser.add_argument("--product-id", type=int, default=50741)
    parser.add_argument("--output-dir", type=str, required=True)
    # ── PTZ camera ──
    parser.add_argument("--ptz-device", type=str, default="auto",
        help="V4L2 index, /dev/videoN, or 'auto' (find the OBSBOT by name)")
    parser.add_argument("--ptz-capture", type=_parse_wh, default=(1920, 1080),
        help="capture + full-res video size WxH (MJPEG)")
    parser.add_argument("--ptz-fps", type=int, default=30)
    parser.add_argument("--obs-resolution", type=_parse_wh, default=(640, 360),
        help="camera_0 size WxH stored in the replay buffer")
    parser.add_argument("--video-crf", type=int, default=21, help="H.264 quality of the full-res video")
    parser.add_argument("--ptz-cmd-endpoint", type=str, default="tcp://127.0.0.1:5570")
    parser.add_argument("--ptz-state-endpoint", type=str, default="tcp://127.0.0.1:5571")
    parser.add_argument("--ptz-stale-seconds", type=float, default=0.5)
    parser.add_argument("--ptz-init", type=_parse_ptz, default=_parse_ptz("0,0,1"),
        help="camera pose pan,tilt,zoom at start and after every episode reset")
    parser.add_argument("--ptz-no-reset", action="store_true",
        help="keep the camera where it is after an episode instead of going to --ptz-init")
    parser.add_argument("--ptz-pan-speed", type=float, default=30.0, help="deg/s while an arrow is held")
    parser.add_argument("--ptz-tilt-speed", type=float, default=20.0, help="deg/s while an arrow is held")
    parser.add_argument("--ptz-zoom-speed", type=float, default=0.5, help="zoom ratio/s while = or - is held")
    parser.add_argument("--ptz-zoom-max", type=float, default=2.0, help="Tiny 2 Lite: 2.0, Tiny 2: 4.0")
    # ── tactile (same as panda_data_collect_mini.py) ──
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
    parser.add_argument("--disable-gelsight", action="store_true", help="record without the GelSight")
    parser.add_argument("--tactile-sensor", type=str, default="gelsight",
        choices=["gelsight", "dmtac", "both", "none"], help="which tactile sensor to use")
    parser.add_argument("--dmtac-endpoint", type=str, default="tcp://127.0.0.1:5562")
    parser.add_argument("--dmtac-stale-seconds", type=float, default=0.5)
    parser.add_argument("--robot-launch-timeout", type=float, default=15.0)
    parser.add_argument("--save-combined-video", action="store_true",
        help="save side-by-side PTZ + GelSight preview")
    args = parser.parse_args()

    if args.disable_gelsight:
        args.tactile_sensor = "dmtac"
    if args.dmtac_stale_seconds <= 0 or args.ptz_stale_seconds <= 0:
        parser.error("--dmtac-stale-seconds and --ptz-stale-seconds must be positive")
    if args.robot_launch_timeout <= 0:
        parser.error("--robot-launch-timeout must be positive")
    if args.ptz_fps < frequency:
        parser.error(f"--ptz-fps must be >= the control frequency ({frequency} Hz)")

    _preflight_gelsight(args, parser)

    lo = np.array([-PAN_LIMIT, -TILT_LIMIT, ZOOM_MIN])
    hi = np.array([PAN_LIMIT, TILT_LIMIT, args.ptz_zoom_max])
    ptz_init = np.clip(args.ptz_init, lo, hi)
    # per-step change while a key is held: pan, tilt, zoom
    ptz_rate = np.array([args.ptz_pan_speed, args.ptz_tilt_speed, args.ptz_zoom_speed]) * dt

    with SharedMemoryManager() as shm_manager:
        with HeldKeyCounter() as key_counter, _PTZTactileRealEnv(
            output_dir=args.output_dir,
            frequency=frequency,
            obs_image_resolution=args.obs_resolution,
            ptz_device=args.ptz_device,
            video_capture_fps=args.ptz_fps,
            video_capture_resolution=args.ptz_capture,
            video_crf=args.video_crf,
            ptz_cmd_endpoint=args.ptz_cmd_endpoint,
            ptz_state_endpoint=args.ptz_state_endpoint,
            ptz_stale_seconds=args.ptz_stale_seconds,
            ptz_zoom_max=args.ptz_zoom_max,
            shm_manager=shm_manager,
            args=args,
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
            PTZ_WIN = "PTZ camera"
            if env.uses_gelsight:
                cv2.namedWindow(GELSIGHT_WIN, cv2.WINDOW_NORMAL)
                cv2.resizeWindow(GELSIGHT_WIN, 640, 480)
            cv2.namedWindow(PTZ_WIN, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(PTZ_WIN, *args.obs_resolution)

            # Camera target: what the action says the camera should do.
            ptz_target = ptz_init.copy()

            def reset_camera():
                nonlocal ptz_target
                ptz_target = ptz_init.copy()
                env.ptz.send_target(*ptz_target)

            reset_camera()
            time.sleep(1.0)
            print('Ready!', flush=True)
            print(f"Sensors: PTZ camera /dev/video{env.camera.device} "
                  f"{args.ptz_capture[0]}x{args.ptz_capture[1]}@{args.ptz_fps}, tactile={args.tactile_sensor}", flush=True)
            if env.uses_gelsight:
                print(f"GelSight SDK: {args.gsrobotics}", flush=True)
            print("Controls: [a] start  [y] success  [n] failure  [Backspace/c] delete  [z] zero tactile  [q] quit\n"
                  "Camera:   [arrows] pan/tilt  [= / -] zoom  [h] camera to start pose", flush=True)

            t_start = time.monotonic()
            iter_idx = 0
            stop = False
            tactile_ok = not env.uses_gelsight
            tactile_lost = False
            ptz_lost = False

            def reset_robot():
                env.reset_pose()
                if not args.ptz_no_reset:
                    reset_camera()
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
            device.start_control()

            try:
                while not stop:
                    t_cycle_end = t_start + (iter_idx + 1) * dt
                    t_command_target = t_cycle_end + dt
                    obs = env.get_obs()

                    # ── sensor health + display ──
                    gs_ok = dmtac_ok = True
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

                    if env.uses_dmtac:
                        stamp_arr = np.asarray(obs.get("dmtac_timestamp", np.array(np.nan)))
                        stamp = float(stamp_arr[-1]) if stamp_arr.size else np.nan
                        dmtac_ok = np.isfinite(stamp) and abs(time.time() - stamp) <= args.dmtac_stale_seconds
                    tactile_ok = gs_ok and dmtac_ok

                    ptz_ok = env.ptz_ok
                    ptz_lost = ptz_lost or (env.is_recording and not ptz_ok)
                    ptz_meas = np.asarray(obs["ptz_state"])[-1]

                    bgr = cv2.cvtColor(np.asarray(obs["camera_0"][-1]), cv2.COLOR_RGB2BGR)
                    hud = (f"target {ptz_target[0]:6.1f} {ptz_target[1]:6.1f} {ptz_target[2]:4.2f}   "
                           f"meas {ptz_meas[0]:6.1f} {ptz_meas[1]:6.1f} {ptz_meas[2]:4.2f}")
                    cv2.putText(bgr, hud, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0) if ptz_ok else (0, 0, 255), 1)
                    if env.is_recording:
                        cv2.circle(bgr, (bgr.shape[1] - 16, 16), 7, (0, 0, 220), -1)
                    cv2.imshow(PTZ_WIN, bgr)
                    cv2.waitKey(1)

                    # ── episode keys ──
                    needs_reset = False
                    for key_stroke in key_counter.get_press_events():
                        if key_stroke == KeyCode(char='q'):
                            stop = True
                        elif key_stroke == KeyCode(char='a'):
                            if env.is_recording:
                                print('Already recording.', flush=True)
                            elif not tactile_ok:
                                print('Required tactile stream(s) have no fresh signal; not recording.', flush=True)
                            elif not ptz_ok:
                                print('No fresh PTZ state (is ptz_server.py running?); not recording.', flush=True)
                            else:
                                tactile_lost = ptz_lost = False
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
                            if ptz_lost:
                                print('[WARN] PTZ state was stale during this episode. Press Backspace to delete it.', flush=True)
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
                        elif key_stroke == KeyCode(char='h'):
                            ptz_target = ptz_init.copy()

                    if stop:
                        break
                    if needs_reset:
                        reset_robot()
                        t_start, iter_idx = time.monotonic(), 0
                        continue

                    # ── camera teleop: held keys move the target at a fixed rate ──
                    delta = ptz_key_delta(key_counter, ptz_rate)
                    ptz_target = np.clip(ptz_target + delta, lo, hi)

                    # ── robot + camera action ──
                    stage = key_counter[Key.space]
                    action, _grasp = input2action(
                        device=device,
                        controller_type=args.controller_type,
                        gripper_open_val=-1.0,
                        gripper_close_val=-0.04,
                    )
                    if action is not None:
                        full_action = np.concatenate([np.asarray(action, dtype=np.float64), ptz_target])
                        env.exec_actions(
                            actions=[full_action],
                            timestamps=[t_command_target - time.monotonic() + time.time()],
                            stages=[stage],
                        )
                    else:
                        env.ptz.send_target(*ptz_target)
                    try:
                        precise_wait(t_cycle_end)
                    except KeyboardInterrupt:
                        stop = True
                    iter_idx += 1

            except KeyboardInterrupt:
                stop = True
            except Exception as loop_err:
                print(f"[panda_data_collect_ptz] Main loop error: {loop_err}", flush=True)
                raise
            finally:
                try:
                    device.stop()
                except Exception:
                    pass
                cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
