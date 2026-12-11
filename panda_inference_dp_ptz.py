"""
Diffusion Policy rollout on the Panda with the OBSBOT PTZ camera
(inference counterpart of panda_data_collect_ptz.py).

The policy sees camera_0 (PTZ image), robot state, ptz_state (measured pan, tilt, zoom)
and any tactile keys in its shape_meta. It outputs 10-D actions:
    [robot 7 | PTZ target pan, tilt, zoom]
The robot gets action[:7], the camera gets action[7:10] (via ptz_server.py).
A 7-D policy (trained without camera actions) also works: the camera is then held at --ptz-init.

Before running, start the PTZ server:
  cd ~/Project/PTZ-Camera/PTZ-Camera/pyobsbot && ./docker-run.sh python3 ptz_server.py

Keys:
  b  start policy rollout          h  back to human control (SpaceMouse + camera keys)
  a  start recording               y / n  save recording as success / failure
  c  discard recording, stop the policy, reset robot + camera
  arrows / = -  pan, tilt / zoom (human control only)    p  camera to --ptz-init
  q  quit

See README_ptz.md, section "Inference".
"""
import argparse
import os
import time
from multiprocessing.managers import SharedMemoryManager

import cv2
import dill
import hydra
import numpy as np
import torch
from omegaconf import OmegaConf

from deoxys.utils.input_utils import input2action
from deoxys.utils.io_devices.spacemouse import SpaceMouse

from panda_data_collect_ptz import _PTZTactileRealEnv
from solar.panda_env.common.precise_sleep import precise_wait
from solar.panda_env.common.pytorch_util import dict_apply
from solar.panda_env.real_world.gelsight_mini_recorder import draw_quiver
from solar.panda_env.real_world.keystroke_counter import Key, KeyCode
from solar.panda_env.real_world.ptz_camera import PAN_LIMIT, TILT_LIMIT, ZOOM_MIN
from solar.panda_env.real_world.ptz_env import (ACTION_DIM, ROBOT_ACTION_DIM, HeldKeyCounter, build_policy_obs,
                                                check_policy_obs_keys, policy_action_dim, ptz_key_delta)

OmegaConf.register_new_resolver("eval", eval, replace=True)


# ---------------------------------------------------------------------------- policy

def load_policy(ckpt_path, device):
    """Load a Diffusion Policy workspace checkpoint; returns (policy, cfg)."""
    payload = torch.load(open(ckpt_path, 'rb'), map_location='cpu', pickle_module=dill)
    cfg = payload['cfg']
    cls = hydra.utils.get_class(cfg._target_.replace('TVB', 'diffusion_policy'))
    workspace = cls(cfg)
    workspace.load_payload(payload, exclude_keys=None, include_keys=None)
    policy = workspace.ema_model if cfg.training.use_ema else workspace.model
    policy.eval().to(device)
    policy.num_inference_steps = getattr(cfg, 'num_inference_steps', 20)
    return policy, cfg


# shared with the polymetis variant
build_obs_dict = build_policy_obs
check_obs_keys = check_policy_obs_keys


# ---------------------------------------------------------------------------- main

def _parse_wh(text):
    w, h = text.lower().split('x')
    return int(w), int(h)


def _parse_ptz(text):
    vals = [float(v) for v in text.split(',')]
    if len(vals) != 3:
        raise argparse.ArgumentTypeError('expected pan,tilt,zoom')
    return np.array(vals, dtype=np.float64)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--input', '-i', required=True, help='Diffusion Policy checkpoint (.ckpt)')
    parser.add_argument('--output', '-o', default='data/inference/output_ptz', help='where rollouts are recorded')
    parser.add_argument('--frequency', '-f', type=float, default=10.0)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--steps-per-inference', type=int, default=None,
        help='actions executed from each predicted chunk before predicting again (default: whole chunk)')
    parser.add_argument('--max-duration', type=float, default=60.0,
        help='stop the policy after this many seconds of rollout')
    parser.add_argument('--interface-cfg', type=str, default='third_party/deoxys_control/deoxys/config/charmander_panpan.yml')
    parser.add_argument('--controller-type', type=str, default='OSC_YAW')
    parser.add_argument('--vendor-id', type=int, default=9583)
    parser.add_argument('--product-id', type=int, default=50741)
    # PTZ (same meaning as in panda_data_collect_ptz.py)
    parser.add_argument('--ptz-device', type=str, default='auto')
    parser.add_argument('--ptz-capture', type=_parse_wh, default=(1920, 1080))
    parser.add_argument('--ptz-fps', type=int, default=30)
    parser.add_argument('--obs-resolution', type=_parse_wh, default=(640, 360),
        help='camera_0 size the env produces; use the value the training data was collected with')
    parser.add_argument('--ptz-cmd-endpoint', type=str, default='tcp://127.0.0.1:5570')
    parser.add_argument('--ptz-state-endpoint', type=str, default='tcp://127.0.0.1:5571')
    parser.add_argument('--ptz-stale-seconds', type=float, default=0.5)
    parser.add_argument('--ptz-init', type=_parse_ptz, default=_parse_ptz('0,0,1'),
        help='camera pose pan,tilt,zoom at start, on reset, and held for 7-D policies')
    parser.add_argument('--ptz-mode', choices=('policy', 'fixed'), default='policy',
        help="'fixed' ignores the policy's camera outputs and holds --ptz-init (ablation)")
    parser.add_argument('--ptz-pan-speed', type=float, default=30.0)
    parser.add_argument('--ptz-tilt-speed', type=float, default=20.0)
    parser.add_argument('--ptz-zoom-speed', type=float, default=0.5)
    parser.add_argument('--ptz-zoom-max', type=float, default=2.0)
    # tactile (same as panda_inference_dp_mini.py)
    parser.add_argument('--tactile-sensor', choices=('gelsight', 'dmtac', 'both', 'none'), default='none')
    parser.add_argument('--gsrobotics', type=str, default=os.environ.get('GSROBOTICS', '/home/zhiyuan/Project/solar/gsrobotics'))
    parser.add_argument('--gelsight-device', type=str, default=None)
    parser.add_argument('--gelsight-no-depth', action='store_true')
    parser.add_argument('--gelsight-depth-sign', type=float, default=-1.0)
    parser.add_argument('--dmtac-endpoint', type=str, default='tcp://127.0.0.1:5562')
    parser.add_argument('--dmtac-stale-seconds', type=float, default=0.5)
    parser.add_argument('--robot-launch-timeout', type=float, default=15.0)
    args, _unknown = parser.parse_known_args()

    policy, cfg = load_policy(args.input, args.device)
    shape_meta = cfg.task.shape_meta
    act_dim = policy_action_dim(shape_meta)
    n_obs_steps = int(getattr(cfg, 'n_obs_steps', 2))
    print(f"[policy] {args.input}: action dim {act_dim}, n_obs_steps {n_obs_steps}, "
          f"obs {list(shape_meta['obs'].keys())}", flush=True)
    if act_dim == ROBOT_ACTION_DIM:
        print(f"[policy] 7-D policy: camera held at --ptz-init {args.ptz_init.tolist()}", flush=True)

    dt = 1.0 / args.frequency
    lo = np.array([-PAN_LIMIT, -TILT_LIMIT, ZOOM_MIN])
    hi = np.array([PAN_LIMIT, TILT_LIMIT, args.ptz_zoom_max])
    ptz_init = np.clip(args.ptz_init, lo, hi)
    ptz_rate = np.array([args.ptz_pan_speed, args.ptz_tilt_speed, args.ptz_zoom_speed]) * dt
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)

    with SharedMemoryManager() as shm_manager:
        with HeldKeyCounter() as key_counter, _PTZTactileRealEnv(
            output_dir=args.output,
            frequency=args.frequency,
            n_obs_steps=n_obs_steps,
            obs_image_resolution=args.obs_resolution,
            ptz_device=args.ptz_device,
            video_capture_fps=args.ptz_fps,
            video_capture_resolution=args.ptz_capture,
            ptz_cmd_endpoint=args.ptz_cmd_endpoint,
            ptz_state_endpoint=args.ptz_state_endpoint,
            ptz_stale_seconds=args.ptz_stale_seconds,
            ptz_zoom_max=args.ptz_zoom_max,
            shm_manager=shm_manager,
            args=args,
            enable_gelsight=args.tactile_sensor in ('gelsight', 'both'),
            gelsight_cfg=dict(
                sdk=args.gsrobotics,
                device=args.gelsight_device,
                enable_depth=not args.gelsight_no_depth,
                depth_sign=args.gelsight_depth_sign,
            ),
        ) as env:
            cv2.setNumThreads(1)
            ptz_target = ptz_init.copy()
            env.ptz.send_target(*ptz_target)

            # Check the policy's inputs against what the env produces, and warm up the GPU.
            obs = env.get_obs()
            keys = check_obs_keys(obs, shape_meta)
            with torch.no_grad():
                policy.reset()
                warm = dict_apply(build_obs_dict(obs, shape_meta),
                                  lambda x: torch.from_numpy(x).unsqueeze(0).to(args.device))
                t0 = time.time()
                chunk = policy.predict_action(warm)['action'][0]
                print(f"[policy] inputs {keys}; chunk {tuple(chunk.shape)}, "
                      f"first inference {1000 * (time.time() - t0):.0f} ms", flush=True)
            policy.reset()

            mouse = SpaceMouse(vendor_id=args.vendor_id, product_id=args.product_id, pos_sensitivity=0.8)
            mouse.start_control()

            PTZ_WIN = 'PTZ camera'
            cv2.namedWindow(PTZ_WIN, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(PTZ_WIN, *args.obs_resolution)
            if env.uses_gelsight:
                cv2.namedWindow('GelSight Mini', cv2.WINDOW_NORMAL)
            print('Ready! [b] policy  [h] human  [a] record  [y/n] save success/failure  '
                  '[c] discard+reset  [p] camera home  [q] quit', flush=True)

            action_seq = []
            rollout = False
            rollout_start = None
            stop = False
            t_start = time.monotonic()
            iter_idx = 0

            def stop_policy(reason):
                nonlocal rollout, action_seq
                if rollout:
                    print(f'[policy] stopped: {reason}', flush=True)
                rollout = False
                action_seq = []

            def reset_all():
                nonlocal ptz_target, t_start, iter_idx
                stop_policy('reset')
                env.reset_pose()
                ptz_target = ptz_init.copy()
                env.ptz.send_target(*ptz_target)
                end = time.time() + 60
                while not env.is_reset_pose():
                    if time.time() > end:
                        raise RuntimeError('robot reset did not finish in 60 s')
                    time.sleep(0.1)
                key_counter.clear()
                t_start, iter_idx = time.monotonic(), 0
                print('Reset done.', flush=True)

            try:
                while not stop:
                    t_cycle_end = t_start + (iter_idx + 1) * dt
                    t_command_target = t_cycle_end + dt
                    obs = env.get_obs()
                    ptz_meas = np.asarray(obs['ptz_state'])[-1]

                    # ── display ──
                    bgr = cv2.cvtColor(np.asarray(obs['camera_0'][-1]), cv2.COLOR_RGB2BGR)
                    mode = 'POLICY' if rollout else 'HUMAN'
                    cv2.putText(bgr, f"{mode}  target {ptz_target[0]:6.1f} {ptz_target[1]:6.1f} {ptz_target[2]:4.2f}"
                                     f"  meas {ptz_meas[0]:6.1f} {ptz_meas[1]:6.1f} {ptz_meas[2]:4.2f}",
                                (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                                (0, 255, 0) if env.ptz_ok else (0, 0, 255), 1)
                    if env.is_recording:
                        cv2.circle(bgr, (bgr.shape[1] - 16, 16), 7, (0, 0, 220), -1)
                    cv2.imshow(PTZ_WIN, bgr)
                    if env.uses_gelsight and obs.get('tactile_image') is not None:
                        frame = np.asarray(obs['tactile_image'][-1])
                        markers = np.asarray(obs.get('tactile_markers', np.zeros((7, 9, 2)))[-1])
                        shear = np.asarray(obs.get('tactile_shear3d', np.zeros((7, 9, 3)))[-1])
                        cv2.imshow('GelSight Mini', draw_quiver(frame, markers, shear))
                    cv2.waitKey(1)

                    # ── keys ──
                    needs_reset = False
                    for key_stroke in key_counter.get_press_events():
                        if key_stroke == KeyCode(char='q'):
                            stop = True
                        elif key_stroke == KeyCode(char='b'):
                            if not env.ptz_ok:
                                print('No fresh PTZ state (is ptz_server.py running?); not starting.', flush=True)
                                continue
                            policy.reset()
                            action_seq = []
                            rollout, rollout_start = True, time.monotonic()
                            print('[policy] rollout started', flush=True)
                        elif key_stroke == KeyCode(char='h'):
                            stop_policy('human control')
                            ptz_target = np.clip(ptz_meas.astype(np.float64), lo, hi)   # take over from here
                        elif key_stroke == KeyCode(char='a'):
                            if env.is_recording:
                                print('Already recording.', flush=True)
                            else:
                                env.start_episode(t_start + (iter_idx + 2) * dt - time.monotonic() + time.time())
                        elif key_stroke in (KeyCode(char='y'), KeyCode(char='n')):
                            if not env.is_recording:
                                print('Not recording.', flush=True)
                                continue
                            stop_policy('episode saved')
                            env.end_episode(success=(key_stroke == KeyCode(char='y')))
                            needs_reset = True
                        elif key_stroke == KeyCode(char='c'):
                            if env.is_recording:
                                env.end_episode(success=None)
                            needs_reset = True
                        elif key_stroke == KeyCode(char='p') and not rollout:
                            ptz_target = ptz_init.copy()

                    if stop:
                        break
                    if needs_reset:
                        reset_all()
                        continue
                    if rollout and time.monotonic() - rollout_start > args.max_duration:
                        stop_policy(f'--max-duration {args.max_duration:g} s reached')

                    # ── act ──
                    if rollout:
                        if not action_seq:
                            obs_dict = dict_apply(build_obs_dict(obs, shape_meta),
                                                  lambda x: torch.from_numpy(x).unsqueeze(0).to(args.device))
                            with torch.no_grad():
                                chunk = policy.predict_action(obs_dict)['action'][0].detach().cpu().numpy()
                            n = args.steps_per_inference or len(chunk)
                            action_seq = list(chunk[:n])
                        a = np.asarray(action_seq.pop(0), dtype=np.float64)
                        robot_action = a[:ROBOT_ACTION_DIM]
                        if act_dim == ACTION_DIM and args.ptz_mode == 'policy':
                            ptz_target = np.clip(a[ROBOT_ACTION_DIM:ACTION_DIM], lo, hi)
                        else:
                            ptz_target = ptz_init.copy()
                        # inference may have taken a while: schedule one step from now
                        t_exec = max(t_command_target - time.monotonic() + time.time(), time.time() + dt)
                    else:
                        delta = ptz_key_delta(key_counter, ptz_rate)
                        ptz_target = np.clip(ptz_target + delta, lo, hi)
                        robot_action, _ = input2action(
                            device=mouse,
                            controller_type=args.controller_type,
                            gripper_open_val=-1.0,
                            gripper_close_val=-0.04,
                        )
                        t_exec = t_command_target - time.monotonic() + time.time()

                    if robot_action is not None:
                        env.exec_actions(
                            actions=[np.concatenate([np.asarray(robot_action, dtype=np.float64), ptz_target])],
                            timestamps=[t_exec],
                        )
                    else:
                        env.ptz.send_target(*ptz_target)

                    try:
                        precise_wait(t_cycle_end)
                    except KeyboardInterrupt:
                        stop = True
                    iter_idx += 1
                    if time.monotonic() > t_cycle_end + dt:   # fell behind (slow inference): resync clock
                        t_start, iter_idx = time.monotonic(), 0
            except KeyboardInterrupt:
                pass
            finally:
                try:
                    mouse.stop()
                except Exception:
                    pass
                cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
