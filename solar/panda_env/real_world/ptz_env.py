"""Robot-backend-independent pieces of the OBSBOT PTZ variant.

Shared by the deoxys variant (solar/panda_env/real_world/real_env_ptz.py,
panda_data_collect_ptz.py, panda_inference_dp_ptz.py) and the polymetis variant
(~/monometis/solar_polymetis/*_ptz.py). Nothing here imports deoxys or polymetis.

  PTZEnvMixin      turns a RealEnv (either backend) into the PTZ env:
                   camera_0 from the OBSBOT, ptz_state obs, 10-D actions
  HeldKeyCounter   KeystrokeCounter that also knows which keys are held
  ptz_key_delta    held arrow / = / - keys -> per-step pan/tilt/zoom change
  build_policy_obs env obs -> Diffusion Policy inputs, incl. ptz_state and
                   robot_eef_pos / robot_eef_quat derived from robot_eef_pose
"""
import pathlib
import shutil
import time
from typing import Optional

import numpy as np

from solar.panda_env.common.replay_buffer import ReplayBuffer
from solar.panda_env.real_world.keystroke_counter import Key, KeyCode, KeystrokeCounter
from solar.panda_env.real_world.ptz_camera import PAN_LIMIT, TILT_LIMIT, ZOOM_MIN, PTZCamera, PTZClient

ROBOT_ACTION_DIM = 7
PTZ_ACTION_DIM = 3
ACTION_DIM = ROBOT_ACTION_DIM + PTZ_ACTION_DIM
DERIVED_FROM_EEF_POSE = ('robot_eef_pos', 'robot_eef_quat')


# ============================================================================ env

class PTZEnvMixin:
    """Mix in before a RealEnv class:  class X(PTZEnvMixin, RealEnv).

    The subclass __init__ must call self._init_ptz(...) and then set self.robot.
    Overrides get_obs / exec_actions / start_episode / _remove_videos / start_wait / stop;
    everything else (recording, labels, GelSight) comes from the RealEnv base.
    """

    def _init_ptz(self, *,
                  output_dir, frequency, n_obs_steps, obs_image_resolution, max_obs_buffer_size,
                  obs_key_map, ptz_device, video_capture_fps, video_capture_resolution, video_crf,
                  ptz_cmd_endpoint, ptz_state_endpoint, ptz_stale_seconds, ptz_zoom_max,
                  enable_gelsight, gelsight_cfg, gelsight_fps, gelsight_video_ext, gelsight_codec,
                  save_combined_video):
        from solar.panda_env.real_world.gelsight_mini_recorder import obs_example

        assert frequency <= video_capture_fps
        output_dir = pathlib.Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        video_dir = output_dir.joinpath('videos')
        video_dir.mkdir(parents=True, exist_ok=True)
        zarr_path = str(output_dir.joinpath('replay_buffer.zarr').absolute())
        replay_buffer = ReplayBuffer.create_from_path(zarr_path=zarr_path, mode='a')

        n_eps = replay_buffer.n_episodes
        n_labels = len(replay_buffer.meta['episode_success']) \
            if 'episode_success' in replay_buffer.meta else 0
        if n_labels != n_eps:
            raise RuntimeError(f"{zarr_path} has {n_eps} episodes but {n_labels} success labels. "
                               "Use a new --output-dir, or fix it with label_episodes.py.")
        tactile = {f'tactile_{k}': v.shape for k, v in obs_example(
            (gelsight_cfg or {}).get('enable_depth', True)).items()} if enable_gelsight else {}
        if n_eps > 0:
            old = {k: v.shape[1:] for k, v in replay_buffer.data.items() if k.startswith('tactile_')}
            if old != tactile:
                raise RuntimeError(f"{zarr_path} holds different tactile data {old}, this run "
                                   f"records {tactile}. Use a new --output-dir.")
            old_action = replay_buffer.data['action'].shape[1:] if 'action' in replay_buffer.data else None
            old_cam = replay_buffer.data['camera_0'].shape[1:] if 'camera_0' in replay_buffer.data else None
            want_cam = (obs_image_resolution[1], obs_image_resolution[0], 3)
            if old_action != (ACTION_DIM,) or 'ptz_state' not in replay_buffer.data or old_cam != want_cam:
                raise RuntimeError(f"{zarr_path} was not recorded by the PTZ collector with the same "
                                   f"settings (action {old_action}, camera_0 {old_cam}; this run: "
                                   f"action ({ACTION_DIM},), camera_0 {want_cam}). Use a new --output-dir.")

        self.enable_gelsight = enable_gelsight
        self.gelsight_fps = float(gelsight_fps)
        self.gelsight_video_ext = gelsight_video_ext
        self.gelsight_codec = gelsight_codec

        self.camera = PTZCamera(
            device=ptz_device,
            capture_resolution=video_capture_resolution,
            capture_fps=video_capture_fps,
            obs_resolution=obs_image_resolution,
            buffer_size=max(max_obs_buffer_size, 3 * video_capture_fps),
            record_crf=video_crf,
        )
        self.ptz = PTZClient(ptz_cmd_endpoint, ptz_state_endpoint,
                             stale_seconds=ptz_stale_seconds, zoom_max=ptz_zoom_max)
        self.realsense = self.camera     # RealEnv's start/stop/recording code calls self.realsense
        self.multi_cam_vis = None
        self.video_capture_fps = video_capture_fps
        self.frequency = frequency
        self.n_obs_steps = n_obs_steps
        self.max_obs_buffer_size = max_obs_buffer_size
        self.obs_key_map = obs_key_map
        self.output_dir = output_dir
        self.video_dir = video_dir
        self.replay_buffer = replay_buffer
        self.last_realsense_data = None
        self.obs_accumulator = None
        self.action_accumulator = None
        self.stage_accumulator = None
        self.start_time = None
        self.save_combined_video = bool(save_combined_video)

    # ======== start-stop ===========
    def start_wait(self):
        super().start_wait()
        self.ptz.wait_ready()

    def stop(self, wait=True):
        try:
            super().stop(wait=wait)
        finally:
            self.ptz.close()

    @property
    def ptz_ok(self):
        return self.ptz.is_fresh()

    # ======== observations ===========
    def get_extra_obs(self) -> dict:
        state, t = self.ptz.state()
        return {"ptz_state": state, "ptz_timestamp": np.array(t, dtype=np.float64)}

    def get_obs(self) -> dict:
        while not self.is_ready:
            time.sleep(0.01)

        dt = 1 / self.frequency
        last_timestamp = self.camera.latest_timestamp()
        obs_align_timestamps = last_timestamp - (np.arange(self.n_obs_steps)[::-1] * dt)
        # newest frame captured before each aligned time (+1 us so the newest frame counts)
        images, _ = self.camera.get_aligned(obs_align_timestamps + 1e-6)
        camera_obs = {'camera_0': images}

        last_robot_data = self.robot.get_all_state()
        robot_timestamps = last_robot_data['robot_receive_timestamp']
        this_idxs = []
        for t in obs_align_timestamps:
            before = np.nonzero(robot_timestamps < t)[0]
            this_idxs.append(before[-1] if len(before) > 0 else 0)

        robot_obs_raw = {self.obs_key_map[k]: v for k, v in last_robot_data.items() if k in self.obs_key_map}
        robot_obs = {}
        for k, v in robot_obs_raw.items():
            try:
                robot_obs[k] = v[this_idxs]
            except Exception as e:
                print(f"[PTZEnv.get_obs] WARNING: failed to index obs key '{k}' "
                      f"(shape={getattr(v, 'shape', None)}): {e}")

        extra_obs = self.get_extra_obs()

        obs_data = dict(camera_obs)
        obs_data.update(robot_obs)
        for key, value in extra_obs.items():
            arr = np.asarray(value)
            if arr.size == 1:
                obs_data[key] = np.full((self.n_obs_steps,), arr.item(), dtype=arr.dtype)
            else:
                obs_data[key] = np.repeat(arr[np.newaxis, ...], self.n_obs_steps, axis=0)

        if self.obs_accumulator is not None:
            n = len(robot_timestamps)
            accum_data = dict(robot_obs_raw)
            accum_data['camera_0'] = np.repeat(images[-1][np.newaxis], n, axis=0)
            for key, value in extra_obs.items():
                arr = np.asarray(value)
                if arr.size == 1:
                    accum_data[key] = np.full((n,) + arr.shape, arr.item(), dtype=arr.dtype)
                else:
                    accum_data[key] = np.repeat(arr[np.newaxis, ...], n, axis=0)
            self.obs_accumulator.put(accum_data, robot_timestamps)

        obs_data['timestamp'] = obs_align_timestamps
        return obs_data

    # ======== actions ===========
    def exec_actions(self, actions, timestamps, stages=None):
        """actions: (N, 10) = robot (7) + PTZ target pan, tilt, zoom (3).

        The robot part is scheduled at its timestamp by the RealEnv base (it uses
        action[:7]). The camera has no timed queue: the PTZ target of the newest future
        action is sent right away.
        """
        actions = np.asarray(actions, dtype=np.float64)
        timestamps = np.asarray(timestamps)
        if actions.ndim != 2 or actions.shape[1] != ACTION_DIM:
            raise ValueError(f"PTZ env actions must be (N, {ACTION_DIM}) = robot 7 + ptz 3, "
                             f"got {actions.shape}")
        is_new = timestamps > time.time()
        if np.any(is_new):
            pan, tilt, zoom = actions[is_new][-1][ROBOT_ACTION_DIM:]
            self.ptz.send_target(pan, tilt, zoom)
        super().exec_actions(actions, timestamps, stages)

    # ======== recording ===========
    def start_episode(self, start_time=None):
        episode_id = self.replay_buffer.n_episodes
        self.camera.next_timestamps_path = str(
            self.output_dir.joinpath('videos_timestamps', str(episode_id), '0.npy').absolute())
        self._ptz_target_at_start = None if self.ptz.last_target is None else self.ptz.last_target.copy()
        super().start_episode(start_time)

    def end_episode(self, success: Optional[bool] = None):
        if self.action_accumulator is not None:
            self._fill_ptz_gaps(self.action_accumulator)
        super().end_episode(success)

    def _fill_ptz_gaps(self, acc):
        """Give steps without a commanded action a valid camera target.

        TimestampActionAccumulator leaves steps with no exec_actions call (recording
        started before the first action, or a paused / idle policy) as zeros, or as
        copies of older rows after np.resize. For the robot part that is pre-existing
        RealEnv behaviour; for the camera it would record pan 0 / tilt 0 / zoom 0, which
        isn't a real target. Such steps get the target that was in force: the previous
        command (forward fill), or the first command for leading steps.
        """
        n = len(acc)
        if n == 0 or acc.action_buffer is None or acc.action_buffer.shape[-1] != ACTION_DIM:
            return
        written = acc.timestamp_buffer[:n]
        slot = acc.start_time + np.arange(n) * acc.dt
        valid = (written >= slot - 1e-4) & (written < slot + acc.dt + 1e-4)
        if valid.all():
            return
        ptz = acc.action_buffer[:n, ROBOT_ACTION_DIM:ACTION_DIM]
        if not valid.any():
            ptz[:] = self.ptz.state()[0]
        else:
            idx = np.where(valid, np.arange(n), -1)
            idx = np.maximum.accumulate(idx)                # last valid step at or before i
            idx[idx < 0] = np.argmax(valid)                 # leading gap: first valid step (refined below)
            ptz[:] = ptz[idx]
        held = getattr(self, '_ptz_target_at_start', None)
        if held is not None and not valid[0]:
            ptz[:np.argmax(valid) if valid.any() else n] = held   # before the first action: what was held
        print(f"[PTZEnv] {int((~valid).sum())}/{n} steps had no commanded action; "
              "their camera target was set to the one in force", flush=True)

    def _remove_videos(self, episode_id):
        super()._remove_videos(episode_id)
        path = self.output_dir.joinpath('videos_timestamps', str(episode_id))
        if path.exists():
            shutil.rmtree(str(path))


# ============================================================================ teleop

class HeldKeyCounter(KeystrokeCounter):
    """KeystrokeCounter that also knows which keys are held down right now."""

    def __init__(self):
        self.held = set()
        super().__init__()

    def on_press(self, key):
        with self.lock:
            self.held.add(key)
        super().on_press(key)

    def on_release(self, key):
        with self.lock:
            self.held.discard(key)

    def is_held(self, key):
        with self.lock:
            return key in self.held


def ptz_limits(zoom_max):
    return np.array([-PAN_LIMIT, -TILT_LIMIT, ZOOM_MIN]), np.array([PAN_LIMIT, TILT_LIMIT, zoom_max])


def ptz_key_delta(key_counter, step):
    """Held keys -> change of (pan, tilt, zoom) this step. step = per-step amounts (3,).

    left/right: pan + / -   (pan + = left)
    down/up:    tilt + / -  (tilt + = down)
    = / -:      zoom in / out
    """
    held = key_counter.is_held
    return np.array([
        held(Key.left) - held(Key.right),
        held(Key.down) - held(Key.up),
        held(KeyCode(char='=')) - held(KeyCode(char='-')),
    ], dtype=np.float64) * np.asarray(step, dtype=np.float64)


# ============================================================================ policy inputs

def eef_pos_quat(eef_pose):
    """(T,16) column-major 4x4 -> pos (T,3), quat xyzw (T,4). Same as training's
    real_data_conversion.extract_quat_and_translation_from_lowdim."""
    from scipy.spatial.transform import Rotation
    m = np.asarray(eef_pose).reshape(-1, 4, 4).transpose(0, 2, 1)
    return m[:, :3, 3].astype(np.float32), Rotation.from_matrix(m[:, :3, :3]).as_quat().astype(np.float32)


def build_policy_obs(env_obs, shape_meta):
    """Env obs -> Diffusion Policy inputs (numpy, (T, ...), no batch dim).

    get_real_obs_dict handles rgb keys (resized to shape_meta) and robot_eef_pose.
    Added here: robot_eef_pos / robot_eef_quat when listed on their own (task
    real_ptz_image), and every other low_dim key (ptz_state, robot_gripper_width, ...)
    as float32 (T, *shape). For shape_meta without such keys the result is exactly
    get_real_obs_dict's.
    """
    from solar.panda_env.real_world.real_inference_util import get_real_obs_dict
    obs = get_real_obs_dict(env_obs, shape_meta)
    wanted = shape_meta['obs']
    if any(k in wanted for k in DERIVED_FROM_EEF_POSE) and 'robot_eef_pose' in env_obs:
        pos, quat = eef_pos_quat(env_obs['robot_eef_pose'])
        obs.setdefault('robot_eef_pos', pos)
        obs.setdefault('robot_eef_quat', quat)
    for key, attr in wanted.items():
        if attr.get('type', 'low_dim') != 'low_dim' or key in obs or key == 'robot_eef_pose':
            continue
        if key in env_obs:
            arr = np.asarray(env_obs[key], dtype=np.float32)
            obs[key] = arr.reshape((arr.shape[0],) + tuple(attr['shape']))
    return obs


def check_policy_obs_keys(env_obs, shape_meta):
    """Raise SystemExit listing missing keys if the policy wants inputs the env lacks."""
    missing = [k for k in shape_meta['obs'] if k not in env_obs
               and not (k in DERIVED_FROM_EEF_POSE and 'robot_eef_pose' in env_obs)]
    if missing:
        raise SystemExit(f"Policy needs obs keys {missing}, but the env provides {sorted(env_obs)}. "
                         "Check --tactile-sensor and that the policy was trained on PTZ data.")
    return sorted(build_policy_obs(env_obs, shape_meta))


def policy_action_dim(shape_meta):
    shape = tuple(shape_meta['action']['shape'])
    if len(shape) != 1 or shape[0] not in (ROBOT_ACTION_DIM, ACTION_DIM):
        raise SystemExit(f"Policy action shape {shape} is not supported: expected "
                         f"({ACTION_DIM},) = robot 7 + PTZ 3, or ({ROBOT_ACTION_DIM},) robot only.")
    return shape[0]
