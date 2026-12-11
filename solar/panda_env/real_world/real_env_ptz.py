"""RealEnv variant (deoxys backend) that uses an OBSBOT PTZ camera instead of RealSense.

Differences from RealEnv (real_env_mini.py):
  * Vision: one OBSBOT camera (PTZCamera). Obs key 'camera_0' is RGB at obs_image_resolution
    (default 640x360, 16:9). No depth.
  * The camera's 3 DoF are part of the data:
      action  (10,) = [robot action (7) | ptz target pan, tilt, zoom (3)]
      obs     'ptz_state' (3,) = measured [pan, tilt, zoom], 'ptz_timestamp' (scalar)
    Pan/tilt are gimbal motor angles in degrees (pan + = left, tilt + = down), zoom is the ratio.
  * Full-resolution video: videos/<episode>/0.mp4 (1920x1080 by default, H.264), with the
    capture time of every frame in videos_timestamps/<episode>/0.npy.

The PTZ logic lives in ptz_env.PTZEnvMixin, shared with the polymetis variant
(~/monometis/solar_polymetis/real_env_polymetis_ptz.py). This file only adds the deoxys robot.
"""
from typing import Optional

from solar.panda_env.real_world.low_level_panda_controller_mini import LowLevelPanda
from solar.panda_env.real_world.ptz_env import (  # noqa: F401  (re-exported)
    ACTION_DIM, PTZ_ACTION_DIM, ROBOT_ACTION_DIM, PTZEnvMixin)
from solar.panda_env.real_world.real_env_mini import DEFAULT_OBS_KEY_MAP, RealEnv


class RealEnvPTZ(PTZEnvMixin, RealEnv):
    def __init__(self,
                 output_dir='data/default',
                 frequency=10,
                 n_obs_steps=2,
                 obs_image_resolution=(640, 360),
                 max_obs_buffer_size=30,
                 obs_key_map=DEFAULT_OBS_KEY_MAP,
                 ptz_device=None,
                 video_capture_fps=30,
                 video_capture_resolution=(1920, 1080),
                 video_crf=21,
                 ptz_cmd_endpoint="tcp://127.0.0.1:5570",
                 ptz_state_endpoint="tcp://127.0.0.1:5571",
                 ptz_stale_seconds=0.5,
                 ptz_zoom_max=2.0,
                 shm_manager=None,
                 args=None,
                 enable_gelsight: bool = True,
                 gelsight_cfg: Optional[dict] = None,
                 gelsight_fps: float = 30.0,
                 gelsight_video_ext: str = "mp4",
                 gelsight_codec: Optional[str] = None,
                 save_combined_video: bool = False,
                 **_unused):
        # RealEnv.__init__ is not called: it always opens RealSense cameras.
        self._init_ptz(
            output_dir=output_dir, frequency=frequency, n_obs_steps=n_obs_steps,
            obs_image_resolution=obs_image_resolution, max_obs_buffer_size=max_obs_buffer_size,
            obs_key_map=obs_key_map, ptz_device=ptz_device, video_capture_fps=video_capture_fps,
            video_capture_resolution=video_capture_resolution, video_crf=video_crf,
            ptz_cmd_endpoint=ptz_cmd_endpoint, ptz_state_endpoint=ptz_state_endpoint,
            ptz_stale_seconds=ptz_stale_seconds, ptz_zoom_max=ptz_zoom_max,
            enable_gelsight=enable_gelsight, gelsight_cfg=gelsight_cfg, gelsight_fps=gelsight_fps,
            gelsight_video_ext=gelsight_video_ext, gelsight_codec=gelsight_codec,
            save_combined_video=save_combined_video)
        self.robot = LowLevelPanda(
            shm_manager=shm_manager,
            frequency=125,
            gain=300,
            joint_init_flag=True,
            launch_timeout=getattr(args, 'robot_launch_timeout', 15),
            soft_real_time=False,
            verbose=False,
            receive_keys=None,
            get_max_k=max_obs_buffer_size,
            args=args,
            enable_gelsight=enable_gelsight,
            gelsight_cfg=gelsight_cfg,
            gelsight_codec=gelsight_codec,
        )
