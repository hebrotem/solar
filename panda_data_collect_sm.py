import time
from multiprocessing.managers import SharedMemoryManager
import click
import cv2
import numpy as np
import scipy.spatial.transform as st
from solar.panda_env.real_world.real_env import RealEnv
from solar.panda_env.common.precise_sleep import precise_wait
from solar.panda_env.real_world.keystroke_counter import (
    KeystrokeCounter, Key, KeyCode
)


import argparse
import time

from deoxys.franka_interface import FrankaInterface
from deoxys.utils.config_utils import get_default_controller_config
from deoxys.utils.input_utils import input2action
from deoxys.utils.io_devices import SpaceMouse
from deoxys.utils.log_utils import get_deoxys_example_logger

def main(vis_camera_idx = 0, frequency = 10):
            RealEnv(
                # recording resolution
                output_dir=args.output_dir,
                obs_image_resolution=(640,480),
                enable_multi_cam_vis=True,
                record_raw_video=True,
                # number of threads per camera view for video recording (SH.264)
                thread_per_video=3,
                # video recording quality, lower is better (but slower).
                video_crf=21,
                shm_manager=shm_manager,
                args = args,
                frequency=frequency,
            ) as env:
            cv2.setNumThreads(1)

            # realsense exposure
            env.realsense.set_exposure(exposure=120, gain=0)
            # realsense white balance
            env.realsense.set_white_balance(white_balance=5900)

            time.sleep(1.0)
            print('Ready!')
            t_start = time.monotonic()
            iter_idx = 0
            stop = False
            is_recording = False

            device = SpaceMouse(vendor_id=args.vendor_id, product_id=args.product_id)
            device.start_control()

            while not stop:
                # calculate timing
                t_cycle_end = t_start + (iter_idx + 1) * dt

                        stop = True
                    elif key_stroke == KeyCode(char='a'):
                        # Start recording
                        env.start_episode(t_start + (iter_idx + 2) * dt - time.monotonic() + time.time())
                        key_counter.clear()
                        is_recording = True
                        print('Recording!')
                    elif key_stroke == KeyCode(char='b'):
                        # Stop recording
                        env.end_episode()
                        key_counter.clear()action
                        is_recording = False
                        env.reset_pose()
                        while not env.is_reset_pose():
                            env.reset_pose()
                            time.sleep(0.1)
                        print('Stopped.')

                    elif key_stroke == Key.backspace:
                        # Delete the most recent recorded episode
                        if click.confirm('Are you sure to drop an episode?'):
                            env.drop_episode()
                            key_counter.clear()
                            is_recording = False
                        # deleteaction
                stage = key_counter[Key.space]

                # get teleop command
                action, grasp = input2action(
                    device=device,
                    controller_type=controller_type,
                )

                # execute teleop command
                env.exec_actions(
                    actions=[action], 
                    timestamps=[t_command_target-time.monotonic()+time.time()],
                    stages=[stage])
                precise_wait(t_cycle_end)
                iter_idx += 1


if __name__ == '__main__':
    main()