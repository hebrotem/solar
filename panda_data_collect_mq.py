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
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from solar.third_party.quest_teleop.meta_quest_controller import MetaQuestController
from solar.third_party.track_sight_utils.tracksight_controller import TrackSightController

import argparse
import time

from deoxys.franka_interface import FrankaInterface
from deoxys.utils.config_utils import get_default_controller_config
from deoxys.utils.input_utils import input2action
from deoxys.utils.io_devices import SpaceMouse
from deoxys.utils.log_utils import get_deoxys_example_logger


def main(vis_camera_idx = 0, frequency = 10):
    dt = 1/frequency

    parser = argparse.ArgumentParser()
    parser.add_argument("--interface-cfg", type=str, default="third_party/deoxys_control/deoxys/config/charmander.yml")
    parser.add_argument("--controller-type", type=str, default="OSC_POSE")
    parser.add_argument("--vendor-id", type=int, default=9583)
    parser.add_argument("--product-id", type=int, default=50741)
    parser.add_argument("--output-dir", type=str, default='data/debug')
    args = parser.parse_args()
    controller_type = "OSC_POSE"

    with SharedMemoryManager() as shm_manager:
        with KeystrokeCounter() as key_counter, \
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

            # device = SpaceMouse(vendor_id=args.vendor_id, product_id=args.product_id)
            # device.start_control()
            device = MetaQuestController(is_mirror_control=True)
            # gripper = TrackSightController()

            while not stop:
                # calculate timing
                t_cycle_end = t_start + (iter_idx + 1) * dt

                t_command_target = t_cycle_end + dt

                # pump obs
                obs = env.get_obs()
                # handle key presses
                press_events = key_counter.get_press_events()
                for key_stroke in press_events:
                    if key_stroke == KeyCode(char='q'):
                        # Exit program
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
                        key_counter.clear()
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
                        # delete
                stage = key_counter[Key.space]
                
                if 'robot_eef_pose' in obs:
                    current_pose_matrix = obs['robot_eef_pose'][-1].reshape(4, 4).T
                    current_arm_pos = current_pose_matrix[:3, 3]
                    current_arm_ori = st.Rotation.from_matrix(current_pose_matrix[:3, :3]).as_quat()
                    # print(f"Current pose matrix: {current_pose_matrix}")  # DEBUG
                else:
                    current_arm_pos = np.array([0.0, 0.0, 0.0])
                    current_arm_ori = np.array([1.0, 0.0, 0.0, 0.0])
                    
                device.update_joystick_state(
                        hand_side='left',
                        current_arm_pos=current_arm_pos,
                        current_arm_ori=current_arm_ori
                    )
                action, gripper_control = device.input2action(controller_type=controller_type)
                print(f"Action: {action}, Gripper Control: {gripper_control}")
                # print(f"Action: {action}, Gripper Control: {gripper_control}")
                # execute teleop command
                
                # gripper.control_gripper(gripper_control)
                
                env.exec_actions(
                    actions=[action], # teleop action, 这个要和spacemouse对齐，根据controller_type来修改action
                    timestamps=[t_command_target-time.monotonic()+time.time()],
                    stages=[stage])
                precise_wait(t_cycle_end)
                iter_idx += 1


if __name__ == '__main__':
    main()