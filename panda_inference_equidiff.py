import time
from multiprocessing.managers import SharedMemoryManager
import click
import cv2
import numpy as np
import torch
import dill
import hydra
import pathlib
import skvideo.io
from omegaconf import OmegaConf
import scipy.spatial.transform as st

from solar.panda_env.common.precise_sleep import precise_wait
from solar.panda_env.real_world.real_inference_util_equidiff import (
    get_real_obs_resolution, 
    get_real_obs_dict)
from solar.panda_env.common.pytorch_util import dict_apply
from diffusion_policy.workspace.base_workspace import BaseWorkspace
from diffusion_policy.policy.base_image_policy import BaseImagePolicy
from solar.panda_env.common.cv2_util import get_image_transform

from deoxys.franka_interface import FrankaInterface
from deoxys.utils.config_utils import get_default_controller_config
from deoxys.utils.input_utils import input2action
from deoxys.utils.io_devices import SpaceMouse
from deoxys.utils.log_utils import get_deoxys_example_logger
import argparse
from solar.panda_env.real_world.real_env import RealEnv
from solar.panda_env.real_world.keystroke_counter import (
    KeystrokeCounter, Key, KeyCode
)

from diffusion_policy.workspace.base_workspace import BaseWorkspace
from diffusion_policy.policy.robomimic_image_policy import RobomimicImagePolicy
from diffusion_policy.dataset.base_dataset import BaseImageDataset
from diffusion_policy.env_runner.base_image_runner import BaseImageRunner
from diffusion_policy.common.checkpoint_util import TopKCheckpointManager
from diffusion_policy.common.json_logger import JsonLogger
from diffusion_policy.common.pytorch_util import dict_apply, optimizer_to

OmegaConf.register_new_resolver("eval", eval, replace=True)

@click.command()
@click.option('--input', '-i', default='/home/zhiyuan/Project/solar/data/outputs/0325_stack/equidiff/latest.ckpt', help='Path to checkpoint')
@click.option('--output', '-o', default='data/inference/output_equidiff_stack0325'
'', help='Directory to save recording')
@click.option('--frequency', '-f', default=10, type=float, help="Control frequency in Hz.")
def main(input, output, frequency):

    # load checkpoint
    ckpt_path = input
    payload = torch.load(open(ckpt_path, 'rb'), pickle_module=dill)
    cfg = payload['cfg']

    cls = hydra.utils.get_class(cfg._target_)
    workspace = cls(cfg)
    workspace: BaseWorkspace
    workspace.load_payload(payload, exclude_keys=None, include_keys=None)


    policy: BaseImagePolicy
    policy = workspace.model
    if cfg.training.use_ema:
        policy = workspace.ema_model

    device = torch.device('cuda')
    policy.eval().to(device)
    policy.num_inference_steps = 20
    # setup experiment
    dt = 1/frequency

    parser = argparse.ArgumentParser()
    parser.add_argument("--interface-cfg", type=str, default="third_party/deoxys_control/deoxys/config/charmander.yml")
    parser.add_argument("--controller-type", type=str, default="OSC_POSE")
    parser.add_argument("--vendor-id", type=int, default=9583)
    parser.add_argument("--product-id", type=int, default=50741)
    args = parser.parse_args()
    controller_type = args.controller_type

    obs_res = get_real_obs_resolution(cfg.task.shape_meta)
    n_obs_steps = cfg.n_obs_steps

    with SharedMemoryManager() as shm_manager:
        with KeystrokeCounter() as key_counter, \
            RealEnv(
                # recording resolution
                output_dir=output,
                obs_image_resolution=(320, 240),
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

            print("Waiting for realsense")
            time.sleep(1.0)

            sp = SpaceMouse(vendor_id=args.vendor_id, product_id=args.product_id)
            sp.start_control()

            obs = env.get_obs()
            t_start = time.monotonic()
            iter_idx = 0
            while 'robot_eef_pose' not in obs.keys():
                t_cycle_end = t_start + (iter_idx + 1) * dt
                t_sample = t_cycle_end
                t_command_target = t_cycle_end + dt
                precise_wait(t_sample)
                action, grasp = input2action(
                    device=sp,
                    controller_type=controller_type,
                )
                # execute teleop command
                env.exec_actions(
                    actions=[action], 
                    timestamps=[t_command_target-time.monotonic()+time.time()])
                # pump obs
                obs = env.get_obs()
                #print(obs.keys())
                precise_wait(t_cycle_end)
                iter_idx += 1
    
            stop = False
            rollouts = False
            humancontrol = True
            t_start = time.monotonic()
            iter_idx = 0

            policy.reset()
            action_seq = None
            while not stop:
                # ========= human control loop ==========
                t_cycle_end = t_start + (iter_idx + 1) * dt
                t_sample = t_cycle_end
                t_command_target = t_cycle_end + dt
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
                        action_seq = None
                        print('Recording!')
                    elif key_stroke == KeyCode(char='c'):
                        # Stop recording
                        env.end_episode()
                        key_counter.clear()
                        env.reset_pose()
                        while not env.is_reset_pose():
                            env.reset_pose()
                            time.sleep(0.1)
                        print('Stopped.')
                    elif key_stroke == KeyCode(char='b'):
                        policy.reset()
                        rollouts = True
                        humancontrol = False
                    elif key_stroke == KeyCode(char='h'):
                        humancontrol = True
                        rollouts = False

                # ========== policy control loop ==============
                try:
                    # start episode
                    if humancontrol:
                        precise_wait(t_sample)
                        action, grasp = input2action(
                            device=sp,
                            controller_type=controller_type,
                        )
                        # execute teleop command
                        env.exec_actions(
                            actions=[action], 
                            timestamps=[t_command_target-time.monotonic()+time.time()])
                        precise_wait(t_cycle_end)
                        iter_idx += 1
                    if rollouts:
                        # Only predict new actions when we've used up the previous sequence
                        if action_seq is None or len(action_seq) == 0:
                            print('inference')
                            obs = env.get_obs()
                            #print(obs['camera_0'].shape)
                            # run inference
                            with torch.no_grad():

                                obs_dict_np = get_real_obs_dict(
                                    env_obs=obs, shape_meta=cfg.task.shape_meta)
                                obs_dict = dict_apply(obs_dict_np, 
                                    lambda x: torch.from_numpy(x).unsqueeze(0).to('cuda:0'))
                                #print(obs_dict['camera_0'].shape)
                                #print(obs_dict['robot_eef_pose'].shape)
                                policy.cuda()
                                result = policy.predict_action(obs_dict)

                                action_seq = result['action'][0].detach().to('cpu').numpy().tolist()
                                #print('action',action_seq)
                        # Execute the next action in the sequence
                        if action_seq is not None:
                            action = action_seq.pop(0)
                            # Update timestamp based on current time plus dt
                            current_time = time.time()
                            env.exec_actions(
                                actions=[action],
                                timestamps=[current_time + dt]
                            )

                        # Wait until next control cycle
                        t_cycle_end = time.monotonic() + dt
                        precise_wait(t_cycle_end)
                        iter_idx += 1

                except KeyboardInterrupt:
                    print("Interrupted!")
                    # stop robot.
                    env.end_episode()
                
                    print("Stopped.")

# %%
if __name__ == '__main__':
    main()