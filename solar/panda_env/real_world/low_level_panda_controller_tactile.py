import os
import time
import enum
import multiprocessing as mp
from multiprocessing.managers import SharedMemoryManager
import scipy.interpolate as si
import scipy.spatial.transform as st
import numpy as np
from solar.panda_env.shared_memory.shared_memory_queue import (
    SharedMemoryQueue, Empty)
from solar.panda_env.shared_memory.shared_memory_ring_buffer import SharedMemoryRingBuffer
from solar.panda_env.common.pose_trajectory_interpolator import PoseTrajectoryInterpolator

### 📌import tactile ###
import sys
import os
sys.path.append(os.path.dirname(__file__))

from typing import List, Dict
from solar.panda_env.real_world.tactile_recorder import TactileRecorder, TactileModality

### 📌 debug tactile img saving ###
import cv2  
from pathlib import Path

import argparse
import json
import os
import pickle
import threading
from pathlib import Path

import h5py
import matplotlib.pyplot as plt


from deoxys import config_root
from deoxys.franka_interface import FrankaInterface
from deoxys.utils import YamlConfig
from deoxys.utils.config_utils import (add_robot_config_arguments,
                                       get_default_controller_config)
from deoxys.utils.input_utils import input2action
from deoxys.utils.io_devices import SpaceMouse
from deoxys.utils.log_utils import get_deoxys_example_logger


class Command(enum.Enum):
    STOP = 0
    RUN = 1

class LowLevelPanda(mp.Process):
    """
    To ensure sending command to the robot with predictable latency
    this controller need its separate process (due to python GIL)
    """


    def __init__(self,
            shm_manager: SharedMemoryManager, 
            frequency=50, 
            joint_init_flag = False,
            gain=300,
            launch_timeout=3,
            soft_real_time=False,
            verbose=False,
            receive_keys=None,
            get_max_k=128,
            args=None,
            ):
        """
        frequency: CB2=125, UR3e=500
        gain: [100, 2000] proportional gain for following target position
        soft_real_time: enables round-robin scheduling and real-time priority
            requires running scripts/rtprio_setup.sh before hand.

        """
        # verify
        assert 0 < frequency <= 500
        assert 100 <= gain <= 2000

        super().__init__(name="LowLevelPanda")

        self.frequency = frequency
        self.gain = gain
        self.launch_timeout = launch_timeout

        self.soft_real_time = soft_real_time
        self.verbose = verbose

        # build reset queue
        reset_queue = SharedMemoryQueue.create_from_examples(
            shm_manager=shm_manager,
            examples={
            'joint_init_flag': joint_init_flag
            },
            buffer_size=5
        )
        reset_queue.put({
            'joint_init_flag': joint_init_flag
        })

        # build input queue
        example = {
            'cmd': Command.RUN.value,
            'action': np.zeros((7,), dtype=np.float64),
            'duration': 0.0,
            'target_time': 0.0
        }
        input_queue = SharedMemoryQueue.create_from_examples(
            shm_manager=shm_manager,
            examples=example,
            buffer_size=256
        )

        # build ring buffer
        if receive_keys is None:
            receive_keys = [
                "joint_states",
                "ee_states",
                "gripper_states",
                "action",
                "tactile_right_image" ,
            ]

        example = dict()

        example = {
            "ee_states": np.zeros((16,)),
            "joint_states": np.zeros((7,)),
            "action": np.zeros((7,)),
            "tactile_right_image":np.zeros((240,320,3), dtype=np.uint8),
        }
        example['robot_receive_timestamp'] = time.time()
        ring_buffer = SharedMemoryRingBuffer.create_from_examples(
            shm_manager=shm_manager,
            examples=example,
            get_max_k=get_max_k,
            get_time_budget=0.2,
            put_desired_frequency=frequency
        )

        self.ready_event = mp.Event()
        self.reset_event = mp.Event()
        self.input_queue = input_queue
        self.ring_buffer = ring_buffer
        self.receive_keys = receive_keys
        self.args = args
        self.joint_init_flag = joint_init_flag
        self.reset_queue = reset_queue

    # ========= launch method ===========
    def start(self, wait=True):
        super().start()
        if wait:
            self.start_wait()
        if self.verbose:
            print(f"[LowLevelPanda] Controller process spawned at {self.pid}")

    def stop(self, wait=True):
        message = {
            'cmd': Command.STOP.value
        }
        self.input_queue.put(message)
        if wait:
            self.stop_wait()

    def start_wait(self):
        self.ready_event.wait(self.launch_timeout)
        assert self.is_alive()
    
    def stop_wait(self):
        self.join()
    
    @property
    def is_ready(self):
        return self.ready_event.is_set()

    # ========= context manager ===========
    def __enter__(self):
        self.start()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.stop()
        
    # ========= command methods ============
    
    def schedule_waypoint(self, pose, target_time):
        assert target_time > time.time()
        pose = np.array(pose)

        #assert pose.shape == (6,)

        message = {
            'cmd': Command.RUN.value,
            'action': pose,
            'target_time': target_time
        }
        self.input_queue.put(message)

    def reset_pose(self):

        self.reset_event.clear()
        message = {
            'joint_init_flag': False
        }
        self.reset_queue.put(message)

    def is_reset_pose(self):
        return self.reset_event.is_set()
    # ========= receive APIs =============
    def get_state(self, k=None, out=None):
        if k is None:
            return self.ring_buffer.get(out=out)
        else:
            return self.ring_buffer.get_last_k(k=k,out=out)
    
    def get_all_state(self):
        return self.ring_buffer.get_all()
    
    # ========= main loop in process ============
    def run(self):

        # enable soft real-time
        if self.soft_real_time:
            os.sched_setscheduler(
                0, os.SCHED_RR, os.sched_param(20))

        robot_interface = FrankaInterface(self.args.interface_cfg)
        try:
            # init pose
            controller_cfg = get_default_controller_config(controller_type=self.args.controller_type)
            
            tactile_names: List[str] = ["right"]
            tactile_modalities: Dict[str, List[TactileModality]] = {
                "right": [TactileModality.IMAGE],
            }
            tactile_recorders = {}
            for name in tactile_names:
                tactile_recorders[name] = TactileRecorder(
                    name, tactile_modalities[name], init_node=True
                )

                
            # main loop
            iter_idx = 0
            keep_running = True

            while keep_running:
                start_time = time.monotonic()
                end_time = start_time + 1 / self.frequency

                # fetch command from queue

                reset_flags = self.reset_queue.get_all()

                new_reset_flag = dict()
                for key, value in reset_flags.items():
                    new_reset_flag[key] = value[len(reset_flags['joint_init_flag'])-1]

                if new_reset_flag['joint_init_flag'] == False:
                    self.reset_event.set()
                    reset_joint_positions = [
                        0.09162008114028396,
                        -0.19826458111314524,
                        -0.01990020486871322,
                        -2.4732269941140346,
                        -0.01307073642274261,
                        2.30396583422025,
                        0.8480939705504309,
                    ]
                    # This is for varying initialization of joints a little bit to
                    # increase data variation.
                    reset_joint_positions = [
                        e + np.clip(np.random.randn() * 0.005, -0.005, 0.005)
                        for e in reset_joint_positions
                    ]
                    action = reset_joint_positions + [-1.0]

                    while True:
                        if len(robot_interface._state_buffer) > 0:

                            if (
                                np.max(
                                    np.abs(
                                        np.array(robot_interface._state_buffer[-1].q)
                                        - np.array(reset_joint_positions)
                                    )
                                )
                                < 5e-3
                            ):
                                break

                        robot_interface.control(
                            controller_type="JOINT_POSITION",
                            action=action,
                            controller_cfg=get_default_controller_config(controller_type="JOINT_POSITION"),
                        )
                    robot_interface.close()
                    #self.reset_event.set()
                message = {
                        'joint_init_flag': True
                }
                self.reset_queue.put(message)


                try:
                    commands = self.input_queue.get_all()
                except:
                    continue
                while len(commands['cmd']) == 0:
                    time.sleep(0.001)

                n_cmd = len(commands['cmd'])

                command = dict()
                for key, value in commands.items():
                    command[key] = value[n_cmd-1]
                cmd = command['cmd']

                if cmd == Command.STOP.value:
                    keep_running = False
                    # stop immediately, ignore later commands
                    break
                elif cmd == Command.RUN.value:
                    self.action = commands['action']
                else:
                    keep_running = False
                    break

                curr_action = self.action[-1,:].reshape(7)

                robot_interface.control(
                        controller_type=self.args.controller_type,
                        action=curr_action,
                        controller_cfg=controller_cfg,
                    )

                while len(robot_interface._state_buffer) == 0:
                    continue
                last_state = robot_interface._state_buffer[-1]

                state = dict()
                state = {
                    "ee_states": np.array(last_state.O_T_EE),
                    "joint_states": np.array(last_state.q),
                    "action": np.array(curr_action)
                }

                state['robot_receive_timestamp'] = time.time()

                ###📌 add tactile data to state ###
                for name in tactile_names:
                    tactile_obs = tactile_recorders[name].get_obs()
                    for k, v in tactile_obs.items(): 
                        if v is not None:
                            state[f"tactile_{name}_{k}"] = v
                        else:
                            print('❌ wrong index:', iter_idx)
                self.ring_buffer.put(state)


                curr_time = time.monotonic()
                sleep_time = end_time - curr_time
                if sleep_time > 0:
                    time.sleep(sleep_time)

                # first loop successful, ready to receive command
                if iter_idx == 0:
                    self.ready_event.set()
                iter_idx += 1

        finally:

            self.ready_event.set()