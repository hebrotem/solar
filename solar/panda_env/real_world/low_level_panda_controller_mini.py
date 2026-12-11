import os
import time
import enum
import traceback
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

from typing import List, Dict, Optional
from solar.panda_env.real_world.gelsight_mini_recorder import GelSightMiniRecorder, obs_example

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
    MANIFEEL_START_RECORDING = 2
    MANIFEEL_STOP_RECORDING = 3
    ZERO_GELSIGHT = 4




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
            #_____ Gelsight params _________________________
            enable_gelsight: bool = True,
            gelsight_cfg: Optional[dict] = None,  # GelSightMiniRecorder arguments
            gelsight_codec: Optional[str] = None,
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

        # ______ Gelsight recorder _______
        self.enable_gelsight = enable_gelsight
        self.gelsight_cfg = dict(gelsight_cfg or {})
        self.gelsight_codec = gelsight_codec
        self.tactile_example = {
            f'tactile_right_{k}': v for k, v in
            obs_example(self.gelsight_cfg.get('enable_depth', True)).items()
        } if enable_gelsight else {}
        # ______ End Gelsight recorder _______
        


        # build reset queue
        # reset_queue = SharedMemoryQueue.create_from_extactile_namesamples(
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
        MAX_PATH_LEN = 4096
        example = {
            'cmd': Command.RUN.value,
            'action': np.zeros((7,), dtype=np.float64),
            'duration': 0.0,
            'target_time': 0.0,
            # Used by MANIFEEL_START_RECORDING to carry the output path and fps.
            "gelsight_path": np.array("a" * MAX_PATH_LEN),
            "gelsight_fps": 30.0,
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
                "tactile_right_image",
                "tactile_right_shear3d",
                "tactile_right_markers",
            ]

        example = dict()

        example = {
            "ee_states": np.zeros((16,)),
            "joint_states": np.zeros((7,)),
            "action": np.zeros((7,)),
            **self.tactile_example,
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
        # Queue may be full if the main loop was loop was flooping waypoints right up
        # until shutdown. Drain one slot and retry so STOP always gets through.
        for _attempt in range(30):
            try:
                self.input_queue.put(message)
                break
            except Exception:
                try:
                    self.input_queue.get()
                except Exception:
                    pass
                time.sleep(0.01)
        # self.input_queue.put(message)
        if wait:
            self.stop_wait()

    def start_wait(self):
        ready = self.ready_event.wait(self.launch_timeout)
        if not self.is_alive():
            raise RuntimeError(
                f"[LowLevelPanda] controller process exited during startup "
                f"(exitcode={self.exitcode}). Check the child-process traceback above."
            )
        if not ready:
            raise TimeoutError(
                f"[LowLevelPanda] controller did not become ready within "
                f"{self.launch_timeout}s; process is still alive (pid={self.pid})."
            )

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

        if pose.shape != (7,):
            # This is NOT a "queue full" condition — it's an action-shape
            # mismatch (e.g. a policy trained with a 6-dim action space,
            # missing the gripper channel this queue's shared-memory buffer
            # was allocated for). Swallowing this the same way as a full
            # queue would silently drop every single waypoint with no
            # error, leaving the robot sitting motionless while the script
            # reports success. Fail loudly instead.
            raise ValueError(
                f"[LowLevelPanda] schedule_waypoint: pose has shape "
                f"{pose.shape}, but the input_queue's 'action' field is "
                f"fixed at shape (7,) (pose + gripper). If your policy's "
                f"action space is 6-dim (no gripper channel), pad it with "
                f"an explicit gripper value before calling exec_actions() — "
                f"do not silently truncate/pad here, since the correct "
                f"gripper value during rollout is a policy-specific choice.")

        message = {
            'cmd': Command.RUN.value,
            'action': pose,
            'target_time': target_time
        }
        try:
            self.input_queue.put(message)
        except Exception as e:
            if self.verbose:
                print(f"[LowLevelPanda] WARNING: input_queue put failed "
                      f"(queue full?): {e}")

    def start_gelsight_recording(self, output_path: str, fps: float = 30.0):
        """Tell the robot process to start writing gelsight frames to output_path."""
        try:
            self.input_queue.put({
                "cmd": Command.MANIFEEL_START_RECORDING.value,
                "gelsight_path": str(output_path),
                "gelsight_fps": float(fps),
            })
        except Exception as e:
            print(f"[LowLevelPanda] start_gelsight_recording failed: {e}")

    def stop_gelsight_recording(self):
        """Tell the robot process to flush and close the gelsight video file(s)."""
        try:
            self.input_queue.put({
                "cmd": Command.MANIFEEL_STOP_RECORDING.value,
                "gelsight_path": "",
                "gelsight_fps": 0.0,
            })
        except Exception as e:
            print(f"[LowLevelPanda] stop_gelsight_recording failed: {e}")

    def zero_gelsight(self):
        """Use the current, untouched gel as the new tactile reference."""
        self.input_queue.put({'cmd': Command.ZERO_GELSIGHT.value})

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

        recorder = None
        try:
            try:
                robot_interface = FrankaInterface(self.args.interface_cfg)
            except Exception:
                print("[LowLevelPanda] Failed to initialize FrankaInterface", flush=True)
                traceback.print_exc()
                raise

            controller_cfg = get_default_controller_config(controller_type=self.args.controller_type)

            # Tactile problems must never stop robot control.
            if self.enable_gelsight:
                try:
                    recorder = GelSightMiniRecorder(**self.gelsight_cfg)
                    recorder.start(wait=False)
                except Exception as e:
                    print(f"[LowLevelPanda] GelSight Mini failed to start: {e}")
                    recorder = None

            # main loop
            iter_idx = 0
            keep_running = True
            curr_action = np.zeros(7)

            while keep_running:
                end_time = time.monotonic() + 1 / self.frequency

                # ---- reset (runs once at startup and when reset_pose() is called) ----
                try:
                    flags = self.reset_queue.get_all()['joint_init_flag']
                    flags = np.asarray(flags).reshape(-1)
                    needs_reset = len(flags) == 0 or not bool(flags[-1])
                except Empty:
                    needs_reset = False
                if needs_reset:
                    reset_joint_positions = [0.101, 0.387, -0.058, -1.919, 0.053, 2.327, 0.833]
                    reset_joint_positions = [
                        e + np.clip(np.random.randn() * 0.005, -0.005, 0.005)
                        for e in reset_joint_positions
                    ]
                    action = reset_joint_positions + [-1.0]
                    reset_deadline = time.monotonic() + 30.0
                    while True:
                        if len(robot_interface._state_buffer) > 0 and np.max(np.abs(
                                np.array(robot_interface._state_buffer[-1].q)
                                - np.array(reset_joint_positions))) < 5e-3:
                            break
                        if time.monotonic() >= reset_deadline:
                            raise RuntimeError(
                                "[LowLevelPanda] robot reset timed out after 30s"
                            )
                        robot_interface.control(
                            controller_type="JOINT_POSITION",
                            action=action,
                            controller_cfg=get_default_controller_config(controller_type="JOINT_POSITION"),
                        )
                    self.reset_queue.put({'joint_init_flag': True})
                    self.reset_event.set()

                # ---- commands, in the order they were sent ----
                new_action = False
                try:
                    commands = self.input_queue.get_all()
                except Empty:
                    commands = {'cmd': []}
                for i, cmd in enumerate(commands['cmd']):
                    if cmd == Command.STOP.value:
                        keep_running = False
                        break
                    elif cmd == Command.RUN.value:
                        curr_action = np.array(commands['action'][i]).reshape(7)
                        new_action = True
                    elif cmd == Command.MANIFEEL_START_RECORDING.value:
                        if recorder is None:
                            print("[LowLevelPanda] no GelSight Mini, start-recording command ignored")
                        else:
                            recorder.start_recording(str(commands['gelsight_path'][i]),
                                fps=float(commands['gelsight_fps'][i]), codec=self.gelsight_codec)
                    elif cmd == Command.MANIFEEL_STOP_RECORDING.value:
                        if recorder is None:
                            print("[LowLevelPanda] no GelSight Mini, stop-recording command ignored")
                        else:
                            recorder.stop_recording()
                    elif cmd == Command.ZERO_GELSIGHT.value:
                        if recorder is None:
                            print("[LowLevelPanda] no GelSight Mini, zero command ignored")
                        else:
                            recorder.zero()
                if not keep_running:
                    break

                # move only when a new action arrived, as before
                if new_action:
                    robot_interface.control(
                        controller_type=self.args.controller_type,
                        action=curr_action,
                        controller_cfg=controller_cfg,
                    )

                # ---- publish state every cycle ----
                while len(robot_interface._state_buffer) == 0:
                    time.sleep(0.001)
                last_state = robot_interface._state_buffer[-1]
                state = {
                    "ee_states": np.array(last_state.O_T_EE),
                    "joint_states": np.array(last_state.q),
                    "action": np.array(curr_action),
                    "robot_receive_timestamp": time.time(),
                    **self.tactile_example,   # zeros = no signal
                }
                if recorder is not None:
                    for k, v in recorder.get_obs().items():
                        state[f"tactile_right_{k}"] = v
                self.ring_buffer.put(state)

                if iter_idx == 0:
                    self.ready_event.set()
                iter_idx += 1
                sleep_time = end_time - time.monotonic()
                if sleep_time > 0:
                    time.sleep(sleep_time)

        finally:

            if recorder is not None:
                recorder.stop()
            try:
                if 'robot_interface' in locals():
                    robot_interface.close()
            except Exception:
                traceback.print_exc()
