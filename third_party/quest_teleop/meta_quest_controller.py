import numpy as np
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from teleop.meta_quest import MetaQuest
from typing import Dict
from scipy.spatial.transform import Rotation as R

# constants
RIGHT = 'right'
LEFT  = 'left'

class MetaQuestController:
    def __init__(self):
        self.meta_quest = MetaQuest(use_headset_as_base_frame=True)
        self.meta_quest.set_pos_scale(1.0)
        
        # Current state arrays
        self.joystick_ori: Dict[str, np.ndarray] = {
            "left": np.array([0, 0, 0, 1], dtype=np.float64),
            "right": np.array([0, 0, 0, 1], dtype=np.float64)
        }
        self.joystick_pos: Dict[str, np.ndarray] = {
            "left": np.zeros(3, dtype=np.float64),
            "right": np.zeros(3, dtype=np.float64)
        }
        
        # Control state tracking 
        self.unlock_pos: Dict[str, np.ndarray] = {
            "left": np.zeros(3, dtype=np.float64),
            "right": np.zeros(3, dtype=np.float64)
        }
        self.last_arm_pos: Dict[str, np.ndarray] = {
            "left": np.zeros(3, dtype=np.float64),
            "right": np.zeros(3, dtype=np.float64)
        }
        self.current_arm_pos: Dict[str, np.ndarray] = {
            "left": np.zeros(3, dtype=np.float64),
            "right": np.zeros(3, dtype=np.float64)
        }
        self.current_arm_ori: Dict[str, np.ndarray] = {
            "left": np.array([0, 0, 0, 1], dtype=np.float64),
            "right": np.array([0, 0, 0, 1], dtype=np.float64)
        }
        self.target_arm_pos: Dict[str, np.ndarray] = {
            "left": np.zeros(3, dtype=np.float64),
            "right": np.zeros(3, dtype=np.float64)
        }
        self.target_arm_ori: Dict[str, np.ndarray] = {
            "left": np.array([0, 0, 0, 1], dtype=np.float64),
            "right": np.array([0, 0, 0, 1], dtype=np.float64)
        }

        # Configuration
        self.trigger_threshold = 0.3
        
    def is_joystick_unlocked(self, hand_side: str) -> bool:
        """Check if joystick is unlocked for control
        Args:
            hand_side (str): "left" or "right"
        Returns:
            bool: True if hand trigger is pressed above threshold
        """
        return self.meta_quest.controller_data[hand_side].hand_trigger > self.trigger_threshold

    # TODO: 得到action前记得更新手柄状态
    def update_joystick_state(self, hand_side: str, current_arm_pos: np.ndarray, current_arm_ori: np.ndarray):
        if hand_side not in self.meta_quest.controller_data:
            raise ValueError(f"Invalid hand side: {hand_side}")
        self.current_arm_pos[hand_side] = current_arm_pos
        self.current_arm_ori[hand_side] = current_arm_ori
        self._update_joystick_control(hand_side)

    def _update_joystick_control(self, hand_side: str):
        """Update control state for one hand
        
        Args:
            hand_side (str): "left" or "right"
        """
        if self.is_joystick_unlocked(hand_side):
            # Update orientation and position from VR controller
            self.joystick_ori[hand_side] = self.meta_quest.get_joystick_orientation(hand_side)
            self.joystick_pos[hand_side] = self.meta_quest.get_joystick_position(hand_side)
            
            # Calculate relative position movement
            delta_pos = self.joystick_pos[hand_side] - self.unlock_pos[hand_side]
            # TODO: 设置可以镜像控制的功能,修改delta_pos
            self.target_arm_pos[hand_side] = self.last_arm_pos[hand_side] + delta_pos
            self.target_arm_ori[hand_side] = self.joystick_ori[hand_side]
        else:
            # Controller not unlocked - save current state
            self.last_arm_pos[hand_side] = self.current_arm_pos[hand_side].copy()
            self.unlock_pos[hand_side] = self.meta_quest.get_joystick_position(hand_side).copy()
        
    def input2action(self, controller_type="OSC_POSE"):
        #TODO:待测试
        dpos = (self.target_arm_pos[LEFT] - self.current_arm_pos[LEFT]).flatten() * 10

        # Calculate delta rotation
        d_rotation_mat = R.from_quat(self.target_arm_ori[LEFT]) * R.from_quat(self.current_arm_ori[LEFT]).inv()
        if controller_type == "OSC_POSE":
            drot = d_rotation_mat.as_euler('xyz', degrees=False)
        if controller_type == "OSC_YAW":
            drot = np.array([0, 0, d_rotation_mat.as_euler('xyz', degrees=False)[2]])
        if controller_type == "OSC_POSITION":
            drot = np.zeros(3, dtype=np.float64)
        
        grasp = 1.0 if self.meta_quest.controller_data[LEFT].index_trigger > 0.5 else -1.0
        action = np.concatenate([dpos, drot, grasp])
        gripper_control = np.array(self.meta_quest.controller_data[LEFT].thumbstick.to_array())
        return action, gripper_control
