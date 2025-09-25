"""Example script of moving robot joint positions."""

import argparse
import pickle
import threading
import time
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np

from deoxys import config_root
from deoxys.experimental.motion_utils import reset_joints_to
from deoxys.franka_interface import FrankaInterface
from deoxys.utils import YamlConfig, transform_utils
from deoxys.utils.config_utils import (get_default_controller_config,
                                       verify_controller_config)
from deoxys.utils.input_utils import input2action
from deoxys.utils.log_utils import get_deoxys_example_logger
from deoxys.utils.quest_rec import QuestReceiver, QuestProcessor
from scipy.spatial.transform import Rotation as R
logger = get_deoxys_example_logger()


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--interface-cfg", type=str, default="charmander.yml")
    parser.add_argument("--controller-type", type=str, default="OSC_POSITION")
    args = parser.parse_args()
    return args

def main():
    args = parse_args()

    robot_interface = FrankaInterface(
        config_root + f"/{args.interface_cfg}", use_visualizer=False
    )
    controller_type = args.controller_type

    controller_cfg = get_default_controller_config(controller_type)

    reset_joint_positions = [
        0.09162008114028396,
        -0.19826458111314524,
        -0.01990020486871322,
        -2.4732269941140346,
        -0.01307073642274261,
        2.30396583422025,
        0.8480939705504309,
    ]

    reset_joints_to(robot_interface, reset_joint_positions)

    quest_receiver = QuestReceiver(mode="controller")
    quest_processor = QuestProcessor(use_headset_frame=True)
    
    quest_receiver_thread = threading.Thread(target=quest_receiver.start)
    quest_receiver_thread.start()
    
    quest_processor.set_pos_scale(1)
    quest_processor.set_offset("L", "ori", np.array([0.03805681, -0.11161286,  0.98624863, -0.11579246]))
    unlock_pos_L = np.array([0.0, 0.0, 0.0])
    last_pos_L = np.array([0.0, 0.0, 0.0])
    pos2 = np.array([0.0, 0.0, 0.0])
    quat2 = np.array([0.0, 0.0, 0.0, 1.0]) 
    last_franka_pos = np.array([0.0, 0.0, 0.0])
    
    while True:
        current_pose = robot_interface.last_eef_pose
        current_pos = current_pose[:3, 3:]
        current_rot = current_pose[:3, :3]
        current_quat = transform_utils.mat2quat(current_rot)
        # print(f"Current position: {current_pos.flatten()}, Current orientation: {current_quat}")
        headset_pos = quest_processor.get_headset_position(quest_receiver.headset_pose)
        headset_quat = quest_processor.get_headset_orientation(quest_receiver.headset_pose)
        # get quest data
        if quest_processor.is_controller_on(quest_receiver.left_controller):
            quat2 = quest_processor.get_orientation(quest_receiver.left_controller)
            pos2 = quest_processor.get_position(quest_receiver.left_controller)
            if quest_receiver.left_controller.index_trigger:
                gripper_action = 1.0
            else:
                gripper_action = -1.0
            pos2 = pos2 - unlock_pos_L
            
            rot_mat = np.array(
                [
                    [0, 1, 0],
                    [-1, 0, 0],
                    [0, 0, 1],
                ]
            )
            pos2 = np.dot(rot_mat, pos2)
            
            target_pos = pos2.reshape(3, 1) + last_franka_pos

            q_rot = np.array([1, 0, 0, 0])    # 绕 x 轴 180°
            # 左乘 Hamilton 乘法
            from scipy.spatial.transform import Rotation as R
            quat2 = (R.from_quat(q_rot) * R.from_quat(quat2)).as_quat()
            # 交换xy轴角度  
            R_old = R.from_quat(quat2).as_matrix() 
            S = np.array([
                [0, 1, 0],
                [1, 0, 0],
                [0, 0, 1]
            ])
            R_new = S @ R_old @ S 
            
            # 3. 绕 Z 轴 180°（同时反向 X、Y）
            P      = np.diag([1, 1, 1])
            R_mod  = P @ R_new @ P

            # 4. 转四元数 [x, y, z, w]
            quat2  = R.from_matrix(R_mod).as_quat()
            
            target_quat = quat2
            
            # print(f"Target orientation: {target_quat}, Current orientation: {current_quat}")
            # print(f"Current angle: {transform_utils.quat2axisangle(current_quat)}")
            # print(f"Target angle: {transform_utils.quat2axisangle(target_quat)}")
            if np.dot(target_quat, current_quat) < 0.0:
                current_quat = -current_quat

            quat_diff = transform_utils.quat_distance(target_quat, current_quat)
            axis_angle_diff = transform_utils.quat2axisangle(quat_diff)
            axis_angle_diff[0] = axis_angle_diff[0]
            action_pos = (target_pos - current_pos).flatten() * 10
            action_axis_angle = axis_angle_diff.flatten() * 1
            action_pos = np.clip(action_pos, -1.0, 1.0)
            action_axis_angle = np.clip(action_axis_angle, -0.5, 0.5)
            
            action = action_pos.tolist() + action_axis_angle.tolist() + [gripper_action]
            # logger.info(f"Axis angle action {action_axis_angle.tolist()}")
            print(np.round(action, 2))
            robot_interface.control(
                controller_type=controller_type,
                action=action,
                controller_cfg=controller_cfg,
            )
        
        else:
            unlock_pos_L = quest_processor.get_position(quest_receiver.left_controller)
            last_franka_pos = current_pos
            
        # print(f"Right Button state: {quest_receiver.left_controller.buttons}")
        # print(f"Left Button state: {quest_receiver.left_controller.buttons}")
        if quest_receiver.left_controller.buttons.get("Three", None):
            reset_joints_to(robot_interface, reset_joint_positions)
        if quest_receiver.left_controller.buttons.get("Four", None):
            offset_quat = quest_processor.get_orientation(quest_receiver.left_controller, is_raw_data=True)
    robot_interface.close()


if __name__ == "__main__":
    main()
