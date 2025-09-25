import socket
import json
import threading
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple
import numpy as np
from scipy.spatial.transform import Rotation as R
import argparse

@dataclass
class ControllerData:
    position: Dict[str, float] = field(default_factory=lambda: {"x": 0.0, "y": 0.0, "z": 0.0})
    rotation: Dict[str, float] = field(default_factory=lambda: {"w": 0.0, "x": 0.0, "y": 0.0, "z": 0.0})
    thumbstick: Dict[str, float] = field(default_factory=lambda: {"x": 0.0, "y": 0.0})
    index_trigger: float = 0.0
    hand_trigger: float = 0.0
    # buttons: List[Dict[str, Optional[bool]]] = field(default_factory=list)
    buttons: Dict[str, bool] = field(default_factory=dict) 
    hand_side: str = "unknown"  # "left" or "right"

    def get_controller_position(self) -> np.ndarray:
        return np.array([self.position["x"], self.position["y"], self.position["z"]])
    
    def get_controller_rotation(self) -> np.ndarray:
        return np.array([self.rotation["x"], self.rotation["y"], self.rotation["z"], self.rotation["w"]])

@dataclass
class HandData:
    is_tracked: bool = False
    confidence: float = 0.0
    hand_side: str = "unknown"  # "left" or "right"
    joints: List[Dict[str, Dict[str, float]]] = field(default_factory=list)

class QuestReceiver:
    def __init__(self, mode="", print_data=True, udp_ip="0.0.0.0", udp_port=8888):
        self.mode = mode
        self.print_data = print_data
        self.udp_ip = udp_ip
        self.udp_port = udp_port
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind((self.udp_ip, self.udp_port))
        self.running = False
        print(f"Listening for UDP packets on {self.udp_ip}:{self.udp_port}...\n")

        # 保存手柄和手势数据
        self.left_controller = ControllerData(hand_side="left")
        self.right_controller = ControllerData(hand_side="right")
        self.left_hand = HandData(hand_side="left")
        self.right_hand = HandData(hand_side="right")
        self.headset_pose = {
            "position": {"x": 0.0, "y": 0.0, "z": 0.0},
            "rotation": {"x": 0.0, "y": 0.0, "z": 0.0, "w": 1.0}
        }


    def _update_controller_data(self, controller: ControllerData, data: Dict):
        controller.position = data.get("position", controller.position)
        controller.rotation = data.get("rotation", controller.rotation)
        controller.thumbstick = data.get("thumbstick", controller.thumbstick)
        controller.index_trigger = data.get("index_trigger", controller.index_trigger)
        controller.hand_trigger = data.get("hand_trigger", controller.hand_trigger)

        buttons_list = data.get("buttons", [])
        controller.buttons = {btn["buttonName"]: btn["pressed"] for btn in buttons_list}

    def _update_hand_data(self, hand: HandData, data: Dict):
        hand.is_tracked = data.get("isTracked", hand.is_tracked)
        hand.confidence = data.get("confidence", hand.confidence)
        hand.joints = data.get("joints", hand.joints)

    def _update_headset_data(self, data: Dict):
        self.headset_pose["position"] = data.get("position", self.headset_pose["position"])
        self.headset_pose["rotation"] = data.get("rotation", self.headset_pose["rotation"])


    def start(self):
        self.running = True
        try:
            while self.running:
                data, addr = self.sock.recvfrom(65536)
                try:
                    packet = json.loads(data.decode('utf-8'))
                except json.JSONDecodeError as e:
                    print(f"[Warning] JSON decode error: {e}")
                    continue

                if self.print_data:
                    # print(f"Received packet from {addr}, timestamp: {packet.get('timestamp')}",)
                    pass

                if self.mode in ["controller", "all"]:
                    self._update_controller_data(self.left_controller, packet.get("leftController", {}))
                    self._update_controller_data(self.right_controller, packet.get("rightController", {}))

                if self.mode in ["hand", "all"]:
                    self._update_hand_data(self.left_hand, packet.get("leftHand", {}))
                    self._update_hand_data(self.right_hand, packet.get("rightHand", {}))

                if "headset" in packet:
                    self._update_headset_data(packet["headset"])


        except KeyboardInterrupt:
            print("\nShutting down.")
        finally:
            self.sock.close()

    def stop(self):
        self.running = False
        print("Receiver stopped.")

class QuestProcessor:
    def __init__(self, use_headset_frame=True):
        self.use_headset_frame = use_headset_frame
        self.L_pos_offset = np.array([0, 0, 0])
        self.R_pos_offset = np.array([0, 0, 0])

        self.L_ori_offset = np.array([0, 0, 0, 1])
        self.R_ori_offset = np.array([0, 0, 0, 1])

        self.pos_scale = 1.0

        self.headset_pos = np.array([0, 0, 0])
        self.headset_ori = np.array([0, 0, 0, 1])
        
        self._joint_names = [
            "XRHand_Palm", "XRHand_Wrist", 
            "XRHand_ThumbMetacarpal",  "XRHand_ThumbProximal",   "XRHand_ThumbDistal",        "XRHand_ThumbTip", 
            "XRHand_IndexMetacarpal",  "XRHand_IndexProximal",   "XRHand_IndexIntermediate",  "XRHand_IndexDistal",   "XRHand_IndexTip", 
            "XRHand_MiddleMetacarpal", "XRHand_MiddleProximal",  "XRHand_MiddleIntermediate", "XRHand_MiddleDistal",  "XRHand_MiddleTip",
            "XRHand_RingMetacarpal",   "XRHand_RingProximal",    "XRHand_RingIntermediate",   "XRHand_RingDistal",    "XRHand_RingTip", 
            "XRHand_LittleMetacarpal", "XRHand_LittleProximal",  "XRHand_LittleIntermediate", "XRHand_LittleDistal",  "XRHand_LittleTip"
        ]

    def set_use_headset_frame(self, is_use_headset_frame: bool):
        """ Set whether to use the headset frame or world frame """
        self.use_headset_frame = is_use_headset_frame

    def set_pos_scale(self, scale):
        """ Set the scale for position data """
        self.pos_scale = scale

    def set_offset(self, L_or_R, pos_or_ori, offset):
        if L_or_R == "L":
            if pos_or_ori == "pos":
                self.L_pos_offset = np.array(offset)
            elif pos_or_ori == "ori":
                self.L_ori_offset = np.array(offset)
        elif L_or_R == "R":
            if pos_or_ori == "pos":
                self.R_pos_offset = np.array(offset)
            elif pos_or_ori == "ori":
                self.R_ori_offset = np.array(offset)

    def remapping_quaternion(self, quat):
        """
        等价于下面这段欧拉角写法：
            roll,pitch,yaw = p.getEulerFromQuaternion(quat)
            new_quat = p.getQuaternionFromEuler([-roll, -yaw, -pitch])
        但完全不拆 Euler，纯四元数→矩阵→矩阵操作→四元数，避免万向锁问题。

        参数:
            quat: 原始四元数 [x, y, z, w]
        返回:
            转换后的四元数 [x, y, z, w]
        """
        # 1. 四元数 → 旋转矩阵 M （3×3）
        M = R.from_quat(quat).as_matrix()

        # 2. 矩阵取逆（正交矩阵的逆即转置）
        M_inv = M.T

        # 3. 构造置换矩阵 P：交换 Y、Z 轴
        P = np.array([[1,0,0],
                    [0,0,1],
                    [0,1,0]])

        # 4. 应用变换
        M_new = P @ M_inv @ P
        M_new = M_new.T  # rpy取反

        # 5. 矩阵 → 新四元数
        new_quat = R.from_matrix(M_new).as_quat()  # 仍然 [x, y, z, w] 格式

        return new_quat
    
    def remapping_position(self, position):
        """ Transform the position from right-handed to left-handed coordinate system """
        return np.array([position[0], position[2], position[1]])

    def is_controller_on(self, controller: ControllerData) -> bool:
        """The controller can be controlled by the user if the hand trigger"""
        return controller.hand_trigger
    
    def get_headset_position(self, headset_data: Dict) -> np.ndarray:
        """Get the position of the headset"""
        pos_raw = np.array([headset_data["position"]["x"], headset_data["position"]["y"], headset_data["position"]["z"]])
        pos = self.remapping_position(pos_raw)
        # apply scale
        pos_scaled = pos * self.pos_scale
        
        self.headset_pos = pos_scaled

        return pos_scaled
    
    def get_headset_orientation(self, headset_data: Dict) -> np.ndarray:
        """Get the orientation of the headset"""
        quat_raw = np.array([headset_data["rotation"]["x"], headset_data["rotation"]["y"], headset_data["rotation"]["z"], headset_data["rotation"]["w"]])
        quat = self.remapping_quaternion(quat_raw)

        self.headset_ori = quat

        return quat

    def get_hand_palm_position(self, hand: HandData) -> np.ndarray:
        """Get the palm position of the hand"""
        if not hand.is_tracked or not hand.joints:
            return None
        
        # Assuming the palm is the first joint in the list
        palm_joint_raw = hand.joints[0]["position"]

        pos_raw = np.array([palm_joint_raw["x"], palm_joint_raw["y"], palm_joint_raw["z"]])
        pos = np.array([pos_raw[2], -pos_raw[0], pos_raw[1]])  # remap to franka coordinate system

        # apply scale
        pos_scaled = pos * self.pos_scale

        # use headset frame
        if self.use_headset_frame:
            pos_scaled = pos_scaled - self.headset_pos
            pos_scaled = R.from_quat(self.headset_ori).inv().apply(pos_scaled)

        # apply offset
        if hand.hand_side == "left":
            pos_processed = pos_scaled + self.L_pos_offset
        elif hand.hand_side == "right":
            pos_processed = pos_scaled + self.R_pos_offset

        return pos_processed

    def get_hand_palm_orientation(self, hand: HandData, is_raw_data: bool = False) -> np.ndarray:
        "Get the palm orientation of the hand"
        if not hand.is_tracked or not hand.joints:
            return None
        
        quat_raw = hand.joints[0]["rotation"]
        quat = np.array([quat_raw["x"], quat_raw["y"], quat_raw["z"], quat_raw["w"]])
        quat = self.remapping_quaternion(quat)

        if is_raw_data:
            return quat

        # use headset frame
        if self.use_headset_frame:
            quat = R.from_quat(self.headset_ori).inv() * R.from_quat(quat)
            quat = quat.as_quat()

        if hand.hand_side == "left":
            quat_processed = R.from_quat(quat) * R.from_quat(self.L_ori_offset).inv()
        elif hand.hand_side == "right":
            quat_processed = R.from_quat(quat) * R.from_quat(self.R_ori_offset).inv()
        quat_processed = quat_processed.as_quat()
        
        return quat_processed

    def get_hand_raw_data(self, hand: HandData) -> Tuple[np.ndarray, np.ndarray]:
        positions = np.zeros((len(self._joint_names), 3))
        orientations = np.zeros((len(self._joint_names), 4))  # Quaternion x,y,z,w

        if not hand.is_tracked or not hand.joints:
            return None, None

        # Fill in the positions and orientations arrays
        for i, _ in enumerate(self._joint_names):
            if i < len(hand.joints):
                joint = hand.joints[i]
                positions[i] = [joint["position"]["x"], joint["position"]["y"], joint["position"]["z"]]
                orientations[i] = [joint["rotation"]["x"], joint["rotation"]["y"], joint["rotation"]["z"], joint["rotation"]["w"]]

        return positions, orientations

    def get_orientation(self, controller: ControllerData, is_raw_data = False) -> np.ndarray:
        """Get the orientation of the controller
        Args:
            controller: The controller data
            is_raw_data: Whether to return the raw data or the processed data"""
        quat_raw = controller.get_controller_rotation()
        quat = self.remapping_quaternion(quat_raw)

        if is_raw_data:
            return quat
        
        # rotate the quaternion to the headset frame
        if self.use_headset_frame:
            # Rotation object
            r_hmd  = R.from_quat(self.headset_ori)
            r_ctrl = R.from_quat(quat)

            r_rel = r_hmd.inv() * r_ctrl
            quat = r_rel.as_quat()

        # apply offset
        if controller.hand_side == "left":
            quat_processed = R.from_quat(quat) * R.from_quat(self.L_ori_offset).inv()
        elif controller.hand_side == "right":
            quat_processed = R.from_quat(quat) * R.from_quat(self.R_ori_offset).inv()
        quat_processed = quat_processed.as_quat()

        return quat_processed
    
    def get_position(self, controller: ControllerData) -> np.ndarray:
        """Get the position of the controller"""
        pos_raw = controller.get_controller_position()
        pos = self.remapping_position(pos_raw)

        # apply scale
        pos_scaled = pos * self.pos_scale

        # use headset frame
        if self.use_headset_frame:
            pos_scaled = pos_scaled - self.headset_pos
            pos_scaled = R.from_quat(self.headset_ori).inv().apply(pos_scaled)

        # apply offset
        if controller.hand_side == "left":
            pos_processed = pos_scaled + self.L_pos_offset
        elif controller.hand_side == "right":
            pos_processed = pos_scaled + self.R_pos_offset

        return pos_processed
    
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Receive and print controller or hand tracking data from UDP")
    parser.add_argument('--mode', choices=['controller', 'hand', 'all'], default='all',
                        help="Choose to print controller data, hand data, or both")
    parser.add_argument('--no-print', action='store_true', help="Disable printing of received data")
    args = parser.parse_args()

    receiver = QuestReceiver(mode=args.mode, print_data=not args.no_print)

    receiver_thread = threading.Thread(target=receiver.start)
    receiver_thread.start()

    try:
        while True:
            cmd = input("Type 'stop' to terminate: ").strip().lower()
            if cmd == "stop":
                receiver.stop()
                break
    except KeyboardInterrupt:
        receiver.stop()
    finally:
        receiver_thread.join()