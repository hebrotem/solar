import numpy as np
from deoxys.track_sight_tutils.dynamixel_client import *
import time
import logging

logger = logging.getLogger(__name__)



class TrackSightGripper:
    # 电机ID宏定义
    RIGHT_ROTATION = 0  # 右边旋转
    RIGHT_TRACK = 1     # 右边履带
    LEFT_ROTATION = 2   # 左边旋转
    LEFT_TRACK = 3      # 左边履带
    
    # 预设的motor配置
    MOTOR_CONFIGS = {
        'four_motors': [0, 1, 2, 3],  # 四个motor
        'two_motors': [1, 3],         # 两个motor：右边履带和左边履带
    }
    
    # 默认配置常量
    DEFAULT_CONFIG = {
        'kP': 600,
        'kI': 0,
        'kD': 200,
        'curr_lim': 350,
        'drive_mode': 4, # Extension Position Control
    }
    
    # 电机角度限制配置 (motor_id: (min_angle, max_angle))
    ANGLE_LIMITS = {
        RIGHT_ROTATION: (-90.0, 90.0),  
        RIGHT_TRACK: (None, None),     
        LEFT_ROTATION: (-90.0, 90.0),    
        LEFT_TRACK: (None, None),      
    }
    
    def __init__(self, port='COM8', baudrate=3000000, motors=None, config=None, motor_mode='four_motors'):
        """
        初始化TrackSightGripper
        Args:
            port (str): 串口端口
            baudrate (int): 波特率
            motors (list): 自定义电机ID列表，如果提供则忽略motor_mode
            config (dict): 自定义配置参数
            motor_mode (str): 电机模式，'four_motors'或'two_motors'
        """
        # 合并配置
        self.config = {**self.DEFAULT_CONFIG, **(config or {})}
        
        # 确定使用的电机
        if motors is not None:
            self.motors = motors
            self.motor_mode = 'custom'
        elif motor_mode in self.MOTOR_CONFIGS:
            self.motors = self.MOTOR_CONFIGS[motor_mode].copy()
            self.motor_mode = motor_mode
        else:
            raise ValueError(f"Invalid motor_mode: {motor_mode}. Must be one of {list(self.MOTOR_CONFIGS.keys())}")
        
        logger.info(f"Initializing gripper with motor mode: {self.motor_mode}, motors: {self.motors}")
        
        self.curr_pos = np.zeros(len(self.motors))
        self.curr_speed = np.zeros(len(self.motors))
        
        # 初始化目标角度数组，用于跟踪每个电机的目标位置
        self.target_angles = [0.0] * len(self.motors)
        
        self._initialize_connection(port, baudrate)
        self._configure_motors()
        self.move_all_motors(self.target_angles)
        
    def _initialize_connection(self, port, baudrate):
        """初始化Dynamixel连接"""
        try:
            self.dxl_client = DynamixelClient(self.motors, port, baudrate)
            self.dxl_client.connect()
            logger.info(f"Successfully connected to Dynamixel on {port}")
        except Exception as e:
            logger.error(f"Failed to connect to Dynamixel client on {port}: {e}")
            raise
            
    def _configure_motors(self):
        """配置电机参数"""
        try:
            # 禁用扭矩
            self.dxl_client.set_torque_enabled(self.motors, False)
            
            # 设置驱动模式
            self.dxl_client.sync_write(
                self.motors, 
                np.ones(len(self.motors)) * self.config['drive_mode'], 
                11, 1
            )
            
            # 启用扭矩
            self.dxl_client.set_torque_enabled(self.motors, True)
            
            # 配置PID参数
            self._set_pid_gains()
            
            # 设置电流限制
            self.dxl_client.sync_write(
                self.motors, 
                np.ones(len(self.motors)) * self.config['curr_lim'], 
                102, 2
            )
            
            logger.info("Motor configuration completed successfully")
            
        except Exception as e:
            logger.error(f"Failed to configure motors: {e}")
            raise
            
    def _set_pid_gains(self):
        """设置PID增益参数"""
        # P增益
        self.dxl_client.sync_write(
            self.motors, 
            np.ones(len(self.motors)) * self.config['kP'], 
            84, 2
        )
        
        # I增益
        self.dxl_client.sync_write(
            self.motors, 
            np.ones(len(self.motors)) * self.config['kI'], 
            82, 2
        )
        
        # D增益
        self.dxl_client.sync_write(
            self.motors, 
            np.ones(len(self.motors)) * self.config['kD'], 
            80, 2
        )

    def _check_angle_limits(self, motor_id, angle):
        """
        检查电机角度是否在限制范围内
        Args:
            motor_id (int): 电机ID
            angle (float): 目标角度（度）
        Returns:
            tuple: (is_valid, clamped_angle)
        """
        if motor_id not in self.ANGLE_LIMITS:
            # 如果没有配置限制，则允许任何角度
            return True, angle
            
        min_angle, max_angle = self.ANGLE_LIMITS[motor_id]
        
        # 如果没有限制（None），则允许任何角度
        if min_angle is None and max_angle is None:
            return True, angle
            
        # 检查角度是否在范围内
        if min_angle is not None and angle < min_angle:
            logger.warning(f"Motor {motor_id} angle {angle}° is below minimum {min_angle}°, clamping to {min_angle}°")
            return False, min_angle
            
        if max_angle is not None and angle > max_angle:
            logger.warning(f"Motor {motor_id} angle {angle}° is above maximum {max_angle}°, clamping to {max_angle}°")
            return False, max_angle
            
        return True, angle

    def is_motor_available(self, motor_id):
        """
        检查指定的电机是否在当前配置中可用
        Args:
            motor_id (int): 电机ID
        Returns:
            bool: 如果电机可用返回True，否则返回False
        """
        return motor_id in self.motors
    
    def get_available_motors(self):
        """
        获取当前可用的电机列表
        Returns:
            list: 可用的电机ID列表
        """
        return self.motors.copy()
    
    def get_motor_mode(self):
        """
        获取当前的电机模式
        Returns:
            str: 当前的电机模式
        """
        return self.motor_mode

    def read_pos(self):
        """读取当前位置"""
        try:
            return self.dxl_client.read_pos()
        except Exception as e:
            logger.error(f"Failed to read position: {e}")
            return None
            
    def read_vel(self):
        """读取当前速度"""
        try:
            return self.dxl_client.read_vel()
        except Exception as e:
            logger.error(f"Failed to read velocity: {e}")
            return None
            
    def read_cur(self):
        """读取当前电流"""
        try:
            return self.dxl_client.read_cur()
        except Exception as e:
            logger.error(f"Failed to read current: {e}")
            return None
    
    def move_to_angles(self, motor_ids, angles_deg):
        """
        移动指定电机到指定角度
        Args:
            motor_ids (int or list): 电机ID或ID列表
            angles_deg (float or list): 目标角度（度）或角度列表
        Returns:
            bool: 成功返回True，失败返回False
        """
        # 参数标准化
        if isinstance(motor_ids, int):
            motor_ids = [motor_ids]
        if isinstance(angles_deg, (int, float)):
            angles_deg = [angles_deg]
            
        if len(motor_ids) != len(angles_deg):
            logger.error(f"Motor IDs count ({len(motor_ids)}) must match angles count ({len(angles_deg)})")
            return False
        
        # 验证电机ID并过滤不可用的电机
        valid_motor_ids = []
        valid_angles = []
        
        for motor_id, angle in zip(motor_ids, angles_deg):
            if not self.is_motor_available(motor_id):
                logger.warning(f"Motor ID {motor_id} not available in current configuration (available: {self.motors}). Skipping.")
                continue
            valid_motor_ids.append(motor_id)
            valid_angles.append(angle)
        
        if not valid_motor_ids:
            logger.error("No valid motors to move")
            return False
        
        try:
            # 角度范围检查和限制
            clamped_angles = []
            for motor_id, angle in zip(valid_motor_ids, valid_angles):
                is_valid, clamped_angle = self._check_angle_limits(motor_id, angle)
                clamped_angles.append(clamped_angle)
                if not is_valid:
                    logger.info(f"Motor {motor_id} angle clamped from {angle}° to {clamped_angle}°")
            
            # 更新内部目标角度记录
            for motor_id, angle in zip(valid_motor_ids, clamped_angles):
                motor_index = self.motors.index(motor_id)
                self.target_angles[motor_index] = angle
            
            # 转换为弧度
            tar_pos = np.array([float(x) / 180 * np.pi for x in clamped_angles])
            
            # 发送指令到指定电机
            self.dxl_client.write_desired_pos(valid_motor_ids, tar_pos)
            
            logger.debug(f"Moving motors {valid_motor_ids} to angles: {clamped_angles}° (radians: {tar_pos})")
            return True
            
        except Exception as e:
            logger.error(f"Failed to move motors {valid_motor_ids} to angles {valid_angles}: {e}")
            return False
    
    def move_single_motor(self, motor_id, angle_deg):
        """
        移动单个电机到指定角度（便捷方法）
        Args:
            motor_id (int): 电机ID (RIGHT_ROTATION=0, RIGHT_TRACK=1, LEFT_ROTATION=2, LEFT_TRACK=3)
            angle_deg (float): 目标角度（度）
        Returns:
            bool: 成功返回True，失败返回False
        """
        return self.move_to_angles(motor_id, angle_deg)
    
    def move_tracks(self, left_angle=None, right_angle=None):
        """
        专门控制履带电机的便捷方法
        Args:
            left_angle (float, optional): 左履带角度（度）
            right_angle (float, optional): 右履带角度（度）
        Returns:
            bool: 成功返回True，失败返回False
        """
        motor_ids = []
        angles = []
        
        if left_angle is not None and self.is_motor_available(self.LEFT_TRACK):
            motor_ids.append(self.LEFT_TRACK)
            angles.append(left_angle)
        elif left_angle is not None:
            logger.warning("Left track motor not available in current configuration")
            
        if right_angle is not None and self.is_motor_available(self.RIGHT_TRACK):
            motor_ids.append(self.RIGHT_TRACK)
            angles.append(right_angle)
        elif right_angle is not None:
            logger.warning("Right track motor not available in current configuration")
        
        if not motor_ids:
            logger.warning("No track motors to move")
            return False
            
        return self.move_to_angles(motor_ids, angles)
    
    def move_rotations(self, left_angle=None, right_angle=None):
        """
        专门控制旋转电机的便捷方法（仅在four_motors模式下可用）
        Args:
            left_angle (float, optional): 左旋转角度（度）
            right_angle (float, optional): 右旋转角度（度）
        Returns:
            bool: 成功返回True，失败返回False
        """
        motor_ids = []
        angles = []
        
        if left_angle is not None and self.is_motor_available(self.LEFT_ROTATION):
            motor_ids.append(self.LEFT_ROTATION)
            angles.append(left_angle)
        elif left_angle is not None:
            logger.warning("Left rotation motor not available in current configuration")
            
        if right_angle is not None and self.is_motor_available(self.RIGHT_ROTATION):
            motor_ids.append(self.RIGHT_ROTATION)
            angles.append(right_angle)
        elif right_angle is not None:
            logger.warning("Right rotation motor not available in current configuration")
        
        if not motor_ids:
            logger.warning("No rotation motors to move")
            return False
            
        return self.move_to_angles(motor_ids, angles)
    
    def move_all_motors(self, angles_deg):
        """
        移动所有电机到指定角度（保持原有接口兼容性）
        Args:
            angles_deg (list or np.ndarray): 目标角度（度）
        Returns:
            bool: 成功返回True，失败返回False
        """
        if len(angles_deg) != len(self.motors):
            logger.error(f"Please input {len(self.motors)} angles, got {len(angles_deg)}")
            return False
        
        return self.move_to_angles(self.motors, angles_deg)
    
    def get_target_angles(self):
        """
        获取当前目标角度
        Returns:
            list: 目标角度列表
        """
        return self.target_angles.copy()
            
    def get_motor_status(self):
        """获取电机状态信息"""
        return {
            'positions': self.read_pos(),
            'velocities': self.read_vel(),
            'currents': self.read_cur(),
            'motor_count': len(self.motors),
            'motor_ids': self.motors
        }
        
    def disconnect(self):
        """断开连接"""
        try:
            if hasattr(self, 'dxl_client'):
                self.dxl_client.disconnect()
                logger.info("Dynamixel client disconnected")
        except Exception as e:
            logger.error(f"Error during disconnect: {e}")