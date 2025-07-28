import numpy as np
import sys
import os
import time
import threading
import select

# Add the current directory to Python path to import dynamixel_client
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, current_dir)

from dynamixel_client import *

class TrackSightController:
    LEFT_FINGER_MOTOR_ID = 2
    RIGHT_FINGER_MOTOR_ID = 3
    POSITION_MODE = 4  # 4 for Extension Position Control
    VELOCITY_MODE = 1  # 1 for Velocity Control
    MAX_VELOCITY = 90.0  # Maximum velocity in angles per second
    
    DEFAULT_CONFIG = {
        'BAUDRATE': 3000000,
        'PORT_NUM': '/dev/ttyUSB0',
        'KP': 600,
        'KI': 0,
        'KD': 200,
        'CURR_LIM': 350,
        'DRIVE_MODE': VELOCITY_MODE  # Default to position mode
    }
    
    def __init__(self, config = DEFAULT_CONFIG):
        self.config = config
        self.motors = [self.LEFT_FINGER_MOTOR_ID, self.RIGHT_FINGER_MOTOR_ID]
        
        # init Dynamixel client
        try:
            self.dxl_client = DynamixelClient(self.motors, self.config['PORT_NUM'], self.config['BAUDRATE'])
            self.dxl_client.connect()
            print(f"Successfully connected to port: {self.config['PORT_NUM']}")
        except Exception as e:
            print(f"Failed to connect to port {self.config['PORT_NUM']}: {e}")
            raise
        
        # Set motor parameters
        self.dxl_client.sync_write(self.motors, np.ones(len(self.motors))*self.config['DRIVE_MODE'], 11, 1)
        self.dxl_client.set_torque_enabled(self.motors, True)
        self.dxl_client.sync_write(self.motors, np.ones(len(self.motors)) * self.config['KP'], 84, 2) # Pgain stiffness
        self.dxl_client.sync_write(self.motors, np.ones(len(self.motors)) * self.config['KI'], 82, 2) # Igain
        self.dxl_client.sync_write(self.motors, np.ones(len(self.motors)) * self.config['KD'], 80, 2) # Dgain damping
        #Max at current (in unit 1ma) so don't overheat and grip too hard #500 normal or #350 for lite
        self.dxl_client.sync_write(self.motors, np.ones(len(self.motors)) * self.config['CURR_LIM'], 102, 2)
        # Initialize current position
        self.curr_pos = self.dxl_client.read_pos()
        self.dxl_client.write_desired_pos(self.motors, self.curr_pos)
        
    def read_pos(self):
        return self.dxl_client.read_pos()

    def read_vel(self):
        return self.dxl_client.read_vel()

    def read_cur(self):
        return self.dxl_client.read_cur()

    def set_pos(self, target_pos: np.ndarray):
        """Set the target position for the motors.
        Args:
            target_pos (np.ndarray): The target position for each motor, unit: angle in degrees.
        """
        if len(target_pos) != len(self.motors):
            raise ValueError(f"Target position must have {len(self.motors)} elements.")
        # Convert from angle in degrees to radians
        target_pos = np.radians(target_pos)  
        self.dxl_client.write_desired_pos(self.motors, target_pos)
        
    def set_vel(self, target_vel: np.ndarray):
        """Set the target velocity for the motors.
        Args:
            target_vel (np.ndarray): The target velocity for each motor, unit: angle in degrees per second.
        """
        if len(target_vel) != len(self.motors):
            raise ValueError(f"Target velocity must have {len(self.motors)} elements.")
        # Convert from angle in degrees to radians
        target_vel = np.radians(target_vel)
        self.dxl_client.write_desired_vel(self.motors, target_vel)
        
    def control_gripper(self, gripper_ctrl: np.ndarray):
        x, y = gripper_ctrl
        if abs(x) > abs(y):
            # Rolling clockwise or counterclockwise
            speed = x * self.MAX_VELOCITY
            self.set_vel(np.array([speed, speed]))
        else:
            # Rolling up or down
            speed = - y * self.MAX_VELOCITY
            self.set_vel(np.array([-speed, speed]))


def get_key():
    """Get a single key press from the terminal using a more compatible method."""
    print("Press a key (WASD to control, Q to quit): ", end='', flush=True)
    
    # Check if input is available
    if select.select([sys.stdin], [], [], 0.1)[0]:
        key = sys.stdin.read(1)
        return key
    return ''


def main():
    """Main function to test gripper control with WASD keys."""
    print("TrackSight Controller Test")
    print("Controls:")
    print("  W - Move up")
    print("  A - Move left") 
    print("  S - Move down")
    print("  D - Move right")
    print("  Q - Quit")
    print("\nStarting controller...")
    
    try:
        # Create controller instance
        controller = TrackSightController()
        
        print("Controller initialized successfully!")
        print("Enter commands and press Enter:")
        
        while True:
            key = input("Command (w/a/s/d/q): ").lower().strip()
            
            if not key:
                continue
                
            if key == 'q':
                print("\nQuitting...")
                break
            elif key == 'w':
                # Move up (positive y)
                print("Moving up")
                controller.control_gripper(np.array([0.0, 1.0]))
            elif key == 's':
                # Move down (negative y)
                print("Moving down")
                controller.control_gripper(np.array([0.0, -1.0]))
            elif key == 'a':
                # Move left (negative x)
                print("Moving left")
                controller.control_gripper(np.array([-1.0, 0.0]))
            elif key == 'd':
                # Move right (positive x)
                print("Moving right")
                controller.control_gripper(np.array([1.0, 0.0]))
            elif key == 'stop' or key == ' ':
                # Stop motors
                print("Stopping motors")
                controller.control_gripper(np.array([0.0, 0.0]))
            else:
                print(f"Unknown command: {key}")
                print("Use w/a/s/d to move, 'stop' to stop motors, q to quit")
            
            # Small delay to prevent excessive commands
            time.sleep(0.1)
            
    except KeyboardInterrupt:
        print("\nInterrupted by user")
    except Exception as e:
        print(f"Error: {e}")
    finally:
        print("Test completed")


if __name__ == "__main__":
    main()
            
