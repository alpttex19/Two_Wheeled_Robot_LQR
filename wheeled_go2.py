import numpy as np
import mujoco as mj
from utils.state_estimator import RobotStateEstimator

from config.go2_conf import Go2_Conf

class Wheeled_Go2:
    def __init__(self, env_type) -> None:
        assert env_type in ['real', 'mujoco']
        self.env_type = env_type
        self.robot_model = 'go2w'
        xml_path = "./resources/go2w/flat.xml"
        self.base_body_name = "base_link"
        self.R_wheel_name = ["RR_wheel_link", "RL_wheel_link"]
        self.model = mj.MjModel.from_xml_path(xml_path)
        self.mj_data = mj.MjData(self.model)
        self._init_buffers()

    def _init_buffers(self):
        self.desired_body_height = 0.35
        self.wheel_radius = Go2_Conf.wheel_radius
        self.wheel_idx = Go2_Conf.wheel_idx # 轮关节
        self.knee_idx  = Go2_Conf.knee_idx  # 膝关节
        self.thigh_idx = Go2_Conf.thigh_idx # 髋关节
        self.hip_idx   = Go2_Conf.hip_idx   # 胯关节
        self.Front_link_idx = Go2_Conf.Front_link_idx
        self.default_joint_pos = Go2_Conf.default_joint_pos
        self.base_quat = np.zeros(shape=(4,), dtype=np.float32)

        self.state_estimator = RobotStateEstimator(self, use_external_contact_estimator=False)

    def reset(self):
        if self.env_type=='mujoco':
            # reset qpos for floating base
            self.mj_data.qpos[0:3] = Go2_Conf.base_pos
            self.mj_data.qpos[3:7] = Go2_Conf.base_quat
            self.mj_data.qpos[7:]  = Go2_Conf.default_joint_pos
            for _ in range(80):
                self.step_low_level({'pos': self.default_joint_pos,
                                    'kp': np.zeros(shape=16, dtype=np.float32) + 100.0,
                                    'vel': np.zeros(shape=16, dtype=np.float32),
                                    'kd': np.zeros(shape=16, dtype=np.float32) + 1.0,
                                    'tor': np.zeros(shape=16, dtype=np.float32)})
        
        self.state_estimator.reset()

    def unpack_raw_state(self):
        if self.env_type=='mujoco':
            self.dof_pos = self.mj_data.qpos.astype(np.float32)[[i + 7 for i in range(16)]]
            self.dof_vel = self.mj_data.qvel.astype(np.float32)[[i + 6 for i in range(16)]]
            imu_quat_wxyz = self.mj_data.sensor("imu_quat").data.astype(np.double)  # w, x, y, z
            self.base_quat = np.roll(imu_quat_wxyz, -1)