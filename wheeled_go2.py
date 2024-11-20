import numpy as np
import mujoco as mj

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
        self.wheel_radius = Go2_Conf.wheel_radius
        self.wheel_idx = Go2_Conf.wheel_idx # 轮关节
        self.knee_idx  = Go2_Conf.knee_idx  # 膝关节
        self.thigh_idx = Go2_Conf.thigh_idx # 髋关节
        self.hip_idx   = Go2_Conf.hip_idx   # 胯关节
        self.Front_link_idx = Go2_Conf.Front_link_idx
        self.default_joint_pos = Go2_Conf.default_joint_pos

    def reset(self):
        if self.env_type=='mujoco':
            # reset qpos for floating base
            self.mj_data.qpos[0:3] = Go2_Conf.base_pos
            self.mj_data.qpos[3:7] = Go2_Conf.base_quat
            self.mj_data.qpos[7:]  = Go2_Conf.default_joint_pos
            mj.mj_step(self.model, self.mj_data)