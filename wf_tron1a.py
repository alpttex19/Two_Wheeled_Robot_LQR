import numpy as np
import mujoco as mj

from config.wf_tron1a_conf import Wf_Tron1a_Conf


class Wf_Tron1a:
    def __init__(self, env_type) -> None:
        assert env_type in ["real", "mujoco"]
        self.env_type = env_type
        self.config = Wf_Tron1a_Conf()
        self.robot_model = self.config.robot_model
        self.base_body_name = self.config.base_body_name
        self.R_wheel_name = self.config.wheel_name
        xml_path = self.config.xml_path
        self.model = mj.MjModel.from_xml_path(xml_path)
        self.mj_data = mj.MjData(self.model)
        self._init_buffers()

    def _init_buffers(self):
        self.desired_body_height = 0.6
        self.r = self.config.r
        self.wheel_idx = self.config.wheel_idx  # 轮子
        self.knee_idx = self.config.knee_idx  # 膝关节
        self.thigh_idx = self.config.thigh_idx  # 髋关节
        self.hip_idx = self.config.hip_idx  # 胯关节
        self.Front_link_idx = self.config.Front_link_idx
        self.default_joint_pos = self.config.default_joint_pos
        self.base_quat = np.array([1, 0, 0, 0])

        self.dof_pos = np.zeros(8)
        self.dof_vel = np.zeros(8)

    def reset(self):
        if self.env_type == "mujoco":
            # reset qpos for floating base
            self.mj_data.qpos[0:3] = self.config.base_pos
            self.mj_data.qpos[3:7] = self.config.base_quat
            self.mj_data.qpos[7:] = self.config.default_joint_pos
            for _ in range(80):
                self.mj_data.qpos[0:3] = self.config.base_pos
                self.mj_data.qpos[3:7] = self.config.base_quat
                self.mj_data.qpos[7:] = self.config.default_joint_pos
                mj.mj_forward(self.model, self.mj_data)
                self.viewer.sync()
            self.unpack_raw_state()

    def unpack_raw_state(self):
        if self.env_type == "mujoco":
            self.dof_pos = self.mj_data.qpos.astype(np.float32)[
                [i + 7 for i in range(8)]
            ]
            self.dof_vel = self.mj_data.qvel.astype(np.float32)[
                [i + 6 for i in range(8)]
            ]
            imu_quat_wxyz = self.mj_data.sensor("quat").data.astype(
                np.double
            )  # w, x, y, z
            self.base_quat = np.roll(imu_quat_wxyz, -1)

    def derive_state(self):
        pass

    def check_termination(self):
        pass
