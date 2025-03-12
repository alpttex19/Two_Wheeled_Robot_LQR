import numpy as np
import mujoco as mj

from config.wf_tron1a_conf import Wf_Tron1a_Conf

wf_tron1a_conf = Wf_Tron1a_Conf()


class Wf_Tron1a:
    def __init__(self, env_type) -> None:
        assert env_type in ["real", "mujoco"]
        self.env_type = env_type
        self.robot_model = wf_tron1a_conf.robot_model
        self.base_body_name = wf_tron1a_conf.base_body_name
        self.R_wheel_name = wf_tron1a_conf.wheel_name
        xml_path = wf_tron1a_conf.xml_path
        self.model = mj.MjModel.from_xml_path(xml_path)
        self.mj_data = mj.MjData(self.model)
        self._init_buffers()

    def _init_buffers(self):
        self.desired_body_height = 0.6
        self.r = wf_tron1a_conf.r
        self.wheel_idx = wf_tron1a_conf.wheel_idx  # 轮子
        self.knee_idx = wf_tron1a_conf.knee_idx  # 膝关节
        self.thigh_idx = wf_tron1a_conf.thigh_idx  # 髋关节
        self.hip_idx = wf_tron1a_conf.hip_idx  # 胯关节
        self.Front_link_idx = wf_tron1a_conf.Front_link_idx
        self.default_joint_pos = wf_tron1a_conf.default_joint_pos
        self.base_quat = np.array([1, 0, 0, 0])

        self.dof_pos = np.zeros(8)
        self.dof_vel = np.zeros(8)

    def reset(self):
        if self.env_type == "mujoco":
            # reset qpos for floating base
            self.mj_data.qpos[0:3] = wf_tron1a_conf.base_pos
            self.mj_data.qpos[3:7] = wf_tron1a_conf.base_quat
            self.mj_data.qpos[7:] = wf_tron1a_conf.default_joint_pos
            for _ in range(80):
                self.mj_data.qpos[0:3] = wf_tron1a_conf.base_pos
                self.mj_data.qpos[3:7] = wf_tron1a_conf.base_quat
                self.mj_data.qpos[7:] = wf_tron1a_conf.default_joint_pos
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
