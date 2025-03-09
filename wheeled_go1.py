import numpy as np
import mujoco as mj
import socket, struct, time, threading, os

from config.go1_conf import Go1_Conf
from utils.state_estimator import RobotStateEstimator

try:
    import go1_interface
except ImportError:
    print("go1_interface is not available, please check the connection")
    pass
from utils.isaacgym_utils import (
    quat_to_rpy,
    quat_rotate,
    quat_to_rot_mat,
    quat_from_rpy,
)

sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
over = False


class Wheeled_Go1:
    def __init__(self, env_type) -> None:
        assert env_type in ["real", "mujoco"]
        self.env_type = env_type
        self.robot_model = "go1w"
        xml_path = "./resources/wheeled_go1_mjcf/xml/wheeled_go1.xml"
        self.base_body_name = "trunk"
        self.R_wheel_name = ["RR_wheel", "RL_wheel"]
        self.use_vicon = False

        self.model = mj.MjModel.from_xml_path(xml_path)
        self.mj_data = mj.MjData(self.model)
        self.model_for_cmpt = mj.MjModel.from_xml_path(filename=xml_path, assets=None)
        self.mj_data_for_cmpt = mj.MjData(self.model_for_cmpt)
        self._init_buffers()

        self.go1_raw_state = go1_interface.LowState()
        if self.env_type == "real":
            self.go1_interface = go1_interface.RobotInterface(0xFF)
            if self.use_vicon:
                from utils.vicon import Vicon

                self.vicon = Vicon()
                self.vicon.reset()  # reset时请保持机器狗背部水平地标准趴姿在地上
        self.state_estimator = RobotStateEstimator(
            self, use_external_contact_estimator=False
        )

    def _init_buffers(self):
        self.desired_body_height = 0.59
        self.control_timestep = 0.002
        self.last_reset_time = 0.0
        self.l1 = Go1_Conf.l1
        self.l2 = 0.213  # thigh link length
        self.l3 = 0.213  # calf link length
        self.d1 = 0.045  # toe-wheel eccentricity along calf
        self.d2 = 0.02  # toe-wheel eccentricity perpendicular to calf
        self.r = Go1_Conf.r
        self.wheel_idx = Go1_Conf.wheel_idx  # 轮关节
        self.knee_idx = Go1_Conf.knee_idx  # 膝关节
        self.thigh_idx = Go1_Conf.thigh_idx  # 髋关节
        self.hip_idx = Go1_Conf.hip_idx  # 胯关节
        self.Front_link_idx = Go1_Conf.Front_link_idx
        self.default_joint_pos = Go1_Conf.default_joint_pos

        self.base_quat = np.zeros(shape=(4,), dtype=np.float32)
        self.base_rpy = np.zeros(shape=(3,), dtype=np.float32)
        self.dof_pos = np.zeros(shape=(16,), dtype=np.float32)
        self.dof_vel = np.zeros(shape=(16,), dtype=np.float32)
        self.wheel_dof_vel = np.zeros(shape=(4,), dtype=np.float32)  # 前为正方向

        self.base_rot_mat = np.zeros(shape=(3, 3), dtype=np.float32)
        self.base_rot_mat_t = np.zeros(shape=(3, 3), dtype=np.float32)
        self.base_rot_mat_only_yaw = np.zeros(shape=(3, 3), dtype=np.float32)

        self.foot_pos_base_frame = np.zeros(shape=(4, 3), dtype=np.float32)
        self.foot_contact_state = np.zeros(shape=(4,), dtype=np.bool_)
        self.foot_contact_state[0:2] = False
        self.foot_contact_state[2:4] = True

        self.jacobian = np.zeros(shape=(12, 12), dtype=np.float32)

        self.base_pos = np.zeros(shape=(3,), dtype=np.float32)
        self.base_lin_vel = np.zeros(shape=(3,), dtype=np.float32)
        self.base_ang_vel = np.zeros(shape=(3,), dtype=np.float32)
        self.base_ang_acc = np.zeros(shape=(3,), dtype=np.float32)

        self.hip_pos_base_frame = Go1_Conf.hip_pos_base_frame
        self.dof_init_pos = Go1_Conf.default_joint_pos
        self.leg_idx = Go1_Conf.leg_idx

    def reset(self):
        if self.env_type == "real":
            # 路由表配置
            self.set_routing_table()

            # 轮子电机速度接收线程
            wheel_listener = threading.Thread(target=self.receive_wheel_motor_vel)
            wheel_listener.daemon = True
            wheel_listener.start()

            # send zero command to ensure the connection
            for _ in range(100):
                self.send_leg_motor_command(ctrl=None, do_nothing=True)
                self.go1_raw_state = self.go1_interface.receive_observation()
                time.sleep(0.001)

            # stand up
            current_leg_dof_pos = np.array(
                [motor.q for motor in self.go1_raw_state.motorState[0:12]],
                dtype=np.float32,
            )
            assert (
                np.sum(np.abs(current_leg_dof_pos)) > 1.0
            ), "check the connection, then try again"
            start_time = time.time()
            while True:
                t = time.time() - start_time
                r = min(t, 1)
                desired_leg_dof_pos = (
                    r * self.dof_init_pos + (1 - r) * current_leg_dof_pos
                )
                self.send_leg_motor_command(
                    pos=desired_leg_dof_pos,
                    vel=np.zeros_like(desired_leg_dof_pos),
                    tor=np.zeros_like(desired_leg_dof_pos),
                    kp=np.ones_like(desired_leg_dof_pos) * 100.0,
                    kd=np.ones_like(desired_leg_dof_pos) * 1.0,
                )
                self.send_wheel_motor_command()
                self.unpack_raw_state()
                self.derive_state()
                # 在state_estimator.reset之前, 别调用state_estimator.update, 否则可能出现估计错误
                self.check_termination()
                time.sleep(0.001)
                if t >= 6.0:
                    break
                self.last_reset_time = time.time()
        elif self.env_type == "mujoco":
            self.mj_data.qpos[0:3] = Go1_Conf.base_pos
            self.mj_data.qpos[3:7] = Go1_Conf.base_quat
            self.mj_data.qpos[[i + 7 for i in range(16)]] = self.dof_init_pos
            self.mj_data.qvel[:] = 0.0
            for _ in range(10):
                self.step_low_level(
                    {
                        "pos": self.dof_init_pos,
                        "kp": np.zeros(shape=(16,), dtype=np.float32) + 100.0,
                        "vel": np.zeros(shape=(16,), dtype=np.float32),
                        "kd": np.zeros(shape=(16,), dtype=np.float32) + 1.0,
                        "tor": np.zeros(shape=(16,), dtype=np.float32),
                    }
                )
            self.last_reset_time = self.mj_data.time
        self.common_step_counter = 0
        self.base_pos = Go1_Conf.base_pos
        self.state_estimator.reset()
        self.base_pos = np.array([0.0, 0.0, self.desired_body_height], dtype=np.float32)
        self.base_lin_vel *= 0.0
        self.base_ang_vel *= 0.0
        self.derive_state()

    def time_since_reset(self):
        if self.env_type == "real":
            return time.time() - self.last_reset_time
        elif self.env_type == "mujoco":
            return self.mj_data.time - self.last_reset_time

    @staticmethod
    def set_routing_table():
        # 若有线连接机器狗, 可能需要配置一下路由表
        password = "wr"  # sudo密码
        network_card = "enx6c1ff7061d19"  # 连接狗狗的网卡名字, 可用ifconfig来查看
        # 让发往192.168.123.x的数据从连接狗狗的网卡发出
        # 192.168.123.x是宇树狗内部各个板载系统在其狗身上的路由器的IP, 192.168.125.161是网关
        os.system(
            f"echo {password} | sudo -S ip route add 192.168.123.0/24 via 192.168.125.161 dev {network_card}"
        )
        # echo "wr" | sudo -S ip route add 192.168.123.0/24 via 192.168.125.161 dev enx6c1ff7061d19
        os.system("ping -c 3 -i 0.2 192.168.123.10")  # ping三下, 间隔0.2s

    def send_leg_motor_command(self, ctrl, do_nothing=False):
        if do_nothing:
            pos = np.zeros(shape=12, dtype=np.float32)
            kp = np.zeros(shape=12, dtype=np.float32)
            vel = np.zeros(shape=12, dtype=np.float32)
            kd = np.zeros(shape=12, dtype=np.float32) + 1.0
            tor = np.zeros(shape=12, dtype=np.float32)
        else:
            assert ctrl is not None
            pos = ctrl["pos"][self.leg_idx]  # desired pos
            kp = ctrl["kp"][self.leg_idx]  # kp
            vel = ctrl["vel"][self.leg_idx]  # desired vel
            kd = ctrl["kd"][self.leg_idx]  # kd, 阻尼
            tor = ctrl["tor"][self.leg_idx]  # desired extra torque

        low_cmd = np.zeros(shape=60, dtype=np.float32)
        low_cmd[0::5] = pos
        low_cmd[1::5] = kp
        low_cmd[2::5] = vel
        low_cmd[3::5] = kd
        low_cmd[4::5] = tor
        self.go1_interface.send_command(low_cmd)
        self.last_send_time = time.time()

    @staticmethod
    def send_wheel_motor_command(
        ip="192.168.123.15",
        port=12345,
        dq=np.array([0.0, 0.0, 0.0, 0.0], dtype=np.float32),
        kd=np.array([5.0, 5.0, 5.0, 5.0], dtype=np.float32),
    ):
        number_list = np.concatenate([dq, kd], axis=0)[[1, 0, 3, 2, 5, 4, 7, 6]]
        trans = np.array([1.0, -1.0, 1.0, -1.0, 1.0, 1.0, 1.0, 1.0], dtype=np.float32)
        number_list = (number_list * trans).tolist()
        sock.sendto(struct.pack("8f", *number_list), (ip, port))

    def receive_wheel_motor_vel(self):
        m_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        m_sock.bind(("0.0.0.0", 12345))
        while not over:
            data, addr = m_sock.recvfrom(1024)  # 缓冲区大小为 1024 字节
            if addr[0] == "192.168.123.161":  # 检查数据来源 IP
                vel = struct.unpack("4f", data)
                trans = np.array([1.0, -1.0, 1.0, -1.0], dtype=np.float32)
                self.wheel_dof_vel = (np.array(vel, dtype=np.float32) * trans)[
                    [1, 0, 3, 2]
                ]
        m_sock.close()

    def unpack_raw_state(self):
        if self.env_type == "real":
            self.go1_raw_state = self.go1_interface.receive_observation()
            motor_list = self.go1_raw_state.motorState[0:12]
            self.dof_pos = np.array([motor.q for motor in motor_list], dtype=np.float32)
            self.dof_vel = np.array(
                [motor.dq for motor in motor_list], dtype=np.float32
            )
            self.dof_acc = np.array(
                [motor.ddq for motor in motor_list], dtype=np.float32
            )

            quat = np.array(self.go1_raw_state.imu.quaternion, dtype=np.float32)
            self.base_quat = np.roll(quat, -1)  # x, y, z, w

        elif self.env_type == "mujoco":
            self.dof_pos = self.mj_data.qpos.astype(np.float32)[
                [i + 7 for i in range(16)]
            ]
            self.dof_vel = self.mj_data.qvel.astype(np.float32)[
                [i + 6 for i in range(16)]
            ]

            quat = self.mj_data.sensor("BaseQuatWorldFrame").data.astype(
                np.float32
            )  # w, x, y, z
            self.base_quat = np.roll(quat, -1)  # x, y, z, w
            self.go1_raw_state.imu.accelerometer = self.mj_data.sensor(
                "BaseLinAccBaseFrame"
            ).data.astype(np.float32)
            self.go1_raw_state.imu.gyroscope = self.mj_data.sensor(
                "BaseAngVelBaseFrame"
            ).data.astype(np.float32)

    def derive_state(self):
        # quantity from state estimator
        self.base_pos = self.state_estimator.estimated_position
        self.base_lin_vel = self.state_estimator.estimated_velocity
        self.base_ang_vel = self.base_rot_mat_t.dot(
            self.state_estimator.angular_velocity
        )
        self.base_lin_vel_base_frame = self.base_rot_mat_t.dot(
            self.state_estimator.estimated_velocity
        )
        self.base_ang_vel_base_frame = self.state_estimator.angular_velocity

        if self.env_type == "real" and self.use_vicon:
            self.base_pos_gt = self.vicon.base_pos.copy()
            self.base_lin_vel_gt = self.vicon.base_lin_vel.copy()
            self.base_lin_vel_base_frame_gt = self.base_rot_mat_t.dot(
                self.base_lin_vel_gt
            )
        elif self.env_type == "mujoco":
            self.base_pos_gt = self.mj_data.sensor("BasePosWorldFrame").data.astype(
                np.float32
            )
            self.base_lin_vel_gt = self.mj_data.sensor(
                "BaseLinVelWorldFrame"
            ).data.astype(np.float32)
            self.base_ang_vel_gt = self.mj_data.sensor(
                "BaseAngVelWorldFrame"
            ).data.astype(np.float32)
            self.base_lin_vel_base_frame_gt = self.mj_data.sensor(
                "BaseLinVelBaseFrame"
            ).data.astype(np.float32)
            self.base_ang_vel_base_frame_gt = self.mj_data.sensor(
                "BaseAngVelBaseFrame"
            ).data.astype(np.float32)
            self.base_ang_acc = self.mj_data.sensor("BaseAngAccWorldFrame").data.astype(
                np.float32
            )
            self.foot_vel_gt = np.stack(
                [
                    self.mj_data.sensor("FRLinVelWorldFrame").data.astype(np.float32),
                    self.mj_data.sensor("FLLinVelWorldFrame").data.astype(np.float32),
                    self.mj_data.sensor("RRLinVelWorldFrame").data.astype(np.float32),
                    self.mj_data.sensor("RLLinVelWorldFrame").data.astype(np.float32),
                ],
                axis=0,
            )

        # derived quantity
        self.base_rot_mat = quat_to_rot_mat(self.base_quat)
        self.base_rot_mat_t = self.base_rot_mat.T

        foot_pos_hip_frame = self.compute_foot_pos_hip_frame()
        self.foot_pos_base_frame = foot_pos_hip_frame + self.hip_pos_base_frame

        base_quat_only_yaw = quat_from_rpy(
            np.zeros_like(self.base_rpy[0:1]),
            np.zeros_like(self.base_rpy[1:2]),
            self.base_rpy[2:3],
        )[0, :]
        self.base_rot_mat_only_yaw = quat_to_rot_mat(base_quat_only_yaw)

        jacobians = self.compute_jacobian()
        self.jacobian[0:3, 0:3] = jacobians[0, :, :]
        self.jacobian[3:6, 3:6] = jacobians[1, :, :]
        self.jacobian[6:9, 6:9] = jacobians[2, :, :]
        self.jacobian[9:12, 9:12] = jacobians[3, :, :]

    def check_termination(self):
        gravity_rot = quat_rotate(
            self.base_quat, np.array([1.0, 0.0, 0.0], dtype=np.float32)
        )
        go1_terminate = False
        if self.env_type == "real":
            go1_terminate = self.go1_interface.terminate()
        if gravity_rot[2] < 0 or go1_terminate:
            self.termination = True
            exit(-1)

    def compute_foot_pos_hip_frame(self, dof_pos=None, l1=None):
        """
        forward kinematics
        :param dof_pos: leg dof pos, ndarray, (n, 3)
        :param l1: hip link length, ndarray, (n,)
        :return: foot pos hip frame, ndarray, (n, 3)
        """
        if dof_pos is None:
            dof_pos = self.dof_pos[self.leg_idx].reshape((4, 3))
        if l1 is None:
            l1 = self.l1

        # 轮子视为球体的FK
        # q1, q2, q3 = dof_pos[:, 0], dof_pos[:, 1], dof_pos[:, 2]
        # roll = self.base_rpy[0]
        # pitch = self.base_rpy[1]
        # alpha, k, r, l2, l3 = self.alpha, self.k, self.r, self.l2, self.l3
        # Cx, Cy, Sx, Sy = np.cos(roll), np.cos(pitch), np.sin(roll), np.sin(pitch)
        # C1, C2, C3 = np.cos(q1), np.cos(q2), np.cos(q3 + alpha)
        # S1, S2, S3 = np.sin(q1), np.sin(q2), np.sin(q3 + alpha)
        # C23, S23 = np.cos(q2 + q3 + alpha), np.sin(q2 + q3 + alpha)
        # off_x = - l2 * S2 + r * Sy - k * S23
        # off_y = + l1 * C1 + l2 * C2 * S1 - r * Cy * Sx + k * C23 * S1
        # off_z = + l1 * S1 - l2 * C2 * C1 - r * Cy * Cx - k * C23 * C1
        # foot_pos_hip_frame = np.stack([off_x, off_y, off_z], axis=1)

        # 轮子视为薄圆盘的FK, 但认为base水平
        q1, q2, q3 = dof_pos[:, 0], dof_pos[:, 1], dof_pos[:, 2]
        C1, C2 = np.cos(q1), np.cos(q2)
        S1, S2 = np.sin(q1), np.sin(q2)
        C23, S23 = np.cos(q2 + q3), np.sin(q2 + q3)
        l1C1, l1S1 = l1 * C1, l1 * S1
        l2C2, l2S2 = self.l2 * C2, self.l2 * S2
        l3d1C23, l3d1S23 = (self.l3 + self.d1) * C23, (self.l3 + self.d1) * S23
        d2C23, d2S23 = self.d2 * C23, self.d2 * S23
        p1, p2 = (+l2C2 + l3d1C23 - d2S23 + self.r), (-l2S2 - l3d1S23 - d2C23)
        p1C1, p1S1 = p1 * C1, p1 * S1
        off_x, off_y, off_z = p2, l1C1 + p1S1, l1S1 - p1C1
        foot_pos_hip_frame = np.stack([off_x, off_y, off_z], axis=1)

        return foot_pos_hip_frame

    def compute_jacobian(self, dof_pos=None, l1=None):
        """
        differential kinematics
        :param dof_pos: leg dof pos, ndarray, (n, 3)
        :param l1: hip link length, ndarray, (n,)
        :return: jacobian, ndarray, (n, 3, 3)
        """
        if dof_pos is None:
            dof_pos = self.dof_pos[self.leg_idx].reshape((4, 3))
        if l1 is None:
            l1 = self.l1

        # 轮子视为球体的DK
        # alpha, k, r, l2, l3 = self.alpha, self.k, self.r, self.l2, self.l3
        # q1, q2, q3 = dof_pos[:, 0], dof_pos[:, 1], dof_pos[:, 2]
        # C1, C2, C3 = np.cos(q1), np.cos(q2), np.cos(q3 + alpha)
        # S1, S2, S3 = np.sin(q1), np.sin(q2), np.sin(q3 + alpha)
        # C23, S23 = np.cos(q2 + q3 + alpha), np.sin(q2 + q3 + alpha)
        # jacobians = np.zeros(shape=(4, 3, 3), dtype=np.float32)
        # jacobians[:, 0, 0] = 0.0
        # jacobians[:, 0, 1] = -l2 * C2 - C23 * k
        # jacobians[:, 0, 2] = -C23 * k
        # jacobians[:, 1, 0] = l2 * C1 * C2 - l1 * S1 + C1 * C23 * k
        # jacobians[:, 1, 1] = -S1 * (S23 * k + l2 * S2)
        # jacobians[:, 1, 2] = -S23 * S1 * k
        # jacobians[:, 2, 0] = l1 * C1 + l2 * C2 * S1 + C23 * S1 * k
        # jacobians[:, 2, 1] = C1 * (S23 * k + l2 * S2)
        # jacobians[:, 2, 2] = S23 * C1 * k

        # 轮子视为薄圆盘的DK, 但认为base水平
        q1, q2, q3 = dof_pos[:, 0], dof_pos[:, 1], dof_pos[:, 2]
        C1, C2 = np.cos(q1), np.cos(q2)
        S1, S2 = np.sin(q1), np.sin(q2)
        C23, S23 = np.cos(q2 + q3), np.sin(q2 + q3)
        l1C1, l1S1 = l1 * C1, l1 * S1
        l2C2, l2S2 = self.l2 * C2, self.l2 * S2
        l3d1C23, l3d1S23 = (self.l3 + self.d1) * C23, (self.l3 + self.d1) * S23
        d2C23, d2S23 = self.d2 * C23, self.d2 * S23
        p1, p2 = (+l2C2 + l3d1C23 - d2S23 + self.r), (-l2S2 - l3d1S23 - d2C23)
        p1C1, p1S1 = p1 * C1, p1 * S1
        p1q2, p1q3 = (-l2S2 - l3d1S23 - d2C23), (-l3d1S23 - d2C23)
        p2q2, p2q3 = (-l2C2 - l3d1C23 - d2S23), (-l3d1C23 + d2S23)
        jacobians = np.zeros(shape=(dof_pos.shape[0], 3, 3), dtype=np.float32)
        jacobians[:, 0, 0] = +0.0
        jacobians[:, 0, 1] = +p2q2
        jacobians[:, 0, 2] = +p2q3
        jacobians[:, 1, 0] = -l1S1 + p1C1
        jacobians[:, 1, 1] = +p1q2 * S1
        jacobians[:, 1, 2] = -p1q3 * S1
        jacobians[:, 2, 0] = +l1C1 + p1S1
        jacobians[:, 2, 1] = -p1q2 * C1
        jacobians[:, 2, 2] = -p1q3 * C1

        return jacobians
