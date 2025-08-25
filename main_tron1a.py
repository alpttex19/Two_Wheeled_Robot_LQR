import numpy as np
import mujoco as mj
import mujoco.viewer as mj_viewer

import matplotlib.animation as animation
import matplotlib.pyplot as plt
from loguru import logger
import control, time, threading, socket, struct
import queue
from scipy.spatial.transform import Rotation

from utils.kalmanfilter import SensorFusionKalman
from utils.path_plan import PathPlan
from utils.utils import compute_angle, render_sphere, plot_list, is_forward
from utils.key_board import control_car
from utils.joysticks_input import XboxController
from utils.utils import oscilloscope
from utils.isaacgym_utils import quat_rotate

from wf_tron1a import Wf_Tron1a


Floating_base_pos_offset = 7
Floating_base_vel_offset = 6


class StandingDog(Wf_Tron1a):
    def __init__(self, env_type):
        super().__init__(env_type)
        self.env_type = env_type
        self.do_visualize = True
        if self.do_visualize:
            self.viewer = mj_viewer.launch_passive(
                self.model, self.mj_data, show_left_ui=False, show_right_ui=False
            )
        if self.env_type == "mujoco":
            if self.do_visualize:
                self.set_viewer_camera(body_name=self.base_body_name)
        self.joy = XboxController()
        self.constant_buffers()
        self.reset()

    def constant_buffers(self):
        self.base_link_mass = self.model.body_mass[1]
        self.R_wheel_id = [
            mj.mj_name2id(self.model, mj.mjtObj.mjOBJ_BODY, self.R_wheel_name[0]),
            mj.mj_name2id(self.model, mj.mjtObj.mjOBJ_BODY, self.R_wheel_name[1]),
        ]
        self.com_geom_id = -1
        self.com_projection_geom_id = -1
        self.wheel_com_geom_id = -1
        self.alpha = 1  # 滤波器系数，范围在0到1之间，值越小滤波效果越强
        # 卡尔曼滤波算法
        self.sim_dt = self.model.opt.timestep
        self.kalman_filter = SensorFusionKalman(self.sim_dt)

        self.last_angle_val, self.angle_integral = 0, 0
        self.last_yangle_val, self.yangle_integral = 0, 0
        self.last_zangle_val, self.zangle_integral = 0, 0

        self.wheel_pos = 0

    def set_viewer_camera(self, body_name="base_link"):
        self.viewer.cam.type = mj.mjtCamera.mjCAMERA_TRACKING
        self.viewer.cam.trackbodyid = mj.mj_name2id(
            self.model, mj.mjtObj.mjOBJ_BODY, body_name
        )

        # visualize contact
        with self.viewer.lock():
            self.viewer.user_scn.flags[mj.mjtRndFlag.mjRND_REFLECTION] = False
            self.viewer.user_scn.flags[mj.mjtRndFlag.mjRND_SHADOW] = False
            self.viewer.opt.flags[mj.mjtVisFlag.mjVIS_PERTFORCE] = True
            self.viewer.opt.flags[mj.mjtVisFlag.mjVIS_CONTACTPOINT] = True
            self.viewer.opt.flags[mj.mjtVisFlag.mjVIS_CONTACTFORCE] = True
            self.viewer.opt.frame = mj.mjtFrame.mjFRAME_WORLD

    def compute_feedback_k(self):
        com, total_mass = self.com
        wheels_com, wheels_mass = self.wheels_com
        # 质心与两个轮子中心的距离
        base_link_com = self.mj_data.subtree_com[1]
        L = np.linalg.norm(base_link_com - wheels_com)
        # 轮子半径
        r = self.r
        # 两个轮子之间的距离
        D = np.linalg.norm(
            self.mj_data.subtree_com[self.R_wheel_id[0]]
            - self.mj_data.subtree_com[self.R_wheel_id[1]]
        )
        # 机器狗的质量
        M = total_mass
        # 两个轮子的质量
        m = wheels_mass
        g = -self.model.opt.gravity[2]
        J_w = self.model.body_inertia[self.R_wheel_id[0]][
            0
        ]  # TODO: 轮子关于轴的转动惯量
        J_p = self.robot_inertia  # TODO: 机器狗关于轴的转动惯量
        J_d = 2 * (
            J_w + self.model.body_mass[self.R_wheel_id[0]] * (D / 2) ** 2
        )  # 两个轮子关于轴中心垂直于轴的转动惯量
        print(
            f"L={L}, R={r}, D={D}, M={M}, m={m}, g={g}, J_w={J_w}, J_p={J_p}, J_d={J_d}"
        )
        """
            A_1 * x_diff = A_2 * x + B_1 * u
            x_diff = A_1^(-1) * A_2 * x + A_1^(-1) * B_1 * u
        """

        A_1 = np.array(
            [
                [1, 0, 0, 0, 0, 0],
                [0, M + 2 * m + 2 * J_w / r**2, 0, M * L, 0, 0],
                [0, 0, 1, 0, 0, 0],
                [0, -2 * L * (m + J_w / r**2), 0, J_p, 0, 0],
                [0, 0, 0, 0, 1, 0],
                [0, 0, 0, 0, 0, D * m + (2 * J_d) / D + (D * J_w) / (r**2)],
            ]
        )

        A_2 = np.array(
            [
                [0, 1, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 0],
                [0, 0, 0, 1, 0, 0],
                [0, 0, M * g * L, 0, 0, 0],
                [0, 0, 0, 0, 0, 1],
                [0, 0, 0, 0, 0, 0],
            ]
        )
        B_1 = np.array(
            [
                [0, 0],
                [1 / r, 1 / r],
                [0, 0],
                [-(1 + 1 / r), -(1 + 1 / r)],
                [0, 0],
                [-1 / r, 1 / r],
            ]
        )
        A = np.linalg.inv(A_1).dot(A_2)
        B = np.linalg.inv(A_1).dot(B_1)
        Q = np.diag([1, 100, 100, 100, 1, 1])
        R = np.array([[1, 0], [0, 1]])
        K, _, _ = control.lqr(A, B, Q, R)
        print(f"K={K}")
        return K

    def compute_R_wheel_ctrl(self, K):
        imu_quat_xyzw = self.mj_data.sensor("quat").data
        imu_quat_wxyz = np.roll(imu_quat_xyzw, -1)
        imu_euler = Rotation.from_quat(imu_quat_wxyz).as_euler(seq="XYZ", degrees=False)
        imu_gyro = self.mj_data.sensor("gyro").data
        imu_acc = self.mj_data.sensor("acc").data

        angle_diff = imu_gyro[1]  # 绕y轴
        angle_val = imu_euler[1]

        yangle_diff = imu_gyro[0]  # 绕x轴
        yangle_val = imu_euler[0]

        zangle_diff = imu_gyro[2]  # 绕z轴
        zangle_val = imu_euler[2]
        # 卡尔曼滤波
        # self.kalman_filter.predict()
        # estimated_state = self.kalman_filter.update(angle_val, angle_diff)
        # angle_val, angle_diff = estimated_state[0], estimated_state[1]

        # self.kalman_filter.predict()
        # estimated_state = self.kalman_filter.update(yangle_val, yangle_diff)
        # yangle_val, yangle_diff = estimated_state[0], estimated_state[1]
        logger.warning(
            f"imu_euler={np.round(imu_euler, 3)}, imu_gyro={np.round(imu_gyro, 3)}, imu_acc={np.round(imu_acc, 3)}"
        )
        """
        # 利用baselink中心与轮子质心的连线与z轴夹角作为目标角度
        angle_diff, angle_val, self.angle_integral = self.compute_angle_diff_inter(
            self.last_angle_val, self.angle_integral, axis="x"
        )
        self.last_angle_val = angle_val

        # NOTE:以质心与轮子质心y轴向夹角为目标，控制横向平衡
        yangle_diff, yangle_val, self.yangle_integral = self.compute_angle_diff_inter(
            self.last_yangle_val, self.yangle_integral, "y"
        )
        self.last_yangle_val = yangle_val
        # NOTE: 车的偏航角与偏航角速度
        zangle_diff, zangle_val, self.zangle_integral = self.compute_angle_diff_inter(
            self.last_zangle_val, self.zangle_integral, "z"
        )
        self.last_zangle_val = zangle_val
        """
        yangle_kp, yangle_ki, yangle_kd = 0.1, 0, 0.1
        y_sum_term = (
            yangle_kp * yangle_val
            + yangle_ki * self.yangle_integral
            + yangle_kd * yangle_diff
        )

        # 轮子的速度
        if self.robot_model == "go1w":
            wheel_vel = (
                (self.r) * (-self.mj_data.qvel[11 + 6] + self.mj_data.qvel[15 + 6]) / 2
            )
        elif self.robot_model == "go2w":
            wheel_vel = (
                (self.r) * (self.mj_data.qvel[11 + 6] + self.mj_data.qvel[15 + 6]) / 2
            )
        elif self.robot_model == "wf_tron1a":
            wheel_vel = (
                (self.r) * (self.mj_data.qvel[3 + 6] + self.mj_data.qvel[7 + 6]) / 2
            )
        self.wheel_pos += self.sim_dt * wheel_vel

        # 卡尔曼滤波
        self.kalman_filter.predict()
        estimated_state = self.kalman_filter.update(wheel_vel, angle_diff)
        wheel_vel, angle_diff = estimated_state[0], estimated_state[1]

        # x1,x2,x3,x4, x5, x6分别为位置、速度、角度、角速度
        x_1, x_2, x_3, x_4, x_5, x_6 = (
            self.wheel_pos,
            wheel_vel,
            angle_val,
            angle_diff,
            zangle_val,
            zangle_diff,
        )
        (
            x_vel_command,
            y_vel_command,
            yaw_vel_command,
            Mode_pressed,
            Y_pressed,
        ) = self.joy.read()
        self.joy.reset_button_pressed()
        x = np.array([x_1, x_2 - x_vel_command, x_3, x_4, x_5 - yaw_vel_command, x_6])
        u = -K.dot(x)
        # data_queue.put(np.array([x_1, x_2, x_3, x_4, x_5, x_6]))
        # input("-----------------------------------")
        # input(f"Press any key to ")
        logger.warning(f"x = {np.round(x, 3)}, u={np.round(u,3)}")
        return u, y_sum_term

    def compute_motor_ctrl(self, K):
        # 下一时刻的关节位置，速度，力矩
        desired_motor_pos = np.zeros(8)
        desired_motor_vel = np.zeros(8)
        desired_motor_torque = np.zeros(8)

        u, y_sum_term = self.compute_R_wheel_ctrl(K)
        torq_diff2leg = (
            u[0] - u[1]
        )  # 为了防止两腿发生劈叉，将扭矩差分别施加在两腿髋关节
        if self.robot_model == "go1w":
            u[0] = -u[0]  # go1 and go2 have little difference

        desired_motor_pos = self.default_joint_pos
        desired_motor_pos[self.knee_idx[0]] = self.default_joint_pos[
            self.knee_idx[0]
        ]  # - y_sum_term
        desired_motor_pos[self.knee_idx[1]] = self.default_joint_pos[
            self.knee_idx[1]
        ]  # + y_sum_term
        desired_motor_torque[self.wheel_idx[:]] = u
        desired_motor_torque[self.thigh_idx[:]] = [
            ((torq_diff2leg / 2) / self.r) * 0.7,
            ((torq_diff2leg / 2) / self.r) * 0.7,
        ]

        kp = np.zeros(shape=8, dtype=np.float32) + 500
        kd = np.zeros(shape=8, dtype=np.float32) + 5.0
        kp[self.wheel_idx] = 0
        kd[self.wheel_idx] = 0

        return {
            "pos": desired_motor_pos,
            "vel": desired_motor_vel,
            "tor": desired_motor_torque,
            "kp": kp,
            "kd": kd,
        }

    def send_motor_command(self, ctrl=None):
        if self.env_type == "mujoco":
            assert ctrl is not None
            # print(ctrl['pos'], ctrl['kp'], ctrl['vel'], ctrl['kd'], ctrl['tor'])

            final_tor = (
                (ctrl["pos"] - self.dof_pos) * ctrl["kp"]
                + (ctrl["vel"] - self.dof_vel) * ctrl["kd"]
                + ctrl["tor"]
            )
            self.mj_data.ctrl = final_tor
            mj.mj_step(self.model, self.mj_data)
        elif self.env_type == "real":
            # 将实机的状态迁移到另一个仿真环境中，做正向运动学
            self.mj_data_for_cmpt.qpos = np.concatenate(
                [self.base_pos, self.base_quat[3:4], self.base_quat[0:3], self.dof_pos]
            )
            self.mj_data_for_cmpt.qvel = np.concatenate(
                [self.base_lin_vel, self.base_ang_vel, self.dof_vel]
            )
            mj.mj_forward(self.model_for_cmpt, self.mj_data_for_cmpt)

            assert ctrl is not None
            self.send_leg_motor_command(ctrl=ctrl)
            # TODO:需要改成MIT模式，并对代码进行修改
            self.send_wheel_motor_command()

    def step_low_level(self, ctrl):
        if self.env_type == "mujoco":
            self.send_motor_command(ctrl)
            self.unpack_raw_state()
            self.derive_state()
            if self.robot_model == "go1w":
                self.state_estimator.update()
            self.check_termination()
            if self.do_visualize:
                if not self.viewer.is_running():
                    self.viewer.close
                    exit(-1)
                self.render_points()
                self.viewer.sync()
        elif self.env_type == "real":
            self.send_motor_command(ctrl)
            self.unpack_raw_state()
            self.derive_state()
            self.state_estimator.update()
            self.check_termination()

    def step(self, sim_time):
        """
        两轮平衡车模型，控制机器狗
        x1,x2,x3,x4, x5, x6分别为位置、速度、角度、角速度, 偏航角，偏航角速度
        """
        K = self.compute_feedback_k()
        start_time = time.time()
        while self.mj_data.time - start_time < sim_time:
            ctrl = self.compute_motor_ctrl(K)
            self.step_low_level(ctrl)

    def compute_angle_diff_inter(self, last_angle_val, angle_integral, axis="x"):
        if axis == "z":
            """
            也可以直接使用角度计，但是一开始会出现较大波动，如何前几秒不控制转向角度，则可以使用
            imu_euler = Rotation.from_quat(imu_quat_xyzw).as_euler("xyz")
            if imu_euler[2]>0: angle_val = imu_euler[2] - np.pi
            else: angle_val = imu_euler[2] + np.pi
            """
            rotate_matrix = Rotation.from_quat(self.base_quat).as_matrix()
            new_v = rotate_matrix.dot(np.array([0, 0, -1]))
            new_v[2] = 0

            cos_theta = np.dot(new_v, np.array([1, 0, 0])) / (
                np.linalg.norm(new_v) + 1e-7
            )
            angle_val = np.arccos(cos_theta)

            if new_v[1] < 0:
                angle_val = -angle_val
            # 处理 当转角从pi变成-pi时的差分
            if last_angle_val > np.pi / 2 and angle_val < -np.pi / 2:
                angle_diff = (2 * np.pi + angle_val - last_angle_val) / self.sim_dt
            elif last_angle_val < -np.pi / 2 and angle_val > np.pi / 2:
                angle_diff = (-2 * np.pi + angle_val - last_angle_val) / self.sim_dt
            else:
                angle_diff = (angle_val - last_angle_val) / self.sim_dt
            angle_integral += angle_val
            return angle_diff, angle_val, angle_integral

        else:
            if self.env_type == "mujoco":
                RR_wheel_com = self.mj_data.subtree_com[self.R_wheel_id[0]]
                RL_wheel_com = self.mj_data.subtree_com[self.R_wheel_id[1]]
                base_com = self.mj_data.subtree_com[1]
            elif self.env_type == "real":
                RR_wheel_com = self.mj_data_for_cmpt.subtree_com[self.R_wheel_id[0]]
                RL_wheel_com = self.mj_data_for_cmpt.subtree_com[self.R_wheel_id[1]]
                base_com = self.mj_data_for_cmpt.subtree_com[1]
            com2wheel_angle = compute_angle(
                base_com, RR_wheel_com, RL_wheel_com, axis=axis
            )
            angle_val = np.pi / 2 - com2wheel_angle
            angle_diff = (angle_val - last_angle_val) / self.sim_dt
            angle_integral += angle_val
            return angle_diff, angle_val, angle_integral

    def imu_data(self):
        """
        return: imu_gyro, imu_quat_wxyz, imu_euler, imu_acc, frame_vel, frame_pos
        """
        imu_gyro = self.mj_data.sensor("imu_gyro").data.astype(np.double)
        imu_quat_wxyz = self.mj_data.sensor("imu_quat").data.astype(
            np.double
        )  # w, x, y, z
        imu_quat_xyzw = np.roll(imu_quat_wxyz, -1)
        imu_euler = Rotation.from_quat(imu_quat_xyzw).as_euler("xyz")
        imu_acc = self.mj_data.sensor("imu_acc").data.astype(np.double)
        frame_vel = self.mj_data.sensor("frame_vel").data.astype(np.double)
        frame_pos = self.mj_data.sensor("frame_pos").data.astype(np.double)

        return imu_gyro, imu_quat_wxyz, imu_euler, imu_acc, frame_vel, frame_pos

    def render_points(self):
        com, _ = self.com
        wheels_com, _ = self.wheels_com
        self.com_geom_id = render_sphere(
            self.viewer, com, 0.1, np.array([1, 0, 0, 1]), self.com_geom_id
        )
        self.com_projection_geom_id = render_sphere(
            self.viewer,
            np.array([com[0], com[1], 0]),
            0.1,
            np.array([0, 1, 0, 1]),
            self.com_projection_geom_id,
        )
        self.wheel_com_geom_id = render_sphere(
            self.viewer,
            np.array([wheels_com[0], wheels_com[1], 0]),
            0.1,
            np.array([0, 0, 1, 1]),
            self.wheel_com_geom_id,
        )

    def close(self):
        if self.do_visualize:
            self.viewer.close()

    @property
    def wheels_com(self):
        """calculate the center of mass (CoM) of the wheels in world frame."""
        RR_wheel_mass = self.model.body_mass[self.R_wheel_id[0]]
        RL_wheel_mass = self.model.body_mass[self.R_wheel_id[1]]
        wheels_mass = RR_wheel_mass + RL_wheel_mass
        RR_wheel_com = self.mj_data.subtree_com[self.R_wheel_id[0]]
        RL_wheel_com = self.mj_data.subtree_com[self.R_wheel_id[1]]
        wheels_com = (RR_wheel_com + RL_wheel_com) / 2

        return wheels_com, wheels_mass

    @property
    def com(self):
        """Calculate the center of mass (CoM) of the entire robot in world frame."""
        # total_mass = 0.0
        # com = np.zeros(3)
        # for i in range(self.model.nbody):
        #     if i in self.R_wheel_id:
        #         continue
        #     if i in self.Front_link_idx:
        #         continue
        #     body_mass = self.model.body_mass[i]
        #     body_com = self.mj_data.subtree_com[i]
        #     bode_name = mj.mj_id2name(self.model, mj.mjtObj.mjOBJ_BODY, i)
        #     print(f"body_name:{bode_name}, body_id:{i}, body_mass:{body_mass}")
        #     com += body_mass * body_com
        #     total_mass += body_mass
        # print("----------")
        # com /= total_mass
        total_mass = self.model.body_mass[1]
        com = self.mj_data.subtree_com[1]
        return com, total_mass

    # 遍历所有 body，计算整个系统的转动惯量
    @property
    def robot_inertia(self):
        total_inertia = 0
        wheels_com, _ = self.wheels_com
        # 遍历所有 body
        for i in range(self.model.nbody):
            if i in self.R_wheel_id:
                continue
            if i in self.Front_link_idx:
                continue
            part_mass = self.model.body_mass[i]
            part_com = self.mj_data.subtree_com[i]
            d_square = np.dot(part_com - wheels_com, part_com - wheels_com)
            part_inertia = part_mass * d_square
            total_inertia += part_inertia
        return total_inertia


def main():
    dog = StandingDog(env_type="mujoco")
    try:
        # 创建并启动绘图线程
        dog.step(120)
        # simulate_thread = threading.Thread(target=dog.step, args=(120,), daemon=True)
        # simulate_thread.start()
        # oscilloscope(data_queue, n_data=6)
    except Exception as e:
        print(f"error ={e}")
    finally:
        dog.close()
        global over
        over = True
        if dog.env_type == "real":
            dog.send_wheel_motor_command()  # 让轮子别转了


if __name__ == "__main__":
    main()
