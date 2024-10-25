import numpy as np
import mujoco as mj
import mujoco.viewer as mj_viewer
from scipy.spatial.transform import Rotation
import matplotlib.pyplot as plt
import mediapy as media
from loguru import logger
import control

Floating_base_pos_offset = 7
Floating_base_vel_offset = 6


class StandingDog:
    def __init__(self):
        self.model = mj.MjModel.from_xml_path("./resources/go2w/flat.xml")
        self.mj_data = mj.MjData(self.model)
        self.viewer = mj_viewer.launch_passive(
            self.model, self.mj_data, show_left_ui=False, show_right_ui=False
        )
        self.set_viewer_camera(body_name="base_link")
        
        # visualize contact
        with self.viewer.lock():
            self.viewer.user_scn.flags[mj.mjtRndFlag.mjRND_REFLECTION] = False
            self.viewer.user_scn.flags[mj.mjtRndFlag.mjRND_SHADOW] = False
            self.viewer.opt.flags[mj.mjtVisFlag.mjVIS_PERTFORCE] = True
            self.viewer.opt.flags[mj.mjtVisFlag.mjVIS_CONTACTPOINT] = True
            self.viewer.opt.flags[mj.mjtVisFlag.mjVIS_CONTACTFORCE] = True
            self.viewer.opt.frame=mj.mjtFrame.mjFRAME_WORLD
        self.wheel_idx = [3, 7, 11, 15] # 轮子
        self.knee_idx = [2, 6, 10, 14] # 膝关节
        self.hip_idx = [1, 5, 9, 13] # 髋关节
        self.R_wheel_id = [mj.mj_name2id(self.model, mj.mjtObj.mjOBJ_BODY, "RR_wheel_link"),
                            mj.mj_name2id(self.model, mj.mjtObj.mjOBJ_BODY, "RL_wheel_link")]
        self.com_geom_id = -1
        self.com_projection_geom_id = -1
        self.wheel_com_geom_id = -1

        self.alpha = 1  # 滤波器系数，范围在0到1之间，值越小滤波效果越强
        self.x_pid = []
        self.y_pid = []
        self.error_list = []

        self.reset()

    def set_viewer_camera(self, body_name="base_link"):
        body_id = mj.mj_name2id(self.model, mj.mjtObj.mjOBJ_BODY, body_name)
        self.viewer.cam.type = mj.mjtCamera.mjCAMERA_TRACKING
        self.viewer.cam.trackbodyid = body_id

    def reset(self):
        # reset qpos for floating base
        self.mj_data.qpos[3:7] = [ 0.707, 0, -0.707, 0]
        self.mj_data.qpos[7:] = self.default_joint_pos.copy()
        mj.mj_forward(self.model, self.mj_data)

    def run(self, sim_time=5):
        start_time = self.mj_data.time

        while self.mj_data.time - start_time < sim_time:
            mj.mj_step(self.model, self.mj_data)
            """"
            # imu_acc, imu_gyro, imu_quat, frame_lin_vel, frame_pos
            self.imu_acc = self.mj_data.sensor("imu_acc").data.astype(np.double)  # include gravity 9.81
            self.imu_gyro = self.mj_data.sensor("imu_gyro").data.astype(np.double)
            self.imu_quat_wxyz = self.mj_data.sensor("imu_quat").data.astype(np.double)  # w, x, y, z
            imu_quat_xyzw = np.roll(self.imu_quat_wxyz, -1)
            self.imu_euler = Rotation.from_quat(imu_quat_xyzw).as_euler("xyz")
            self.frame_vel = self.mj_data.sensor("frame_vel").data.astype(np.double)
            self.frame_pos = self.mj_data.sensor("frame_pos").data.astype(np.double)
            """
            self.render_points()
            self.viewer.sync()

    def lqr_pendulum_robot(self, sim_time=5):
        """
        将轮足机器人假设为一阶倒立摆，利用lqr控制轮足机器人
        x1,x2,x3,x4分别为位置、速度、角度、角速度
        """
        com, total_mass = self.com
        wheels_com, wheels_mass = self.wheels_com
        # 质心与两个轮子中心的距离
        d = np.linalg.norm(com- wheels_com)
        # 两个轮子的质量
        m = wheels_mass
        R = 0.0859/2 # 轮子半径
        # 机器狗的质量
        M = total_mass
        b_1 = 0.02 #轮子滚动阻尼
        b_2 = 0.2 # frictionloss="0.2"
        I = self.robot_inertia #TODO 机器狗的转动惯量不确定是否正确
        g = self.model.opt.gravity[2]

        N = (m+M)*(I +M*(d**2)) - (M**2)*(d**2)

        A = np.array([[0, 1, 0, 0],
                    [0, -(I + M*(d**2))*b_1/N, -(M**2)*(d**2)*g/N, b_2*M*d/N],
                    [0, 0, 0, 1],
                    [0, m*d*b_1/N, (M+m)*m*g*d/N, -b_2*(M+m)/N]])
        B = np.array([[0], [(I + m*(d**2))/N], [0], [-m*d/N]])/R # NOTE: 力到电机扭矩的转换关系 
        C = np.array([[1, 0, 0, 0],
                    [0, 0, 1, 0]])
        D = np.array([[0], [0]])

        Q = np.diag([0, 0, 100000, 1000])
        R = np.array([[1]])
        K, S, E = control.lqr(A, B, Q, R)
        
        last_vertical_angle = 0
        start_time = self.mj_data.time
        while self.mj_data.time - start_time < sim_time:
            mj.mj_step(self.model, self.mj_data)
            com, total_mass = self.com
            wheels_com, wheels_mass = self.wheels_com
            # print(f"K={K}, \nS={S}, \nE={E}")
            com2wheel_angle = compute_angle(com, wheels_com, axis="x")
            vertical_angle = np.pi / 2 - com2wheel_angle - 0.075
            vertical_angle_diff = vertical_angle - last_vertical_angle
            last_vertical_angle = vertical_angle
            x_1, x_2, x_3, x_4 = com[0], self.mj_data.qvel[0], vertical_angle, vertical_angle_diff
            x = np.array([x_1, x_2, x_3, x_4])
            
            movetime = 0
            if self.mj_data.time < movetime/2:
                movement = self.mj_data.time
            elif self.mj_data.time <movetime:
                movement = 6 - self.mj_data.time
            else:
                movement = 0
            # 保持锁定关节的位置和速度
            for idx in range(12 + 4):
                torqe_kp, torqe_kd = 100.0, 1.0
                # if wheel actuator
                if idx in self.wheel_idx[2:]:        
                    u = -K.dot(x)
                    # print(f"u={u}")
                    self.mj_data.ctrl[idx] = u[0]
                # if leg actuator     
                elif idx in self.knee_idx[:2]:
                    self.mj_data.ctrl[idx] = torqe_kp * (
                        self.default_joint_pos[idx] + movement
                        - self.mj_data.qpos[idx + Floating_base_pos_offset]
                    ) + torqe_kd * (0.0 - self.mj_data.qvel[idx + Floating_base_vel_offset])
                elif idx in self.hip_idx[:2]:
                    self.mj_data.ctrl[idx] = torqe_kp * (
                        self.default_joint_pos[idx] - movement*0.5
                        - self.mj_data.qpos[idx + Floating_base_pos_offset]
                    ) + torqe_kd * (0.0 - self.mj_data.qvel[idx + Floating_base_vel_offset])
                else:
                    self.mj_data.ctrl[idx] = torqe_kp * (
                        self.default_joint_pos[idx]
                        - self.mj_data.qpos[idx + Floating_base_pos_offset]
                    ) + torqe_kd * (0 - self.mj_data.qvel[idx + Floating_base_vel_offset])
            self.render_points()
            self.viewer.sync()

    def lqr_two_wheeled_robot(self, sim_time=5):
        """
        两轮平衡车模型，控制机器狗
        x1,x2,x3,x4, x5, x6分别为位置、速度、角度、角速度, 偏航角，偏航角速度
        """
        com, total_mass = self.com
        wheels_com, wheels_mass = self.wheels_com
        # 质心与两个轮子中心的距离
        L = np.linalg.norm(com- wheels_com)
        # 轮子半径
        R = 0.0859/2
        # 两个轮子之间的距离
        D = np.linalg.norm(self.mj_data.subtree_com[self.R_wheel_id[0]]
                           - self.mj_data.subtree_com[self.R_wheel_id[1]])
        # 机器狗的质量
        M = total_mass
        # 两个轮子的质量
        m = wheels_mass
        g = -self.model.opt.gravity[2]
        J_w = self.model.body_inertia[self.R_wheel_id[0]][0] #TODO: 轮子关于轴的转动惯量
        J_p = self.robot_inertia #TODO: 机器狗关于轴的转动惯量
        J_d = 2*(J_w + self.model.body_mass[self.R_wheel_id[0]] * (D/2)**2 ) #两个轮子关于轴中心垂直于轴的转动惯量
        print(f"L={L}, R={R}, D={D}, M={M}, m={m}, g={g}, J_w={J_w}, J_p={J_p}, J_d={J_d}")
        """
            A_1 * x_diff = A_2 * x + B_1 * u
            x_diff = A_1^(-1) * A_2 * x + A_1^(-1) * B_1 * u
        """

        A_1 = np.array([[1, 0, 0, 0, 0, 0],
                        [0, M+2*m+2*J_w/R**2, 0, M*L, 0, 0],
                        [0, 0, 1, 0, 0, 0],
                        [0, -2*L*(m+J_w/R**2), 0, J_p, 0, 0],
                        [0, 0, 0, 0, 1, 0],
                        [0, 0, 0, 0, 0, D*m + 2*J_d/D +D*J_w/R**2]
                        ])
        A_2 = np.array([[0, 1, 0, 0, 0, 0],
                        [0, 0, 0, 0, 0, 0],
                        [0, 0, 0, 1, 0, 0],
                        [0, 0, M*g*L, 0, 0, 0],
                        [0, 0, 0, 0, 0, 1],
                        [0, 0, 0, 0, 0, 0]
                        ])
        B_1 = np.array([[0, 0], 
                        [1/R, 1/R],
                        [0, 0],
                        [-(1+1/R), -(1+1/R)],
                        [0, 0],
                        [1/R, 1/R]
                        ])
        A = np.linalg.inv(A_1).dot(A_2)
        B = np.linalg.inv(A_1).dot(B_1)
        Q = np.diag([1, 1, 10000, 100, 0, 0])
        R = np.array([[1, 0],
                      [0, 1]])
        print(f"A=\n{A}, B=\n{B}, Q=\n{Q}, R=\n{R}")
        K, S, E = control.lqr(A, B, Q, R)

        imu_quat_wxyz = self.mj_data.sensor("imu_quat").data.astype(np.double)  # w, x, y, z
        
        x0_1 = 0
        x0_2 = 0
        x0_3 = imu_quat_wxyz[2]
        x0_4 = 0
        x0_5 = imu_quat_wxyz[1]
        x0_6 = 0

        last_l_hip_ad = 0
        last_r_hip_ad = 0
        last_angle = 0
        frame_pos = 0

        start_time = self.mj_data.time
        while self.mj_data.time - start_time < sim_time:
            mj.mj_step(self.model, self.mj_data)
            imu_quat_wxyz = self.mj_data.sensor("imu_quat").data.astype(np.double)  # w, x, y, z
            angle_diff = imu_quat_wxyz[2] - last_angle
            last_angle = imu_quat_wxyz[2]
            frame_vel = self.mj_data.qvel[self.R_wheel_id[0]]
            frame_pos += frame_vel

            l_hip_ad, r_hip_ad = self.mj_data.qfrc_actuator[1+6], self.mj_data.qfrc_actuator[5+6]
            kp_hip_ad = 0.01
            kd_hip_ad = 0.01
            l_hip_ad_diff = l_hip_ad - last_l_hip_ad
            r_hip_ad_diff = r_hip_ad - last_r_hip_ad
            last_l_hip_ad = l_hip_ad
            last_r_hip_ad = r_hip_ad
            bias_hip_ad = kp_hip_ad * (l_hip_ad+r_hip_ad) + kd_hip_ad * (l_hip_ad_diff+r_hip_ad_diff)

            x_1, x_2, x_3, x_4, x_5, x_6 = frame_pos - x0_1, frame_vel - x0_2, imu_quat_wxyz[2] - x0_3, angle_diff - x0_4, imu_quat_wxyz[1] - x0_5, 0 - x0_6
            x = np.array([x_1, x_2, x_3, x_4, x_5, x_6])
            u = -K.dot(x)
            imu_quant_str = np.array2string(imu_quat_wxyz, precision=3, separator=',', suppress_small=True)
            if self.mj_data.time % 1  < 0.01 :
                print("----------------------------------")
                print(f"imu_quant_str={imu_quant_str}, \n bias_hip_ad={bias_hip_ad}")
                print(f"\nx={x}")   
            # 保持锁定关节的位置和速度
            for idx in range(12 + 4):
                torqe_kp, torqe_kd = 100.0, 1.0
                # if wheel actuator
                if idx in self.wheel_idx[2:]:        
                    self.mj_data.ctrl[idx] = u[0]
                # if leg actuator     
                elif idx in self.knee_idx[:2]:
                    self.mj_data.ctrl[idx] = torqe_kp * (
                        self.default_joint_pos[idx]
                        - self.mj_data.qpos[idx + Floating_base_pos_offset]
                    ) + torqe_kd * (0.0 - self.mj_data.qvel[idx + Floating_base_vel_offset])
                elif idx in self.hip_idx[:2]:
                    self.mj_data.ctrl[idx] = torqe_kp * (
                        self.default_joint_pos[idx]
                        - self.mj_data.qpos[idx + Floating_base_pos_offset]
                    ) + torqe_kd * (0.0 - self.mj_data.qvel[idx + Floating_base_vel_offset])
                else:
                    self.mj_data.ctrl[idx] = torqe_kp * (
                        self.default_joint_pos[idx]
                        - self.mj_data.qpos[idx + Floating_base_pos_offset]
                    ) + torqe_kd * (0 - self.mj_data.qvel[idx + Floating_base_vel_offset])
            self.render_points()
            self.viewer.sync()

        
                      
        

    def pid_control(self, sim_time=5):
        xangle_error_val = 0
        xangle_integral = 0
        last_xangle_error_diff = 0
        last_xangle_error_val = 0

        yangle_error_val = 0
        yangle_integral = 0
        last_yangle_error_val = 0
        last_yangle_error_diff = 0

        last_l_hip_ad = 0
        last_r_hip_ad = 0
        
        max_integral = 5  # 积分限幅
        start_time = self.mj_data.time
        while self.mj_data.time - start_time < sim_time:
            mj.mj_step(self.model, self.mj_data)
            imu_gyro = self.mj_data.sensor("imu_gyro").data.astype(np.double)
            imu_quat_wxyz = self.mj_data.sensor("imu_quat").data.astype(np.double)  # w, x, y, z
            imu_quat_xyzw = np.roll(imu_quat_wxyz, -1)
            imu_euler = Rotation.from_quat(imu_quat_xyzw).as_euler("xyz")
            imu_acc = self.mj_data.sensor("imu_acc").data.astype(np.double)
            imu_quant_str = np.array2string(imu_quat_wxyz, precision=3, separator=',', suppress_small=True)
            imu_gyro_str = np.array2string(imu_gyro, precision=3, separator=',', suppress_small=True)
            imu_euler_str = np.array2string(imu_euler, precision=3, separator=',', suppress_small=True)
            imu_acc_str = np.array2string(imu_acc, precision=3, separator=',', suppress_small=True)
            
            l_hip_ad, r_hip_ad = self.mj_data.qfrc_actuator[1+6], self.mj_data.qfrc_actuator[5+6]
            kp_hip_ad = 0.015
            kd_hip_ad = 0.001
            l_hip_ad_diff = l_hip_ad - last_l_hip_ad
            r_hip_ad_diff = r_hip_ad - last_r_hip_ad
            last_l_hip_ad = l_hip_ad
            last_r_hip_ad = r_hip_ad
            bias_hip_ad = kp_hip_ad * (l_hip_ad+r_hip_ad) + kd_hip_ad * (l_hip_ad_diff+r_hip_ad_diff)
            if self.mj_data.time % 1  < 0.01 :
                print("----------------------------------")
                print(f"imu_quant_str={imu_quant_str},\n imu_gyro={imu_gyro_str},\n imu_euler={imu_euler_str},\n imu_acc={imu_acc_str}")
                print("")
                print(f"self.mj_data.qfrc_actuator={self.mj_data.qfrc_actuator[1+6]}, self.mj_data.qfrc_actuator={self.mj_data.qfrc_actuator[5+6]}")
                print(f"bias_hip_ad={bias_hip_ad}")


            wheels_com, wheels_mass = self.wheels_com
            com, total_mass = self.com
            com2wheel_angle = compute_angle(com, wheels_com, axis="x")
            # NOTE:以质心与轮子质心夹角为目标，控制关节角度
            xangle_error_val = np.pi / 2 - com2wheel_angle #+ bias_hip_ad
            xangle_error_diff = xangle_error_val - last_xangle_error_val
            last_xangle_error_val = xangle_error_val
            xangle_error_diff = low_pass_filter(xangle_error_diff, last_xangle_error_diff, self.alpha)
            last_xangle_error_diff = xangle_error_diff
            xangle_integral += xangle_error_val
            # input(f"xangle_error_val={xangle_error_val}, xpos_error_val={xpos_error_val}, Press Enter to continue...")
            xangle_kp = 120
            xangle_ki = 0.5
            xangle_kd = 120
            x_sum_term = xangle_kp * xangle_error_val + xangle_ki * xangle_integral + xangle_kd * xangle_error_diff
            
            
             # NOTE:以质心与轮子质心y轴向夹角为目标，控制横向平衡
            com2wheel_yangle = compute_angle(com, wheels_com, axis="y")
            yangle_error_val = np.pi / 2 - com2wheel_yangle
            yangle_error_diff = yangle_error_val - last_yangle_error_val
            last_yangle_error_val = yangle_error_val
            yangle_error_diff = low_pass_filter(yangle_error_diff, last_yangle_error_diff, self.alpha)
            last_yangle_error_diff = yangle_error_diff
            yangle_integral += yangle_error_val
            yangle_integral = np.clip(yangle_integral, -max_integral, max_integral)
            yangle_kp = 0.1
            yangle_ki = 0
            yangle_kd = 0.1
            y_sum_term = yangle_kp * yangle_error_val + yangle_ki * yangle_integral + yangle_kd * yangle_error_diff
            r_l_flag = -1
            torqe_kp, torqe_kd = 100.0, 1.0
            # 保持锁定关节的位置和速度
            movetime = 10
            if self.mj_data.time < movetime/2:
                movement = self.mj_data.time
            elif self.mj_data.time <movetime:
                movement = movetime - self.mj_data.time
            else:
                movement = 0
            for idx in range(16):
                # if wheel actuator
                if idx in self.wheel_idx[2:]:
                    self.mj_data.ctrl[idx] = x_sum_term
                    self.error_list.append([0, yangle_error_val])
                
                elif idx in self.knee_idx[2:]:
                    self.mj_data.ctrl[idx] = torqe_kp * (
                        self.default_joint_pos[idx] + y_sum_term * r_l_flag
                        - self.mj_data.qpos[idx + Floating_base_pos_offset]
                    ) + torqe_kd * (0.0 - self.mj_data.qvel[idx + Floating_base_vel_offset])
                    r_l_flag *= -1
                # if leg actuator
                elif idx in self.knee_idx[:2]:
                    self.mj_data.ctrl[idx] = torqe_kp * (
                        self.default_joint_pos[idx] - movement*0.5
                        - self.mj_data.qpos[idx + Floating_base_pos_offset]
                    ) + torqe_kd * (0.0 - self.mj_data.qvel[idx + Floating_base_vel_offset])
                elif idx in self.hip_idx[:2]:
                    self.mj_data.ctrl[idx] = torqe_kp * (
                        self.default_joint_pos[idx] + movement*0.5
                        - self.mj_data.qpos[idx + Floating_base_pos_offset]
                    ) + torqe_kd * (0.0 - self.mj_data.qvel[idx + Floating_base_vel_offset])        
                else:
                    self.mj_data.ctrl[idx] = torqe_kp * (
                        self.default_joint_pos[idx]
                        - self.mj_data.qpos[idx + Floating_base_pos_offset]
                    ) + torqe_kd * (0 - self.mj_data.qvel[idx + Floating_base_vel_offset])
            self.render_points()
            self.viewer.sync()

    def render_points(self):
        com, _ = self.com
        wheels_com, _ = self.wheels_com
        self.com_geom_id = render_sphere(
            self.viewer, 
            com, 
            0.1, 
            np.array([1, 0, 0, 1]), 
            self.com_geom_id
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
        self.viewer.close()
        self.plot_list()

    def plot_list(self):
        plt.figure()
        plt.plot(self.x_pid)
        plt.legend(["p", "i", "d"])
        plt.savefig("./img_result/x_pid.png")
        plt.close()

        plt.figure()
        plt.plot(self.y_pid)
        plt.legend(["p", "i", "d"])
        plt.savefig("./img_result/y_pid.png")
        plt.close()

        plt.figure()
        plt.plot(self.error_list)
        plt.legend(["0", "error"])
        plt.savefig("./img_result/error.png")
        plt.close()

    @property
    def default_joint_pos(self):
        hip_ab = 0.0
        hip_ad = 1.2
        knee = -2.2
        default_joint_pos = np.array(
            [-hip_ab, -0.9*hip_ad, 0.5*knee, 0]
            + [hip_ab, -0.9*hip_ad, 0.5*knee, 0]
            + [-hip_ab, 2 * hip_ad, 0.7 * knee, 0]
            + [hip_ab, 2 * hip_ad, 0.7 * knee, 0]
        )
        return default_joint_pos
    @property
    def wheels_com(self):
        """calculate the center of mass (CoM) of the wheels in world frame."""
        RR_wheel_mass = self.model.body_mass[self.R_wheel_id[0]]
        RL_wheel_mass = self.model.body_mass[self.R_wheel_id[1]]
        wheels_mass = RR_wheel_mass + RL_wheel_mass
        RR_wheel_com = self.mj_data.subtree_com[self.R_wheel_id[0]]
        RL_wheel_com = self.mj_data.subtree_com[self.R_wheel_id[1]]
        wheels_com = (RR_wheel_mass * RR_wheel_com + RL_wheel_mass * RL_wheel_com) / (
            wheels_mass
        )
        return wheels_com, wheels_mass
    @property
    def com(self):
        """Calculate the center of mass (CoM) of the entire robot in world frame."""
        total_mass = 0.0
        com = np.zeros(3)
        for i in range(self.model.nbody):
            if i in self.R_wheel_id:
                continue
            body_mass = self.model.body_mass[i]
            body_com = self.mj_data.subtree_com[i]
            com += body_mass * body_com
            total_mass += body_mass
        com /= total_mass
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
            part_mass = self.model.body_mass[i]
            part_com = self.mj_data.subtree_com[i]
            d_square = np.dot(part_com - wheels_com, part_com - wheels_com)
            part_inertia = part_mass * d_square
            total_inertia += part_inertia
        return total_inertia

def low_pass_filter(new_value, prev_value, alpha):
    """
    低通滤波器
    """
    return alpha * new_value + (1 - alpha) * prev_value

def compute_angle(com, wheels_com, axis="x"):
    """
    计算质心与轮子质心的夹角
    """
    v = com - wheels_com
    if axis == "x":
        vx = np.array([abs(com[0] - wheels_com[0]), 0, 0])
    elif axis == "y":
        vx = np.array([0, abs(com[1] - wheels_com[1]), 0])
    v_length = np.linalg.norm(v) + 1e-6
    vx_length = np.linalg.norm(vx) + 1e-6
    dot_product = np.dot(v, vx)
    theta = np.arccos(dot_product / (v_length * vx_length))    
    return theta

def render_sphere(
        viewer,
        position: np.ndarray,
        diameter: float,
        color: np.ndarray,
        geom_id: int = -1,
    ) -> int:
    """
    Function to render a sphere in the Mujoco viewer.

    Args:
        viewer (Handle): The Mujoco viewer.
        position (np.ndarray): The position of the sphere.
        diameter (float): The diameter of the sphere.
        color (np.ndarray): The color of the sphere.
        geom_id (int, optional): The id of the geometry. Defaults to -1.
    Returns:
        int: The id of the geometry.
    """
    if geom_id < 0:
        # Instantiate a new geometry
        geom = mj.MjvGeom()
        geom.type = mj.mjtGeom.mjGEOM_SPHERE
        viewer.user_scn.ngeom += 1
        geom_id = viewer.user_scn.ngeom - 1

    geom = viewer.user_scn.geoms[geom_id]

    # Initialize the geometry
    mj.mjv_initGeom(
        geom,
        type=mj.mjtGeom.mjGEOM_SPHERE,
        size=np.asarray([diameter / 2] * 3),  # Radius is half the diameter
        mat=np.eye(3).flatten(),
        pos=position,
        rgba=color,
    )

    geom.category = mj.mjtCatBit.mjCAT_DECOR
    geom.segid = -1
    geom.objid = -1

    return geom_id


if __name__ == "__main__":
    dog = StandingDog()
    dog.lqr_two_wheeled_robot(sim_time=30)
    dog.close()
    
