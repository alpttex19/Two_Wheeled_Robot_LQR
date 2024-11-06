import numpy as np
import mujoco as mj
import mujoco.viewer as mj_viewer
from scipy.spatial.transform import Rotation
import matplotlib.pyplot as plt
import mediapy as media
from loguru import logger
import control

from KF import SensorFusionKalman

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
        self.thigh_idx = [1, 5, 9, 13] # 髋关节
        self.Front_link_idx = [0,   3, 4, 5,   7, 8, 9]
        self.base_link_com = self.mj_data.subtree_com[1] # 0是世界，1是base_link
        self.base_link_mass = self.model.body_mass[1]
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
        self.mj_data.qpos[0:3] = [0, 0, 0.59]
        self.mj_data.qpos[3:7] = [ 0.707, 0, -0.707, 0]
        self.mj_data.qpos[7:] = self.default_joint_pos.copy()
        mj.mj_step(self.model, self.mj_data)

    def run(self, sim_time=5):
        start_time = self.mj_data.time

        while self.mj_data.time - start_time < sim_time:
            # mj.mj_step(self.model, self.mj_data)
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
        # 机器狗的质量(不包括两个上肢的质量)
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
            vertical_angle_diff, vertical_angle, _ = self.compute_angle_diff_inter(last_vertical_angle, 0, axis="x")
            last_vertical_angle = vertical_angle
            x_1, x_2, x_3, x_4 = com[0], self.mj_data.qvel[0], vertical_angle, vertical_angle_diff
            x = np.array([x_1, x_2, x_3, x_4])
            u = -K.dot(x)
            # 保持锁定关节的位置和速度
            for idx in range(12 + 4):
                torqe_kp, torqe_kd = 100.0, 1.0
                # if wheel actuator
                if idx in self.wheel_idx[2:]:        
                    self.mj_data.ctrl[idx] = u[0]
                # if leg actuator     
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
        L = np.linalg.norm(self.base_link_com - wheels_com)
        # 轮子半径
        r = 0.0859/2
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
        print(f"L={L}, R={r}, D={D}, M={M}, m={m}, g={g}, J_w={J_w}, J_p={J_p}, J_d={J_d}")
        """
            A_1 * x_diff = A_2 * x + B_1 * u
            x_diff = A_1^(-1) * A_2 * x + A_1^(-1) * B_1 * u
        """

        A_1 = np.array([[1, 0, 0, 0],
                        [0, M+2*m+2*J_w/r**2, 0, M*L],
                        [0, 0, 1, 0],
                        [0, -2*L*(m+J_w/r**2), 0, J_p],
                        ])
        A_2 = np.array([[0, 1, 0, 0],
                        [0, 0, 0, 0],
                        [0, 0, 0, 1],
                        [0, 0, M*g*L, 0],
                        ])
        B_1 = np.array([[0, 0], 
                        [1/r, 1/r],
                        [0, 0],
                        [-(1+1/r), -(1+1/r)]
                        ])
        A = np.linalg.inv(A_1).dot(A_2)
        B = np.linalg.inv(A_1).dot(B_1)
        Q = np.diag([1, 1000, 1000, 1000])
        R = np.array([[1, 0],
                      [0, 1]])
        K, S, E = control.lqr(A, B, Q, R)
        print(f"K={K}")
        # 卡尔曼滤波算法
        dt = self.model.opt.timestep
        kalman_filter = SensorFusionKalman(dt)
        # 用来画图
        angle_ls, angle_diff_ls, pos_ls, vel_ls = [], [], [], []
        last_angle_val, angle_integral, imu_last_angle_val = 0, 0, 0
        start_time = self.mj_data.time
        while self.mj_data.time - start_time < sim_time:
            mj.mj_step(self.model, self.mj_data)
            # 通过上肢的力矩计算需要倾斜的角度
            upper_torque = (self.mj_data.ctrl[self.thigh_idx[0]] + self.mj_data.ctrl[self.thigh_idx[1]])
            g_vertic2body = upper_torque / L
            delta_theta = np.arcsin(g_vertic2body / (self.base_link_mass*g))
            delta_theta = np.clip(delta_theta, -np.pi/2, np.pi/2)
            # input(f"{upper_torque}, {g_vertic2body}, {self.base_link_mass*g}, {delta_theta}")
            
            # 利用baselink中心与轮子质心的连线与z轴夹角作为目标角度
            angle_diff, angle_val, angle_integral = self.compute_angle_diff_inter(last_angle_val, angle_integral, axis="x")
            last_angle_val = angle_val
            angle_diff = angle_diff/dt   

            # 获取IMU数据，并转换为世界坐标系下的加速度和角速度
            imu_gyro, imu_quat_wxyz, imu_euler, imu_acc, frame_vel, frame_pos =  self.imu_data()
            
            imu_quat_xyzw = np.roll(imu_quat_wxyz, -1)
            yaw_R = Rotation.from_quat(imu_quat_xyzw).as_matrix()
            world_imu_acc = np.dot(yaw_R, imu_acc)
            horizonal_acc = np.clip(world_imu_acc[0], -g, g)
            theta = np.arcsin(horizonal_acc/g)
            world_imu_gyro = np.dot(yaw_R, imu_gyro)
                    
            # 使用倾角仪的测量值
            abs_angle_val = abs(np.pi/2 - abs(imu_euler[1]))
            if is_forward(imu_quat_wxyz):
                imu_angle_val = abs_angle_val
            else :
                imu_angle_val = - abs_angle_val
            imu_angle_diff = (imu_angle_val - imu_last_angle_val)/dt
            imu_last_angle_val = imu_angle_val
            
            angle_val, angle_diff = angle_val, angle_diff

            # 轮子的速度
            wheel_vel = r*(self.mj_data.qvel[11+6] + self.mj_data.qvel[15+6])/2
            wheel_pos = frame_pos[0]-L*np.sin(angle_val)

            # 卡尔曼滤波
            kalman_filter.predict()
            kalman_filter.update(wheel_vel, angle_diff)
            estimated_state = kalman_filter.get_estimate()
            wheel_vel, angle_diff = estimated_state[0], estimated_state[1]

            # 添加列表，以备使用
            angle_ls.append(imu_angle_val)
            angle_diff_ls.append(imu_angle_diff)
            pos_ls.append(0)
            vel_ls.append(wheel_vel)
            # x1,x2,x3,x4, x5, x6分别为位置、速度、角度、角速度
            x_1, x_2, x_3, x_4 = wheel_pos, wheel_vel, angle_val, angle_diff
            x = np.array([x_1, x_2, x_3, x_4])
            u = -K.dot(x)
            # input("----------------------------------")
            # print(f"K={K[0]},\nu={u}, \nx={x}\n")
            # 移动前肢
            movetime = 6
            st_time = 4
            if self.mj_data.time-st_time < movetime/2 and self.mj_data.time-st_time>0:
                movement = self.mj_data.time-st_time
            elif self.mj_data.time-st_time <movetime and self.mj_data.time-st_time>0:
                movement = 20*(movetime - (self.mj_data.time-st_time))
            else: 
                movement = 0
            # 保持锁定关节的位置和速度
            for idx in range(12 + 4):
                torqe_kp, torqe_kd = 100.0, 1.0
                # if wheel actuator
                if idx in self.wheel_idx[2:]:        
                    self.mj_data.ctrl[idx] = u[0]
                # 移动前髋关节
                elif idx in self.thigh_idx[:2]:
                    self.mj_data.ctrl[idx] = torqe_kp * (
                        self.default_joint_pos[idx] - 0.0*movement
                        - self.mj_data.qpos[idx + Floating_base_pos_offset]
                    ) + torqe_kd * (0.0 - self.mj_data.qvel[idx + Floating_base_vel_offset])
                # 移动前膝关节
                elif idx in self.knee_idx[:2]:
                    self.mj_data.ctrl[idx] = torqe_kp * (
                        self.default_joint_pos[idx] + 0.0*movement
                        - self.mj_data.qpos[idx + Floating_base_pos_offset]
                    ) + torqe_kd * (0.0 - self.mj_data.qvel[idx + Floating_base_vel_offset])
                # 移动后髋关节
                elif idx in self.knee_idx[2:]:
                    self.mj_data.ctrl[idx] = torqe_kp * (
                        self.default_joint_pos[idx] - 0.4*movement
                        - self.mj_data.qpos[idx + Floating_base_pos_offset]
                    ) + torqe_kd * (0.0 - self.mj_data.qvel[idx + Floating_base_vel_offset])
                # 移动后膝关节
                elif idx in self.knee_idx[2:]:
                    self.mj_data.ctrl[idx] = torqe_kp * (
                        self.default_joint_pos[idx] + 0.4*movement
                        - self.mj_data.qpos[idx + Floating_base_pos_offset]
                    ) + torqe_kd * (0.0 - self.mj_data.qvel[idx + Floating_base_vel_offset])
                # if leg actuator     
                else:
                    self.mj_data.ctrl[idx] = torqe_kp * (
                        self.default_joint_pos[idx]
                        - self.mj_data.qpos[idx + Floating_base_pos_offset]
                    ) + torqe_kd * (0 - self.mj_data.qvel[idx + Floating_base_vel_offset])
                  
            self.render_points()
            self.viewer.sync()
        plot_list(
                [pos_ls, vel_ls, angle_ls, angle_diff_ls[1:]],# , imu_angle_val_ls, imu_angle_diff_ls[1:]
                ["pos", "vel", "angle", "angle_vel"] # , "imu_angle", "imu_angle_vel"
        )

    def pid_control(self, sim_time=5):
        xangle_integral = 0
        last_xangle_error_val = 0

        yangle_integral = 0
        last_yangle_error_val = 0

        last_l_hip_ad = 0
        last_r_hip_ad = 0
        
        start_time = self.mj_data.time
        while self.mj_data.time - start_time < sim_time:
            mj.mj_step(self.model, self.mj_data)
            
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
                print(f"self.mj_data.qfrc_actuator={self.mj_data.qfrc_actuator[1+6]}, self.mj_data.qfrc_actuator={self.mj_data.qfrc_actuator[5+6]}")
                print(f"bias_hip_ad={bias_hip_ad}")

            # NOTE:以质心与轮子质心夹角为目标，控制前后平衡
            
            xangle_error_diff, xangle_error_val, xangle_integral = self.compute_angle_diff_inter(last_xangle_error_val, xangle_integral, "x")
            last_xangle_error_val = xangle_error_val
            # input(f"xangle_error_val={xangle_error_val}, xpos_error_val={xpos_error_val}, Press Enter to continue...")
            xangle_kp = 120
            xangle_ki = 0.5
            xangle_kd = 120
            x_sum_term = xangle_kp * xangle_error_val + xangle_ki * xangle_integral + xangle_kd * xangle_error_diff
            
            
             # NOTE:以质心与轮子质心y轴向夹角为目标，控制横向平衡
            yangle_error_diff, yangle_error_val, yangle_integral = self.compute_angle_diff_inter(last_yangle_error_val, yangle_integral, "y")
            last_yangle_error_val = yangle_error_val
            
            yangle_kp = 0.1
            yangle_ki = 0
            yangle_kd = 0.1
            y_sum_term = yangle_kp * yangle_error_val + yangle_ki * yangle_integral + yangle_kd * yangle_error_diff
            r_l_flag = -1
            torqe_kp, torqe_kd = 100.0, 1.0
            # 保持锁定关节的位置和速度
            movetime = 0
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
                elif idx in self.thigh_idx[:2]:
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
    
    def compute_angle_diff_inter(self, last_xangle_error_val, xangle_integral, axis="x"):
        wheels_com, _ = self.wheels_com
        com, _ = self.com
        com2wheel_angle = compute_angle(self.base_link_com, wheels_com, axis=axis)
        xangle_error_val = np.pi / 2 - com2wheel_angle
        xangle_error_diff = xangle_error_val - last_xangle_error_val
        last_xangle_error_val = xangle_error_val
        xangle_integral += xangle_error_val

        return xangle_error_diff, xangle_error_val, xangle_integral
    
    def imu_data(self):
        """
            return: imu_gyro, imu_quat_wxyz, imu_euler, imu_acc, frame_vel, frame_pos
        """
        imu_gyro = self.mj_data.sensor("imu_gyro").data.astype(np.double)
        imu_quat_wxyz = self.mj_data.sensor("imu_quat").data.astype(np.double)  # w, x, y, z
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

    @property
    def default_joint_pos(self):
        hip_ab = 0.1
        hip_ad = 1.08
        knee = -2.2
        default_joint_pos = np.array(
            [-hip_ab, hip_ad, 1.1*knee, 0]
            + [hip_ab, hip_ad, 1.1*knee, 0]
            + [-hip_ab, 2.3 * hip_ad, 0.7 * knee, 0]
            + [hip_ab, 2.3 * hip_ad, 0.7 * knee, 0]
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
            if i in self.Front_link_idx:
                continue
            body_mass = self.model.body_mass[i]
            body_com = self.mj_data.subtree_com[i]
            bode_name = mj.mj_id2name(self.model, mj.mjtObj.mjOBJ_BODY, i)
            # print(f"body_name{bode_name}")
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
            if i in self.Front_link_idx:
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

def plot_list(data_ls:list, data_name:list):
    for data, name in zip(data_ls, data_name):
        plt.plot(data, label=f"{name}")
    plt.xlabel('Time')
    plt.ylabel('Value')
    plt.legend()
    plt.savefig("./img_result/imu_acc_gyro.png")

def is_forward(quat):
    r = Rotation.from_quat(quat)
    direction_vector = r.apply([1, 0, 0])  # 计算前向向量
    if direction_vector[0]>0:
        # print("前倒")
        return True
    else:
        # print("后倒")
        return False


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
    dog.lqr_two_wheeled_robot(sim_time=20)
    dog.close()
    
