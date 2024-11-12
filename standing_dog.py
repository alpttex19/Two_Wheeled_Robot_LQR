import numpy as np
import mujoco as mj
import mujoco.viewer as mj_viewer
from scipy.spatial.transform import Rotation
import matplotlib.pyplot as plt
import mediapy as media
from loguru import logger
import control

from utils.KF import SensorFusionKalman
from utils.utils import compute_angle, render_sphere, plot_list, is_forward
from utils.key_board import control_car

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
        self.constant_buffers()
        self.reset()


    def constant_buffers(self):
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
        # 卡尔曼滤波算法
        self.sim_dt = self.model.opt.timestep
        self.kalman_filter = SensorFusionKalman(self.sim_dt)


    def set_viewer_camera(self, body_name="base_link"):
        self.viewer.cam.type = mj.mjtCamera.mjCAMERA_TRACKING
        self.viewer.cam.trackbodyid = mj.mj_name2id(self.model, mj.mjtObj.mjOBJ_BODY, body_name)

        # visualize contact
        with self.viewer.lock():
            self.viewer.user_scn.flags[mj.mjtRndFlag.mjRND_REFLECTION] = False
            self.viewer.user_scn.flags[mj.mjtRndFlag.mjRND_SHADOW] = False
            self.viewer.opt.flags[mj.mjtVisFlag.mjVIS_PERTFORCE] = True
            self.viewer.opt.flags[mj.mjtVisFlag.mjVIS_CONTACTPOINT] = True
            self.viewer.opt.flags[mj.mjtVisFlag.mjVIS_CONTACTFORCE] = True
            self.viewer.opt.frame=mj.mjtFrame.mjFRAME_WORLD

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

    
    def compute_feedback_k(self):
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
        A_11 = np.array([[1, 0],
                        [0, D*m+(2*J_d)/D+(D*J_w)/(r**2)]
                        ])
        
        A_2 = np.array([[0, 1, 0, 0],
                        [0, 0, 0, 0],
                        [0, 0, 0, 1],
                        [0, 0, M*g*L, 0]
                        ])
        A_22 = np.array([[0, 1],
                         [0, 0,]
                         ])
        B_1 = np.array([[0], 
                        [2/r],
                        [0],
                        [-2*(1+1/r)]
                        ])
        B_11 = np.array([[0],
                        [1/r]
                        ])
        A = np.linalg.inv(A_1).dot(A_2)
        B = np.linalg.inv(A_1).dot(B_1)
        Q = np.diag([1, 1000, 1000, 1000])
        R = np.array([[1]])
        K, S, E = control.lqr(A, B, Q, R)
        print(f"K={K}")
        
        A_d = np.linalg.inv(A_11).dot(A_22)
        B_d = np.linalg.inv(A_11).dot(B_11)
        Q_d = np.diag([100, 1])
        R_d = ([[1]])
        K_d, _ , _ = control.lqr(A_d, B_d, Q_d, R_d)
        print(A_d, B_d, K_d)
        return K, K_d
    
    def lqr_two_wheeled_robot(self, sim_time=5):
        """
        两轮平衡车模型，控制机器狗
        x1,x2,x3,x4, x5, x6分别为位置、速度、角度、角速度, 偏航角，偏航角速度
        """
        K, K_d = self.compute_feedback_k()
        # 用来画图
        angle_ls, angle_diff_ls, pos_ls, vel_ls = [], [], [], []
        last_angle_val, angle_integral = 0, 0
        last_yangle_val, yangle_integral = 0, 0
        last_zangle_val, zangle_integral = 0, 0
        last_speed = 0

        start_time = self.mj_data.time
        while self.mj_data.time - start_time < sim_time:
            mj.mj_step(self.model, self.mj_data)
            
            # 利用baselink中心与轮子质心的连线与z轴夹角作为目标角度
            angle_diff, angle_val, angle_integral = self.compute_angle_diff_inter(last_angle_val, angle_integral, axis="x")
            last_angle_val = angle_val

            # NOTE:以质心与轮子质心y轴向夹角为目标，控制横向平衡
            yangle_diff, yangle_val, yangle_integral = self.compute_angle_diff_inter(last_yangle_val, yangle_integral, "y")
            last_yangle_val = yangle_val
            
            yangle_kp = 0.1
            yangle_ki = 0
            yangle_kd = 0.001
            y_sum_term = yangle_kp * yangle_val + yangle_ki * yangle_integral + yangle_kd * yangle_diff
            
            # NOTE: 车的偏航角与偏航角速度
            zangle_diff, zangle_val, zangle_integral = self.compute_angle_diff_inter(last_zangle_val, zangle_integral, "z")
            last_zangle_val = zangle_val

            # 获取IMU数据，并转换为世界坐标系下的加速度和角速度
            imu_gyro, imu_quat_wxyz, imu_euler, imu_acc, frame_vel, frame_pos =  self.imu_data()

            # 轮子的速度
            wheel_vel = (0.0859/2)*(self.mj_data.qvel[11+6] + self.mj_data.qvel[15+6])/2
            wheel_pos = frame_pos[0]

            # 卡尔曼滤波
            self.kalman_filter.predict()
            self.kalman_filter.update(wheel_vel, angle_diff)
            estimated_state = self.kalman_filter.get_estimate()
            wheel_vel, angle_diff = estimated_state[0], estimated_state[1]

            # 添加列表，以备使用
            angle_ls.append(angle_val)
            angle_diff_ls.append(angle_diff)
            pos_ls.append(0)
            vel_ls.append(wheel_vel)

            # x_v, y_v = control_car(speed=last_speed, dt=self.sim_dt)
            # last_speed = x_v
            # x1,x2,x3,x4, x5, x6分别为位置、速度、角度、角速度
            x_1, x_2, x_3, x_4 = wheel_pos, wheel_vel, angle_val, angle_diff
            x = np.array([x_1, x_2, x_3, x_4])
            u = -K.dot(x)
            x_5, x_6 = zangle_val, zangle_diff
            x_d = np.array([x_5, x_6])
            u_d = -K_d.dot(x_d)
            # input(f"{u[0]}, {u_d[0]}")
            # input("----------------------------------")
            # 移动目标
            movetime = 0
            st_time = 4
            if self.mj_data.time-st_time < movetime/2 and self.mj_data.time-st_time>0:
                movement = self.mj_data.time-st_time
            elif self.mj_data.time-st_time <movetime and self.mj_data.time-st_time>0:
                movement = (movetime - (self.mj_data.time-st_time))
            else: 
                movement = 0
            # 保持锁定关节的位置和速度
            for idx in range(12 + 4):
                torqe_kp, torqe_kd = 100.0, 1.0
                # if wheel actuator
                if idx == self.wheel_idx[2]:        
                    self.mj_data.ctrl[idx] = u[0] - u_d[0]/2
                elif idx == self.wheel_idx[3]:        
                    self.mj_data.ctrl[idx] = u[0] + u_d[0]/2
                # 移动前髋关节
                elif idx in self.thigh_idx[:2]:
                    self.mj_data.ctrl[idx] = torqe_kp * (
                        self.default_joint_pos[idx] - 0.2*movement
                        - self.mj_data.qpos[idx + Floating_base_pos_offset]
                    ) + torqe_kd * (0.0 - self.mj_data.qvel[idx + Floating_base_vel_offset])
                # 移动前膝关节
                elif idx in self.knee_idx[:2]:
                    self.mj_data.ctrl[idx] = torqe_kp * (
                        self.default_joint_pos[idx] + 0.2*movement
                        - self.mj_data.qpos[idx + Floating_base_pos_offset]
                    ) + torqe_kd * (0.0 - self.mj_data.qvel[idx + Floating_base_vel_offset])
                # 移动后髋关节
                elif idx in self.thigh_idx[2:]:
                    self.mj_data.ctrl[idx] = torqe_kp * (
                        self.default_joint_pos[idx] + 0.2*movement
                        - self.mj_data.qpos[idx + Floating_base_pos_offset]
                    ) + torqe_kd * (0.0 - self.mj_data.qvel[idx + Floating_base_vel_offset])
                # 移动后膝关节
                elif idx == self.knee_idx[2]:
                    self.mj_data.ctrl[idx] = torqe_kp * (
                        self.default_joint_pos[idx] - y_sum_term - 0.2*movement
                        - self.mj_data.qpos[idx + Floating_base_pos_offset]
                    ) + torqe_kd * (0.0 - self.mj_data.qvel[idx + Floating_base_vel_offset])
                elif idx == self.knee_idx[3]:
                    self.mj_data.ctrl[idx] = torqe_kp * (
                        self.default_joint_pos[idx] + y_sum_term - 0.2*movement
                        - self.mj_data.qpos[idx + Floating_base_pos_offset]
                    ) + torqe_kd * (0.0 - self.mj_data.qvel[idx + Floating_base_vel_offset])
                # if leg actuator     
                else:
                    self.mj_data.ctrl[idx] = torqe_kp * (
                        self.default_joint_pos[idx]
                        - self.mj_data.qpos[idx + Floating_base_pos_offset]
                    ) + torqe_kd * (0 - self.mj_data.qvel[idx + Floating_base_vel_offset])
                  
            if not self.viewer.is_running():
                self.viewer.close
                break
            self.render_points()
            self.viewer.sync()
        plot_list(
                    data_ls=[pos_ls, vel_ls, angle_ls, angle_diff_ls[1:]],
                    data_name=["pos", "vel", "angle", "angle_vel"],
                    img_name="state"
        )

    def compute_angle_diff_inter(self, last_angle_val, angle_integral, axis="x"):
        if axis=='z':
            imu_quat_wxyz = self.mj_data.sensor("imu_quat").data.astype(np.double)  # w, x, y, z
            imu_quat_xyzw = np.roll(imu_quat_wxyz, -1)
            rotate_matrix = Rotation.from_quat(imu_quat_xyzw).as_matrix()
            new_v = rotate_matrix.dot(np.array([0, 0, -1]))
            new_v[2] = 0
            cos_theta = np.dot(new_v, np.array([1, 0, 0]))/np.linalg.norm(new_v)
            angle_val = np.arccos(cos_theta)
            angle_diff = (angle_val - last_angle_val)/self.sim_dt
            angle_integral += angle_val
            return angle_diff, angle_val, angle_integral
            

        wheels_com, _ = self.wheels_com
        com2wheel_angle = compute_angle(self.base_link_com, wheels_com, axis=axis)
        angle_val = np.pi / 2 - com2wheel_angle
        angle_diff = (angle_val - last_angle_val)/self.sim_dt
        angle_integral += angle_val
        return angle_diff, angle_val, angle_integral
    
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
        hip_ab = 0.0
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

if __name__ == "__main__":
    dog = StandingDog()
    dog.lqr_two_wheeled_robot(sim_time=60)
    dog.close()
    
