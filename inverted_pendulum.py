import numpy as np
import mujoco as mj
import mujoco.viewer as mj_viewer
from scipy.spatial.transform import Rotation
import matplotlib.pyplot as plt
import mediapy as media
from loguru import logger
import control

class InvertedPendulum:
    def __init__(self) -> None:   
        self.model = mj.MjModel.from_xml_path("./resources/pendulum/flat.xml")
        self.mj_data = mj.MjData(self.model)
        self.viewer = mj_viewer.launch_passive(
            self.model, self.mj_data, show_left_ui=False, show_right_ui=False
        )

        # visualize contact
        with self.viewer.lock():
            self.viewer.user_scn.flags[mj.mjtRndFlag.mjRND_REFLECTION] = False
            self.viewer.user_scn.flags[mj.mjtRndFlag.mjRND_SHADOW] = False
            self.viewer.opt.flags[mj.mjtVisFlag.mjVIS_PERTFORCE] = True
            self.viewer.opt.flags[mj.mjtVisFlag.mjVIS_CONTACTPOINT] = True
            self.viewer.opt.flags[mj.mjtVisFlag.mjVIS_CONTACTFORCE] = True
            # self.viewer.opt.frame=mj.mjtFrame.mjFRAME_WORLD
        self.reset()

    def reset(self):
        self.mj_data.qpos[:] = [0, 0]
        self.mj_data.qvel[:] = [0, 0]
        mj.mj_forward(self.model, self.mj_data)

    def run(self, sim_time=5):
        start_time = self.mj_data.time
        for idx in range(self.model.nbody):
            body_name = mj.mj_id2name(self.model, mj.mjtObj.mjOBJ_BODY, idx)
            print(f"body_name={body_name}, body_mass={self.model.body_mass[idx]}")


        while self.mj_data.time - start_time < sim_time:
            mj.mj_step(self.model, self.mj_data)
            import time
            time.sleep(0.01)
            self.viewer.sync()

    
    def lqr_control(self, sim_time=5):
        """
        将轮足机器人假设为一阶倒立摆，利用lqr控制轮足机器人
        x1,x2,x3,x4分别为位置、速度、角度、角速度
        """
        com, total_mass = self.com
        wheels_com, wheels_mass = self.wheels_com
        # 质心与两个轮子中心的距离
        d = np.linalg.norm(com- wheels_com)
        # 小车的质量
        M = self.model.body_mass[mj.mj_name2id(self.model, mj.mjtObj.mjOBJ_BODY, "cart")]
        # 机器狗的质量
        m = self.model.body_mass[mj.mj_name2id(self.model, mj.mjtObj.mjOBJ_BODY, "pole")]
        b_1 = 0.02 #轮子滚动阻尼
        b_2 = 0.2 # frictionloss="0.2"
        I = self.robot_inertia #TODO 机器狗的转动惯量不确定是否正确
        print(f"I={I}")
        g = self.model.opt.gravity[2]

        N = (M+m)*(I +m*(d**2)) - (m**2)*(d**2)

        A = np.array([[0, 1, 0, 0],
                      [0, -(I + m*(d**2))*b_1/N, -(m**2)*(d**2)*g/N, b_2*m*d/N],
                      [0, 0, 0, 1],
                      [0, m*d*b_1/N, (M+m)*m*g*d/N, -b_2*(M+m)/N]])
        B = np.array([[0], [(I + m*(d**2))/N], [0], [-m*d/N]])/0.0859 # NOTE: 力到电机扭矩的转换关系 
        C = np.array([[1, 0, 0, 0],
                      [0, 0, 1, 0]])
        D = np.array([[0], [0]])

        Q = np.diag([0, 0, 1000000, 1000])
        R = np.array([[1]])
        K, S, E = control.lqr(A, B, Q, R)
        print(f"K={K}, \nS={S}, \nE={E}")
        last_vertical_angle = 0
        start_time = self.mj_data.time
        while self.mj_data.time - start_time < sim_time:
            mj.mj_step(self.model, self.mj_data)

            self.imu_gyro = self.mj_data.sensor("imu_gyro").data.astype(np.double)
            self.imu_quat_wxyz = self.mj_data.sensor("imu_quat").data.astype(np.double)  # w, x, y, z
            imu_quat_xyzw = np.roll(self.imu_quat_wxyz, -1)
            self.imu_euler = Rotation.from_quat(imu_quat_xyzw).as_euler("xyz")
            # input(f"imu_euler={self.imu_euler}, imu_gyro={self.imu_gyro}")

            com, total_mass = self.com
            wheels_com, wheels_mass = self.wheels_com
            com2wheel_angle = compute_angle(com, wheels_com)
            vertical_angle = np.pi / 2 - com2wheel_angle - 0.075
            vertical_angle_diff = vertical_angle - last_vertical_angle
            last_vertical_angle = vertical_angle
            x_1, x_2, x_3, x_4 = com[0], self.mj_data.qvel[0], self.imu_euler[0], self.imu_gyro[1]
            x = np.array([x_1, x_2, x_3, x_4])
            print(f"x={x}")
            # 保持锁定关节的位置和速度
            for idx in range(12 + 4):
                # if wheel actuator
                if idx in self.wheel_idx[2:]:        
                    u = -K.dot(x)
                    # print(f"u={u}")
                    self.mj_data.ctrl[idx] = u[0]
                # if leg actuator
                else:
                    xpos_kp, xpos_kd = 100.0, 1.0
                    self.mj_data.ctrl[idx] = xpos_kp * (
                        self.default_joint_pos[idx]
                        - self.mj_data.qpos[idx + Floating_base_pos_offset]
                    ) + xpos_kd * (0 - self.mj_data.qvel[idx + Floating_base_vel_offset])
            self.render_points()
            self.viewer.sync()

    @property
    def com(self):
        """
        计算质心
        """
        total_mass = 0
        for idx in self.model.nbody:
            total_mass += self.model.body_mass[idx]

if __name__ == "__main__":
    pendulum = InvertedPendulum()
    pendulum.run(sim_time=10)