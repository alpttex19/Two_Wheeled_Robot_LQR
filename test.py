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
            
            # imu_acc, imu_gyro, imu_quat, frame_lin_vel, frame_pos
            imu_acc = self.mj_data.sensor("imu_acc").data.astype(np.double)  # include gravity 9.81
            imu_gyro = self.mj_data.sensor("imu_gyro").data.astype(np.double)
            imu_quat_wxyz = self.mj_data.sensor("imu_quat").data.astype(np.double)  # w, x, y, z
            imu_quat_xyzw = np.roll(imu_quat_wxyz, -1)
            imu_euler = Rotation.from_quat(imu_quat_xyzw).as_euler("xyz")
            frame_vel = self.mj_data.sensor("frame_vel").data.astype(np.double)
            frame_pos = self.mj_data.sensor("frame_pos").data.astype(np.double)
            imu_quant_str = np.array2string(imu_quat_wxyz, precision=3, separator=',', suppress_small=True)
            imu_gyro_str = np.array2string(imu_gyro, precision=3, separator=',', suppress_small=True)
            imu_euler_str = np.array2string(imu_euler, precision=3, separator=',', suppress_small=True)
            imu_acc_str = np.array2string(imu_acc, precision=3, separator=',', suppress_small=True)
            if self.mj_data.time % 1  < 0.01 :
                print("----------------------------------")
                print(f"imu_quant_str={imu_quant_str},\n imu_gyro={imu_gyro_str},\n imu_euler={imu_euler_str},\n imu_acc={imu_acc_str}")

            torqe_kp, torqe_kd = 100.0, 1.0
            for idx in range(16):
                if idx<8:
                    pass
                else:
                    self.mj_data.ctrl[idx] = torqe_kp * (
                        self.default_joint_pos[idx]
                        - self.mj_data.qpos[idx + Floating_base_pos_offset]
                    ) + torqe_kd * (0.0 - self.mj_data.qvel[idx + Floating_base_vel_offset])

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
        hip_ad = 1.08
        knee = -2.16
        default_joint_pos = np.array(
            [-hip_ab, hip_ad, knee, 0]
            + [hip_ab, hip_ad, knee, 0]
            + [-hip_ab, 2 * hip_ad, 0.65 * knee, 0]
            + [hip_ab, 2 * hip_ad, 0.65 * knee, 0]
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
    dog.run(sim_time=30)
    dog.close()
    
