import mujoco as mj
import numpy as np
import matplotlib.pyplot as plt
import mediapy as media

from scipy.spatial.transform import Rotation

def low_pass_filter(new_value, prev_value, alpha):
    """
    低通滤波器
    """
    return alpha * new_value + (1 - alpha) * prev_value

def plot_list(data_ls:list, data_name:list, img_name:str):
    for data, name in zip(data_ls, data_name):
        plt.plot(data, label=f"{name}")
    plt.xlabel('Time')
    plt.ylabel('Value')
    plt.legend()
    plt.savefig(f"./img_result/{img_name}.png")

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