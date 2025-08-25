import mujoco as mj
import numpy as np
import matplotlib.pyplot as plt
import time
import matplotlib.pyplot as plt
import matplotlib.animation as animation

from scipy.spatial.transform import Rotation


def low_pass_filter(new_value, prev_value, alpha):
    """
    低通滤波器
    """
    return alpha * new_value + (1 - alpha) * prev_value


def plot_list(data_ls: list, data_name: list, img_name: str):
    for data, name in zip(data_ls, data_name):
        plt.plot(data, label=f"{name}")
    plt.xlabel("Time")
    plt.ylabel("Value")
    plt.legend()
    plt.savefig(f"./img_result/{img_name}.png")


# 绘图线程
def oscilloscope(data_queue, n_data):
    """
    用来实时画出状态变量的函数，
    params:
        date_queue存储数据的队列
        n_data每一个数据的长度
    """
    # 初始化绘图
    fig, ax = plt.subplots()
    x_data = []
    y_data = [[] for _ in range(n_data)]  # 初始化 y_data 列表，包含 n_data 个子列表
    lines = [ax.plot([], [], lw=2, label=i)[0] for i in ["yaw_rate", "yaw_cmd_rate"]]
    ax.set_xlim(0, 10)  # 显示10秒的时间窗口
    ax.set_ylim(-3.2, 3.2)
    ax.legend()

    # 更新绘图函数
    def update(frame):
        nonlocal x_data, y_data
        while not data_queue.empty():
            y = data_queue.get()  # 从队列中获取数据
            x_data.append(time.time())  # 时间戳
            for i in range(n_data):
                y_data[i].append(y[i])
            # 保持时间窗口
            if len(x_data) > 1 and x_data[-1] - x_data[0] > 10:
                x_data.pop(0)
                for i in range(n_data):
                    y_data[i].pop(0)

        for i in range(n_data):
            lines[i].set_data([t - x_data[0] for t in x_data], y_data[i])
        return lines

    # 使用动画更新图像
    ani = animation.FuncAnimation(
        fig, update, blit=True, interval=50, cache_frame_data=False
    )
    plt.show()


def is_forward(quat):
    r = Rotation.from_quat(quat)
    direction_vector = r.apply([1, 0, 0])  # 计算前向向量
    if direction_vector[0] > 0:
        # print("前倒")
        return True
    else:
        # print("后倒")
        return False


def compute_angle(com, RR_wheel_com, RL_wheel_com, axis="x"):
    """
    计算质心与轮子质心的夹角
    """
    AB = np.array(RR_wheel_com) - np.array(com)
    AC = np.array(RL_wheel_com) - np.array(com)
    robot_normal = np.cross(AC, AB)
    horizontal_normal = np.array([0, 0, 1])
    if axis == "x":
        cos_theta = np.dot(robot_normal, horizontal_normal) / (
            np.linalg.norm(robot_normal) * np.linalg.norm(horizontal_normal)
        )
        theta = np.arccos(cos_theta)
        return theta
    elif axis == "y":
        intersec_normal = np.cross(robot_normal, horizontal_normal)
        robot_yvertical = com - (RR_wheel_com + RL_wheel_com) / 2
        cos_theta = np.dot(intersec_normal, robot_yvertical) / (
            np.linalg.norm(intersec_normal) * np.linalg.norm(robot_yvertical)
        )
        theta = np.arccos(cos_theta)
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
