import numpy as np
from .robot_conf import Robot_Conf


class Wf_Tron1a_Conf:
    robot_model = "wf_tron1a"
    xml_path = "./resources/wf_tron1a/xml/robot.xml"
    base_body_name = "base_Link"
    wheel_name = ["wheel_R_Link", "wheel_L_Link"]
    wheel_idx = np.array([3, 7])  # 轮子
    knee_idx = np.array([2, 6])  # 膝关节
    thigh_idx = np.array([1, 5])  # 髋关节
    hip_idx = np.array([0, 4])  # 胯关节
    leg_idx = np.array([0, 1, 2, 4, 5, 6])
    Front_link_idx = np.array([])

    r = 0.127
    base_pos = np.array([0, 0, 0.85])
    base_quat = np.array([1, 0, 0, 0])

    default_joint_pos = np.array([0.0, 0.15, 0.3, 0.0, 0.0, -0.15, -0.3, 0.0])
