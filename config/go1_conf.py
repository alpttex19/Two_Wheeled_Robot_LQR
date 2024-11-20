import numpy as np


class Robot_Conf:

    wheel_idx = np.array([3, 7, 11, 15]) # 轮子
    knee_idx =  np.array([2, 6, 10, 14]) # 膝关节
    thigh_idx = np.array([1, 5, 9, 13]) # 髋关节
    hip_idx   = np.array([0, 4, 8, 12]) # 胯关节
    Front_link_idx = np.array([0,   3, 4, 5,   7, 8, 9])

    wheel_radius = 0.0859/2

    base_pos =  np.array([0, 0, 0.60])
    base_quat = np.array([0.707, 0, -0.707, 0])
    
    hip_ab = 0.0
    hip_ad = 1.08
    knee = -2.2
    default_joint_pos = np.array(
          [-hip_ab, hip_ad, 1.1*knee, 0]
        + [ hip_ab, hip_ad, 1.1*knee, 0]
        + [-hip_ab, 2.3 * hip_ad, 0.7 * knee, 0]
        + [ hip_ab, 2.3 * hip_ad, 0.7 * knee, 0]
    )
    
