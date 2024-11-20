import numpy as np


class Robot_Conf:
    wheel_idx = np.array([3, 7, 11, 15]) # 轮子
    knee_idx =  np.array([2, 6, 10, 14]) # 膝关节
    thigh_idx = np.array([1, 5, 9, 13]) # 髋关节
    hip_idx   = np.array([0, 4, 8, 12]) # 胯关节
    leg_idx = np.array([0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14])
    Front_link_idx = np.array([0,   3, 4, 5,   7, 8, 9])

    wheel_radius = 0.0859/2