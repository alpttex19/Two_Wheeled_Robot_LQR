import numpy as np
from .robot_conf import Robot_Conf

class Go1_Conf(Robot_Conf):
    base_pos =  np.array([0, 0, 0.60])
    base_quat = np.array([0.707, 0, -0.707, 0])

    r = 0.075  # wheel radius
    
    hip_ab = 0.0
    hip_ad = 1.08
    knee = -2.2
    default_joint_pos = np.array(
          [-hip_ab, hip_ad, 1.1*knee, 0]
        + [ hip_ab, hip_ad, 1.1*knee, 0]
        + [-hip_ab, 2.3 * hip_ad, 0.7 * knee, 0]
        + [ hip_ab, 2.3 * hip_ad, 0.7 * knee, 0]
    )
    hip_pos_base_frame = np.array(object=[[+0.1881, -0.04675, 0.0],
                                          [+0.1881, +0.04675, 0.0],
                                          [-0.1881, -0.04675, 0.0],
                                          [-0.1881, +0.04675, 0.0]], dtype=np.float32)
    l1 = np.array(object=[-1.0, 1.0, -1.0, 1.0], dtype=np.float32) * 0.05  # hip link length