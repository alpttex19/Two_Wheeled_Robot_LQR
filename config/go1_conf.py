import numpy as np
from .robot_conf import Robot_Conf

class Go1_Conf(Robot_Conf):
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
    
