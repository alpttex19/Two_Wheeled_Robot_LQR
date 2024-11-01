import numpy as np
from scipy.spatial.transform import Rotation as R

def quaternion_to_euler(quat):
    r = R.from_quat(quat)
    euler = r.as_euler('xyz', degrees=True)
    return euler

def get_direction_vector(quat):
    r = R.from_quat(quat)
    direction_vector = r.apply([1, 0, 0])  # 计算前向向量
    return direction_vector

# 示例四元数
quat = [0.707, 0, -0.507, 0]

# 转换为欧拉角
euler_angles = quaternion_to_euler(quat)
print("欧拉角:", euler_angles)

# 计算方向向量
direction_vector = get_direction_vector(quat)
print("方向向量:", direction_vector)

# 判断前倒或后倒
if direction_vector[0] > 0:
    print("前倒")
else:
    print("后倒")