"""
isaacgym中, 欧拉角为依次绕ZYX固定轴(XYZ中间轴)旋转, 此代码中有关欧拉角的部分均遵循此规则
"""


import csv
import os
from collections import defaultdict
import matplotlib.pyplot as plt
import numpy as np



def quat_to_rot_mat(q):
    """
    从四元数到旋转矩阵. N这个维度可以不存在
    :param q: ndarray, (N, 4), x, y, z, w
    :return: ndarray, (N, 3, 3)
    """
    num_dim = len(q.shape)
    if num_dim == 1:
        q = q[np.newaxis, :]
    x, y, z, w = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    Nq = w * w + x * x + y * y + z * z
    s = 2.0 / Nq
    X, Y, Z = x * s, y * s, z * s
    wX, wY, wZ = w * X, w * Y, w * Z
    xX, xY, xZ = x * X, x * Y, x * Z
    yY, yZ = y * Y, y * Z
    zZ = z * Z
    rotation_matrix = np.stack([np.stack([1.0 - (yY + zZ), xY - wZ, xZ + wY], axis=-1),
                                np.stack([xY + wZ, 1.0 - (xX + zZ), yZ - wX], axis=-1),
                                np.stack([xZ - wY, yZ + wX, 1.0 - (xX + yY)], axis=-1)], axis=-2)
    return rotation_matrix if num_dim == 2 else rotation_matrix[0, :, :]


def quat_rotate(q, v):
    """
    按四元数对向量做旋转. N这个维度可以不存在
    :param q: ndarray, (N, 4), x, y, z, w
    :param v: ndarray, (N, 3)
    :return: ndarray, (N, 3)
    """
    assert len(q.shape) == len(v.shape)
    num_dim = len(q.shape)
    if num_dim == 1:
        q, v = q[np.newaxis, :], v[np.newaxis, :]
    shape = q.shape
    q_w = q[:, -1]
    q_vec = q[:, :3]
    a = v * (2.0 * q_w ** 2 - 1.0)[..., np.newaxis]
    b = np.cross(q_vec, v, axis=-1) * q_w[..., np.newaxis] * 2.0
    c = q_vec * np.matmul(q_vec.reshape((shape[0], 1, 3)), v.reshape((shape[0], 3, 1)))[..., 0] * 2.0
    return a + b + c if num_dim == 2 else (a + b + c)[0, :]


def quat_rotate_inverse(q, v):
    """
    按四元数对向量做反旋转. N这个维度可以不存在
    :param q: ndarray, (N, 4), x, y, z, w
    :param v: ndarray, (N, 3)
    :return: ndarray, (N, 3)
    """
    assert len(q.shape) == len(v.shape)
    num_dim = len(q.shape)
    if num_dim == 1:
        q, v = q[np.newaxis, :], v[np.newaxis, :]
    shape = q.shape
    q_w = q[:, -1]
    q_vec = q[:, :3]
    a = v * (2.0 * q_w ** 2 - 1.0)[..., None]
    b = np.cross(q_vec, v, axis=-1) * q_w[..., None] * 2.0
    c = q_vec * \
        np.matmul(q_vec.reshape(shape[0], 1, 3), v.reshape(
            shape[0], 3, 1))[..., 0] * 2.0
    return a - b + c if num_dim == 2 else (a - b + c)[0, :]


def copy_sign(a, b):
    """
    做一个shape与b相同的, 元素全为±a的ndarray, 幅值从a拿, 符号从b拿
    :param a: float
    :param b: ndarray
    :return: ndarray
    """
    a = np.array(a).repeat(b.shape[0])
    return np.abs(a) * np.sign(b)


def quat_to_rpy(q):
    """
    从四元数到欧拉角. N这个维度可以不存在
    :param q: ndarray, (N, 4), x, y, z, w
    :return: ndarray, (N, 3)
    """
    num_dim = len(q.shape)
    if num_dim == 1:
        q = q[np.newaxis, :]
    qx, qy, qz, qw = 0, 1, 2, 3

    # roll (x-axis rotation)
    sinr_cosp = 2.0 * (q[:, qw] * q[:, qx] + q[:, qy] * q[:, qz])
    cosr_cosp = (q[:, qw] * q[:, qw]
                 - q[:, qx] * q[:, qx]
                 - q[:, qy] * q[:, qy]
                 + q[:, qz] * q[:, qz])
    roll = np.arctan2(sinr_cosp, cosr_cosp)

    # pitch (y-axis rotation)
    sinp = 2.0 * (q[:, qw] * q[:, qy] - q[:, qz] * q[:, qx])
    pitch = np.where(np.greater_equal(np.abs(sinp), 1), copy_sign(np.pi / 2.0, sinp), np.arcsin(sinp))

    # yaw (z-axis rotation)
    siny_cosp = 2.0 * (q[:, qw] * q[:, qz] + q[:, qx] * q[:, qy])
    cosy_cosp = (q[:, qw] * q[:, qw]
                 + q[:, qx] * q[:, qx]
                 - q[:, qy] * q[:, qy]
                 - q[:, qz] * q[:, qz])
    yaw = np.arctan2(siny_cosp, cosy_cosp)

    rpy = np.stack([roll % (2 * np.pi), pitch % (2 * np.pi), yaw % (2 * np.pi)], axis=1)

    return rpy if num_dim == 2 else rpy[0, :]


def quat_mul(a, b):
    """
    四元数乘法. N这个维度可以不存在
    :param a: ndarray, (N, 4), x, y, z, w
    :param b: ndarray, (N, 4), x, y, z, w
    :return: ndarray, (N, 4), x, y, z, w
    """
    assert len(a.shape) == len(b.shape)
    num_dim = len(a.shape)
    if num_dim == 1:
        a, b = a[np.newaxis, :], b[np.newaxis, :]
    assert a.shape == b.shape
    shape = a.shape
    a = a.reshape(-1, 4)
    b = b.reshape(-1, 4)

    x1, y1, z1, w1 = a[:, 0], a[:, 1], a[:, 2], a[:, 3]
    x2, y2, z2, w2 = b[:, 0], b[:, 1], b[:, 2], b[:, 3]
    ww = (z1 + x1) * (x2 + y2)
    yy = (w1 - y1) * (w2 + z2)
    zz = (w1 + y1) * (w2 - z2)
    xx = ww + yy + zz
    qq = 0.5 * (xx + (z1 - x1) * (x2 - y2))
    w = qq - ww + (z1 - y1) * (y2 - z2)
    x = qq - xx + (x1 + w1) * (x2 + w2)
    y = qq - yy + (w1 - x1) * (y2 + z2)
    z = qq - zz + (z1 + y1) * (w2 - x2)

    quat = np.stack([x, y, z, w], axis=-1).reshape(shape)

    return quat if num_dim == 2 else quat[0, :]


def quat_from_rpy(roll, pitch, yaw):
    """
    从欧拉角到四元数
    :param roll: ndarray, (N,)
    :param pitch: ndarray, (N,)
    :param yaw: ndarray, (N,)
    :return: ndarray, (N, 4)
    """
    cy = np.cos(yaw * 0.5)
    sy = np.sin(yaw * 0.5)
    cr = np.cos(roll * 0.5)
    sr = np.sin(roll * 0.5)
    cp = np.cos(pitch * 0.5)
    sp = np.sin(pitch * 0.5)

    qw = cy * cr * cp + sy * sr * sp
    qx = cy * sr * cp - sy * cr * sp
    qy = cy * cr * sp + sy * sr * cp
    qz = sy * cr * cp - cy * sr * sp

    return np.stack([qx, qy, qz, qw], axis=1)

