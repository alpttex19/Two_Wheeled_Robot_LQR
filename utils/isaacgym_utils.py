"""
isaacgym中, 欧拉角为依次绕ZYX固定轴(XYZ中间轴)旋转, 此代码中有关欧拉角的部分均遵循此规则
"""
from isaacgym import gymapi

import torch
import csv
import os
from collections import defaultdict
import matplotlib.pyplot as plt
import numpy as np
from ruamel import yaml
from omegaconf import DictConfig, OmegaConf


def torch_rand_float(lower, upper, shape, device):
    return (upper - lower) * torch.rand(*shape, device=device) + lower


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


def auxiliary_angle_method(a, b, c):
    """
    用辅助角公式求解x: a cos(x) + b sin(x) = c
    """
    alpha = np.arctan2(b, a)
    t = np.clip(c / np.sqrt(a ** 2 + b ** 2), a_max=0.999, a_min=-0.999)
    x = alpha - np.arccos(t), np.pi + alpha + np.arccos(-t)
    x = (x[0] + np.pi) % (2 * np.pi) - np.pi, (x[1] + np.pi) % (2 * np.pi) - np.pi
    return x


def read_yaml(yaml_path):
    f = open(yaml_path, 'r', encoding='utf-8')
    data = yaml.load(f.read(), Loader=yaml.Loader)
    f.close()
    return data


def save_yaml(opt, yaml_path):
    f = open(yaml_path, 'x', encoding='utf-8')
    yaml.dump(opt, f, Dumper=yaml.RoundTripDumper, indent=2)
    f.close()


def merge_configs(base_config_file, custom_config_path):
    y = yaml.YAML()
    with open(base_config_file, 'r') as base_file:
        base_config = y.load(base_file)
    with open(custom_config_path, 'r') as custom_file:
        custom_config = y.load(custom_file)
    merged_config = merge_dicts(base_config, custom_config)
    return merged_config


def merge_dicts(base_dict, custom_dict):
    # 递归地合并两个字典
    for key, value in custom_dict.items():
        if isinstance(value, dict) and key in base_dict and isinstance(base_dict[key], dict):
            base_dict[key] = merge_dicts(base_dict[key], value)
        else:
            base_dict[key] = value

    return base_dict


def read_yaml_as_dictconfig(yaml_path):
    data = read_yaml(yaml_path=yaml_path)
    return DictConfig(data)


def save_dictconfig_as_yaml(dictconfig: DictConfig, yaml_path):
    yaml_str = OmegaConf.to_yaml(dictconfig)
    f = open(yaml_path, 'x', encoding='utf-8')
    f.write(yaml_str)
    f.close()


def print_asset_info(asset):
    gym = gymapi.acquire_gym()
    print("======== Asset info: ========")
    num_bodies = gym.get_asset_rigid_body_count(asset)
    num_joints = gym.get_asset_joint_count(asset)
    num_dofs = gym.get_asset_dof_count(asset)
    print('Got %d bodies, %d joints, and %d DOFs' %
          (num_bodies, num_joints, num_dofs))

    # Iterate through bodies
    print("Bodies:")
    for i in range(num_bodies):
        name = gym.get_asset_rigid_body_name(asset, i)
        print(" %2d: '%s'" % (i, name))

    # Iterate through joints
    print("Joints:")
    for i in range(num_joints):
        name = gym.get_asset_joint_name(asset, i)
        joint_type = gym.get_asset_joint_type(asset, i)
        type_name = gym.get_joint_type_string(joint_type)
        print(" %2d: '%s' (%s)" % (i, name, type_name))

    # iterate through degrees of freedom (DOFs)
    print("DOFs:")
    for i in range(num_dofs):
        name = gym.get_asset_dof_name(asset, i)
        dof_type = gym.get_asset_dof_type(asset, i)
        type_name = gym.get_dof_type_string(dof_type)
        print(" %2d: '%s' (%s)" % (i, name, type_name))

    return {'num_bodies': num_bodies, 'num_joints': num_joints, 'num_dofs': num_dofs}


def mark_point_with_cube(points: torch.FloatTensor, edge_length=0.1):
    """
    返回gym.add_lines要求的的直线端点参数
    :param points: N, 3
    :param edge_length:
    :return: num_lines, line_vertex, color
    """
    points = points.unsqueeze(1)
    offset = edge_length / 2
    offsets = torch.tensor(data=[[offset, offset, offset],
                                 [offset, offset, -offset],
                                 [offset, -offset, offset],
                                 [offset, -offset, -offset],
                                 [-offset, offset, offset],
                                 [-offset, offset, -offset],
                                 [-offset, -offset, offset],
                                 [-offset, -offset, -offset]], device=points.device)
    cube_vertex = points + offsets
    line_vertex = []
    for i in range(offsets.shape[0] - 1):
        for j in range(i + 1, offsets.shape[0]):
            distance = torch.mean(torch.norm(cube_vertex[:, i, :] - cube_vertex[:, j, :], dim=-1))
            if 1.1 * edge_length > distance > 0.9 * edge_length:  # allow error
                line = torch.cat([cube_vertex[:, i, :], cube_vertex[:, j, :]], dim=0)
                line_vertex.append(line)
    line_vertex = torch.cat(line_vertex, dim=0)
    num_lines = line_vertex.shape[0] // 2
    color = torch.zeros((num_lines, 3))
    color[:, 0] = 255
    return num_lines, line_vertex, color


class Logger(object):
    """
    usage example:
        logger = Logger()
        logger.update({'temperature': 25.3, 'humidity': 60.2, 'pressure': 1013.5})
        logger.update({'temperature': 26.1, 'humidity': 58.9, 'pressure': 1014.2})
        logger.save('data.csv')
    """
    def __init__(self):
        self.data = defaultdict(list)

    def update(self, data_dict):
        for key, value in data_dict.items():
            self.data[key].append(float(value))

    def save(self, path):
        with open(path, 'w', newline='') as csvfile:
            writer = csv.writer(csvfile)
            writer.writerow(self.data.keys())
            for i in range(len(self.data[list(self.data.keys())[0]])):
                row = [data[i] for data in self.data.values()]
                writer.writerow(row)


class Plotter(object):
    """
    usage example:
        plotter = Plotter('data.csv')
        plotter.plot(['temperature', 'humidity', 'pressure'], mae=(0, 2), ylim=(-100, +100))
        plotter.multiplot([['temperature', 'humidity'], ['pressure']], ylim=(None, (-5, +5)))
    """
    def __init__(self, csv_file):
        with open(csv_file, 'r') as file:
            reader = csv.reader(file)
            self.data = list(reader)
        self.header = self.data[0]
        self.column_data = {}
        for i, col in enumerate(self.header):
            self.column_data[col] = np.array([float(row[i]) for row in self.data[1:]])

    def plot(self, y_data, x_data='time', save_dir='./fig/a_new_folder', show=False, mae=None, ylim=None):
        plt.figure(figsize=(20, 6))
        for col in y_data:
            plt.plot(self.column_data[x_data], self.column_data[col], label=col)
        plt.xlabel(x_data)
        plt.ylabel(', '.join(y_data))
        if mae is not None:
            y1 = self.column_data[y_data[mae[0]]]
            y2 = self.column_data[y_data[mae[1]]]
            MAE = np.mean(np.abs(y1 - y2))
            plt.title(f'MAE: {MAE:.3f}')
        if ylim is not None:
            plt.ylim(*ylim)
        plt.legend()
        plt.grid(color='lightgray', linestyle='-', alpha=0.5)
        postfix = '' if len(y_data) == 1 else " etc"
        if not os.path.exists(save_dir):
            os.mkdir(save_dir)
        plt.savefig(os.path.join(save_dir, f'{y_data[0]}{postfix}.jpg'))
        if show:
            plt.show()
        plt.clf()
        plt.cla()
        plt.close('all')

    def multiplot(self, y_data, x_data='time', save_dir='./fig/a_new_folder', show=False, ylim=None):
        fig, axes = plt.subplots(len(y_data), 1, figsize=(20, 6 * len(y_data)))
        fig.subplots_adjust(hspace=0.1)
        for i, plot_cols in enumerate(y_data):
            for col in plot_cols:
                axes[i].plot(self.column_data[x_data], self.column_data[col], label=col)
            axes[i].set_ylabel(', '.join(plot_cols))
            axes[i].legend()
            axes[i].grid(color='lightgray', linestyle='-', alpha=0.5)
            if ylim is not None:
                if ylim[i] is not None:
                    axes[i].set_ylim(*ylim[i])
        plt.xlabel(x_data)
        postfix = '' if (len(y_data) == 1 and len(y_data[0]) == 1) else " etc"
        if not os.path.exists(save_dir):
            os.mkdir(save_dir)
        plt.savefig(os.path.join(save_dir, f'{y_data[0][0]}{postfix}.jpg'))
        if show:
            plt.show()
        plt.clf()
        plt.cla()
        plt.close('all')
