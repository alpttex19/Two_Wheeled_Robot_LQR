import time
import numpy as np
import mujoco as mj
from scipy.spatial.transform import Rotation
import cvxpy as cp
from loguru import logger

from main_tron1a import StandingDog


class WBCController:
    """
    双轮足机器人的全身控制器 (Whole Body Controller)
    支持基座平衡、腿部姿态控制和机械臂控制
    """

    def __init__(self, model, data, robot_config):
        self.model = model
        self.data = data
        self.config = robot_config

        # 机器人自由度配置
        self.n_base_dof = 6  # 基座6自由度 (3位置 + 3姿态)
        self.n_leg_dof = 8  # 腿部8自由度
        self.n_arm_dof = 0  # 机械臂自由度（待安装）
        self.n_wheel_dof = 2  # 轮子2自由度

        self.n_total_dof = self.n_base_dof + self.n_leg_dof + self.n_arm_dof

        # 控制权重矩阵
        self.setup_control_weights()

        # 约束参数
        self.setup_constraints()

        # 任务优先级
        self.task_priorities = {
            "balance": 1.0,  # 平衡任务（最高优先级）
            "posture": 0.8,  # 姿态任务
            "wheel_tracking": 0.6,  # 轮子跟踪
            "arm_tracking": 0.5,  # 机械臂跟踪（待实现）
        }

    def setup_control_weights(self):
        """设置控制权重矩阵"""
        # 基座控制权重 (位置xyz, 姿态rpy)
        self.W_base = np.diag(
            [100.0, 100.0, 1000.0, 500.0, 500.0, 100.0]  # 位置权重
        )  # 姿态权重

        # 腿部关节控制权重
        self.W_leg = np.diag(
            [200.0, 200.0, 200.0, 200.0, 300.0, 300.0, 50.0, 50.0]  # 髋关节  # 膝关节
        )  # 轮子关节

        # 力矩权重（惩罚大力矩）
        self.W_torque = np.diag([1.0] * (self.n_leg_dof + self.n_arm_dof))

    def setup_constraints(self):
        """设置约束参数"""
        # 力矩限制
        self.torque_limits = {
            "hip_roll": 80.0,  # 髋关节侧摆
            "hip_pitch": 80.0,  # 髋关节俯仰
            "thigh": 80.0,  # 大腿关节
            "knee": 60.0,  # 膝关节
            "wheel": 20.0,  # 轮子关节
        }

        # 关节限制
        self.joint_limits = {
            "hip_roll": [-0.8, 0.8],
            "hip_pitch": [-1.0, 1.0],
            "thigh": [-2.0, 2.0],
            "knee": [-2.5, 0.0],
            "wheel": [-np.inf, np.inf],
        }

    def compute_jacobians(self):
        """计算雅可比矩阵"""
        jacobians = {}

        # 基座质心雅可比（用于平衡控制）
        base_com_pos = self.data.subtree_com[1]  # 基座质心
        base_jacp = np.zeros((3, self.model.nv))
        base_jacr = np.zeros((3, self.model.nv))

        mj.mj_jacSubtreeCom(self.model, self.data, base_jacp, 1)
        mj.mj_jacBody(self.model, self.data, base_jacp, base_jacr, 1)

        jacobians["base_com"] = base_jacp
        jacobians["base_rot"] = base_jacr

        # 轮子接触点雅可比
        wheel_ids = self.config.wheel_idx
        for i, wheel_id in enumerate(wheel_ids):
            wheel_jacp = np.zeros((3, self.model.nv))
            wheel_jacr = np.zeros((3, self.model.nv))

            # 假设轮子接触点在轮子几何中心
            contact_point = self.data.xpos[wheel_id + 1]  # body_id转换
            mj.mj_jacBodyCom(
                self.model, self.data, wheel_jacp, wheel_jacr, wheel_id + 1
            )

            jacobians[f"wheel_{i}"] = wheel_jacp

        return jacobians

    def balance_task(self, jacobians, desired_com_pos, desired_base_orientation):
        """平衡任务：保持质心位置和基座姿态"""
        # 当前基座状态
        current_com = self.data.subtree_com[1]
        current_quat = self.data.sensor("quat").data
        current_euler = Rotation.from_quat(np.roll(current_quat, -1)).as_euler("xyz")

        # 位置误差
        com_error = desired_com_pos - current_com

        # 姿态误差（使用欧拉角）
        orientation_error = desired_base_orientation - current_euler

        # 组合任务误差
        task_error = np.concatenate([com_error, orientation_error])

        # 任务雅可比
        J_task = np.vstack([jacobians["base_com"], jacobians["base_rot"]])

        # 期望加速度（PD控制）
        kp_pos = 500.0
        kd_pos = 50.0
        kp_rot = 300.0
        kd_rot = 30.0

        # 当前速度
        current_com_vel = np.zeros(3)  # 需要从状态估计器获取
        current_ang_vel = self.data.sensor("gyro").data

        current_vel = np.concatenate([current_com_vel, current_ang_vel])

        # PD控制律
        desired_acc = np.concatenate(
            [
                kp_pos * com_error - kd_pos * current_com_vel,
                kp_rot * orientation_error - kd_rot * current_ang_vel,
            ]
        )

        return J_task, desired_acc, self.W_base

    def wheel_tracking_task(self, jacobians, desired_wheel_vel):
        """轮子跟踪任务：控制轮子速度"""
        # 当前轮子速度
        wheel_joint_indices = [i + 6 for i in self.config.wheel_idx]  # 考虑浮动基座偏移
        current_wheel_vel = self.data.qvel[wheel_joint_indices]

        # 速度误差
        vel_error = desired_wheel_vel - current_wheel_vel

        # 轮子雅可比（选择对应的行）
        J_wheel = np.zeros((2, self.model.nv))
        J_wheel[0, wheel_joint_indices[0]] = 1.0  # 右轮
        J_wheel[1, wheel_joint_indices[1]] = 1.0  # 左轮

        # 期望加速度
        kp_wheel = 50.0
        desired_acc = kp_wheel * vel_error

        # 权重矩阵
        W_wheel = np.diag([10.0, 10.0])

        return J_wheel, desired_acc, W_wheel

    def posture_task(self, desired_joint_pos):
        """姿态任务：保持腿部关节角度"""
        # 当前关节角度（排除轮子）
        leg_joint_indices = []
        for idx in [self.config.hip_idx, self.config.thigh_idx, self.config.knee_idx]:
            leg_joint_indices.extend([i + 7 for i in idx])  # +7考虑浮动基座

        current_joint_pos = self.data.qpos[leg_joint_indices]

        # 位置误差
        pos_error = desired_joint_pos - current_joint_pos

        # 任务雅可比（单位矩阵对应关节）
        n_leg_joints = len(leg_joint_indices)
        J_posture = np.zeros((n_leg_joints, self.model.nv))
        for i, joint_idx in enumerate(leg_joint_indices):
            J_posture[i, joint_idx - 1] = 1.0  # -1转换为速度索引

        # 期望加速度
        kp_joint = 100.0
        kd_joint = 10.0
        current_joint_vel = self.data.qvel[[i - 1 for i in leg_joint_indices]]

        desired_acc = kp_joint * pos_error - kd_joint * current_joint_vel

        return J_posture, desired_acc, self.W_leg[:n_leg_joints, :n_leg_joints]

    def solve_wbc(self, tasks):
        """求解WBC优化问题"""
        n_vars = self.model.nv  # 广义加速度维度

        # 优化变量：广义加速度
        qdd = cp.Variable(n_vars)

        # 目标函数
        objective = 0

        # 添加各个任务
        for task_name, (J, desired_acc, W, priority) in tasks.items():
            # 任务误差
            task_error = J @ qdd - desired_acc

            # 加权任务成本
            task_cost = cp.quad_form(task_error, W)
            objective += priority * task_cost

        # 添加力矩正则化项
        # 将广义加速度转换为关节力矩的近似
        # 这里简化处理，实际应该用动力学方程
        objective += 0.01 * cp.sum_squares(qdd[6:])  # 只正则化关节加速度

        # 约束条件
        constraints = []

        # 可以添加关节加速度限制
        acc_limits = 50.0  # rad/s²
        constraints.append(qdd[6:] >= -acc_limits)
        constraints.append(qdd[6:] <= acc_limits)

        # 构建并求解优化问题
        prob = cp.Problem(cp.Minimize(objective), constraints)

        try:
            prob.solve(solver=cp.OSQP, verbose=False)

            if prob.status == cp.OPTIMAL:
                optimal_qdd = qdd.value
                return optimal_qdd
            else:
                logger.warning(f"WBC optimization failed: {prob.status}")
                return np.zeros(n_vars)

        except Exception as e:
            logger.error(f"WBC solver error: {e}")
            return np.zeros(n_vars)

    def qdd_to_torque(self, qdd):
        """将广义加速度转换为关节力矩"""
        # 使用逆动力学计算所需力矩
        # 这里简化处理，实际应该调用mujoco的逆动力学函数

        # 获取动力学矩阵
        M = np.zeros((self.model.nv, self.model.nv))
        mj.mj_fullM(self.model, M, self.data.qM)

        # 计算偏置力（科里奥利力+重力）
        bias_force = self.data.qfrc_bias.copy()

        # 逆动力学：τ = M * qdd + bias
        generalized_forces = M @ qdd + bias_force

        # 提取关节力矩（排除浮动基座）
        joint_torques = generalized_forces[6:]

        return joint_torques

    def compute_control(
        self,
        desired_com_pos,
        desired_base_orientation,
        desired_wheel_vel,
        desired_joint_pos,
    ):
        """计算WBC控制输出"""

        # 计算雅可比矩阵
        jacobians = self.compute_jacobians()

        # 构建任务字典
        tasks = {}

        # 平衡任务（最高优先级）
        J_balance, acc_balance, W_balance = self.balance_task(
            jacobians, desired_com_pos, desired_base_orientation
        )
        tasks["balance"] = (
            J_balance,
            acc_balance,
            W_balance,
            self.task_priorities["balance"],
        )

        # 轮子跟踪任务
        J_wheel, acc_wheel, W_wheel = self.wheel_tracking_task(
            jacobians, desired_wheel_vel
        )
        tasks["wheel_tracking"] = (
            J_wheel,
            acc_wheel,
            W_wheel,
            self.task_priorities["wheel_tracking"],
        )

        # 姿态任务
        J_posture, acc_posture, W_posture = self.posture_task(desired_joint_pos)
        tasks["posture"] = (
            J_posture,
            acc_posture,
            W_posture,
            self.task_priorities["posture"],
        )

        # 求解WBC
        optimal_qdd = self.solve_wbc(tasks)

        # 转换为关节力矩
        joint_torques = self.qdd_to_torque(optimal_qdd)

        return joint_torques

    def add_arm_task(self, desired_end_effector_pos, desired_end_effector_ori):
        """添加机械臂末端执行器任务（为将来的机械臂预留）"""
        # TODO: 实现机械臂控制任务
        # 这里为将来安装机械臂时预留接口
        pass


class WBCStandingDog:
    """集成WBC控制器的双轮足机器人"""

    def __init__(self, base_controller):
        self.base_controller = base_controller
        self.wbc = WBCController(
            base_controller.model, base_controller.mj_data, base_controller.config
        )

    def compute_wbc_control(self):
        """使用WBC计算控制输出"""

        # 设定期望状态
        # 1. 期望质心位置（保持在轮子上方）
        wheels_com, _ = self.base_controller.wheels_com
        desired_com_pos = np.array([wheels_com[0], wheels_com[1], 0.6])

        # 2. 期望基座姿态（保持水平）
        desired_base_orientation = np.array([0.0, 0.0, 0.0])  # roll, pitch, yaw

        # 3. 期望轮子速度（从手柄输入获取）
        joy_input = self.base_controller.joy.read()
        x_vel_command = joy_input[0]
        yaw_vel_command = joy_input[2]

        # 差速控制
        wheel_base = 0.3  # 轮距
        left_wheel_vel = x_vel_command - yaw_vel_command * wheel_base / 2
        right_wheel_vel = x_vel_command + yaw_vel_command * wheel_base / 2
        desired_wheel_vel = np.array([right_wheel_vel, left_wheel_vel])

        # 4. 期望关节位置（默认站立姿态）
        desired_joint_pos = self.base_controller.default_joint_pos[:-2]  # 排除轮子

        # 使用WBC计算控制力矩
        joint_torques = self.wbc.compute_control(
            desired_com_pos,
            desired_base_orientation,
            desired_wheel_vel,
            desired_joint_pos,
        )

        return joint_torques

    def step_wbc(self):
        """使用WBC的控制步"""

        # 计算WBC控制输出
        joint_torques = self.compute_wbc_control()

        # 构建控制字典
        ctrl = {
            "pos": self.base_controller.default_joint_pos,
            "vel": np.zeros(8),
            "tor": np.zeros(8),
            "kp": np.zeros(8),
            "kd": np.zeros(8),
        }

        # 设置关节力矩
        ctrl["tor"][: len(joint_torques)] = joint_torques

        # 轮子使用直接力矩控制
        ctrl["kp"][self.base_controller.wheel_idx] = 0
        ctrl["kd"][self.base_controller.wheel_idx] = 0

        # 其他关节使用位置控制作为辅助
        non_wheel_indices = [
            i for i in range(8) if i not in self.base_controller.wheel_idx
        ]
        ctrl["kp"][non_wheel_indices] = 100.0
        ctrl["kd"][non_wheel_indices] = 10.0

        return ctrl


# 在您的StandingDog类中添加WBC控制器
class StandingDogWithWBC(StandingDog):
    def __init__(self, env_type):
        super().__init__(env_type)
        self.wbc_controller = WBCStandingDog(self)
        self.use_wbc = False  # 切换标志

    def step_with_wbc(self, sim_time):
        """使用WBC的控制循环"""
        start_time = time.time()

        while self.mj_data.time - start_time < sim_time:
            if self.use_wbc:
                # 使用WBC控制
                ctrl = self.wbc_controller.step_wbc()
            else:
                # 使用原始LQR控制
                K = self.compute_feedback_k()
                ctrl = self.compute_motor_ctrl(K)

            self.step_low_level(ctrl)

    def prepare_for_arm_installation(self):
        """为机械臂安装做准备"""
        # 更新机器人配置
        self.wbc_controller.wbc.n_arm_dof = 6  # 假设6自由度机械臂
        self.wbc_controller.wbc.n_total_dof += 6

        # 重新初始化权重矩阵
        self.wbc_controller.wbc.setup_control_weights()

        logger.info("机器人已准备好安装机械臂")


def main():
    dog = StandingDogWithWBC(env_type="mujoco")
    try:
        # 创建并启动绘图线程
        dog.step_with_wbc(120)
    except Exception as e:
        print(f"error ={e}")
    finally:
        dog.close()
        global over
        over = True
        if dog.env_type == "real":
            dog.send_wheel_motor_command()  # 让轮子别转了


if __name__ == "__main__":
    main()
