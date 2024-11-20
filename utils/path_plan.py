import math
import time
import numpy as np
import time
import numpy as np

class SmoothMotionControl:
    def __init__(self, max_v=1.0, max_omega=1.0, v_accel_limit=1, omega_accel_limit=1, dt=0.02):
        """
        初始化平滑运动控制器
        :param max_speed: 最大线速度
        :param max_angular_speed: 最大角速度
        :param accel_limit: 最大线加速度
        :param angular_accel_limit: 最大角加速度
        :param dt: 时间步长
        """
        self.max_v = max_v
        self.max_omega = max_omega
        self.v_accel_limit = v_accel_limit
        self.omega_accel_limit = omega_accel_limit
        self.delta_angular_speed = 0
        self.last_omega = 0


    def update_motion(self, target_v, target_omega, cur_v, cur_omega):
        """
        更新线速度和角速度，根据目标值平滑过渡
        :param target_speed: 目标线速度
        :param target_angular_speed: 目标角速度
        :return: 当前线速度和角速度
        """
        
        # 平滑调整角速度
        delta_angular_speed = target_omega - cur_omega
        if delta_angular_speed > 0:
            delta_angular_speed = min(delta_angular_speed, self.omega_accel_limit)
        else:
            delta_angular_speed = max(delta_angular_speed, -self.omega_accel_limit)
        if abs(delta_angular_speed)>0.01 and abs(self.last_omega - cur_omega)<0.01:
            print(target_omega, cur_omega, self.last_omega)
            if delta_angular_speed >0:
                self.delta_angular_speed = 0.9
            else:
                self.delta_angular_speed = -0.9
        else:
            print("--------------------------------")
            self.delta_angular_speed = delta_angular_speed
        self.last_omega = cur_omega
        cur_omega += self.delta_angular_speed
        
        
        # 平滑调整线速度
        delta_speed = target_v - cur_v
        if delta_speed > 0:
            delta_speed = min(delta_speed, self.v_accel_limit)
        else:
            delta_speed = max(delta_speed, -self.v_accel_limit)
        cur_v += delta_speed

        return cur_v, cur_omega




class PathPlan(SmoothMotionControl):
    def __init__(self, x_goal, y_goal, theta_goal, Kp_v=0.5, Kp_w=0.5, max_v=0.5, max_w=0.5):
        super().__init__(max_v=max_v, max_omega=max_w, v_accel_limit=0.1, omega_accel_limit=0.5)
        """
        初始化小车控制器
        :param x_goal: 目标点 x 坐标
        :param y_goal: 目标点 y 坐标
        :param K_p_v: 线速度比例增益
        :param K_p_w: 角速度比例增益
        :param max_v: 最大线速度
        :param max_w: 最大角速度
        :param dt: 时间步长
        """
        self.x_goal = x_goal
        self.y_goal = y_goal
        self.theta_goal = theta_goal
        self.Kp_v = Kp_v
        self.Kp_w = Kp_w
        self.max_v = max_v
        self.max_w = max_w

    def compute_vel_omega(self, x, y, theta, cur_v, cur_omega):
        """
        计算目标点与当前位置的误差
        :param x: 当前 x 坐标
        :param y: 当前 y 坐标
        :param theta: 当前方向角 (弧度)
        :return: 距离误差和方向误差
        """
        dx = self.x_goal - x
        dy = self.y_goal - y
        distance = math.sqrt(dx**2 + dy**2)
        theta_goal = math.atan2(dy, dx)
        if distance < 0.25:
            theta_goal = self.theta_goal
        theta_error = theta_goal - theta
        # 将角度误差归一化到 [-pi, pi]
        theta_error = (theta_error + math.pi) % (2 * math.pi) - math.pi
        target_v = self.Kp_v * distance  # 线速度
        
        if theta_error > 0.05:
            target_omega = 1 # self.Kp_w * theta_error  # 角速度
        elif theta_error<-0.05:
            target_omega = -1
        else:
            target_omega = 0  

        if abs(theta_error) > 0.2:
            target_v = 0  
        
        # 动态调整速度与转向
        # target_v, target_omega = self.update_motion(target_v, target_omega, cur_v, cur_omega)

        # 限制目标速度范围
        target_v = np.clip(target_v, -self.max_v, self.max_v)
        target_omega = np.clip(target_omega, -self.max_omega, self.max_omega)

        return target_v, target_omega
    
    def balance_velocity_and_angular(self, v, omega, cur_v, cur_omega):
        """
        根据线速度和角速度动态调整，使得速度较快时转向较慢，转向较快时速度较慢
        :param v: 原始线速度
        :param omega: 原始角速度
        :return: 调整后的线速度和角速度
        """
        # 计算权重因子
        omega_weight = 1 - min(abs(cur_omega) / self.max_w, 1.0)
        v_weight = 1 - min(abs(cur_v) / self.max_v, 1.0)

        # 动态调整
        adjusted_v = v * omega_weight
        adjusted_omega = omega * v_weight

        return adjusted_v, adjusted_omega


# 使用示例
if __name__ == "__main__":
    pass
