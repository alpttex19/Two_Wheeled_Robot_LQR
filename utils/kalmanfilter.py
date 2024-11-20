import numpy as np
from filterpy.kalman import KalmanFilter

class SensorFusionKalman:
    def __init__(self, dt):
        # 初始化卡尔曼滤波器
        self.kf = KalmanFilter(dim_x=2, dim_z=2)

        # 时间间隔
        self.dt = dt

        # 初始化状态 [角度, 角速度]
        self.kf.x = np.array([0, 0])

        # 状态转移矩阵
        self.kf.F = np.array([[1, self.dt],
                               [0, 1]])

        # 观测矩阵
        self.kf.H = np.array([[1, 0],  # 从加速度计获得角度
                               [0, 1]]) # 从陀螺仪获得角速度

        # 过程噪声协方差
        self.kf.Q = np.array([[0.001, 0],
                               [0, 0.001]]) 

        # 观测噪声协方差
        self.kf.R = np.array([[0.1, 0],
                                [0, 0.01]])  # 观测噪声协方差

        # 初始化协方差矩阵
        self.kf.P *= 1000

    def predict(self):
        # 进行预测
        self.kf.predict()

    def update(self, angle_measurement, angular_velocity_measurement):
        self.predict()
        # 使用传感器测量更新状态
        self.kf.update(np.array([angle_measurement, angular_velocity_measurement]))
        return self.get_estimate()

    def get_estimate(self):
        # 获取当前状态估计
        return self.kf.x

# 示例用法
if __name__ == "__main__":
    dt = 0.01  # 时间间隔
    kalman_filter = SensorFusionKalman(dt)
    angle_measurement_ls = []
    angular_velocity_ls = []
    estimated_angle_ls = []
    estimated_angular_velocity_ls = []

    # 模拟获取数据并应用卡尔曼滤波
    for _ in range(100):
        # 获取加速度计和陀螺仪数据
        angle_measurement = np.random.normal(0, 1)  # 替换为实际加速度计数据
        angular_velocity_measurement = np.random.normal(1, 1.5)  # 替换为实际陀螺仪数据

        # 预测
        kalman_filter.predict()

        # 更新
        kalman_filter.update(angle_measurement, angular_velocity_measurement)

        # 输出当前估计
        estimated_state = kalman_filter.get_estimate()
        print(f"Estimated Angle: {estimated_state[0]:.3f}, Estimated Angular Velocity: {estimated_state[1]:.3f}")
        angle_measurement_ls.append(angle_measurement)
        angular_velocity_ls.append(angular_velocity_measurement)
        estimated_angle_ls.append(estimated_state[0])
        estimated_angular_velocity_ls.append(estimated_state[1])
    # 画图
    import matplotlib.pyplot as plt
    plt.plot(angle_measurement_ls, label='Angle Measurement')
    plt.plot(angular_velocity_ls, label='Angular Velocity Measurement')

    plt.plot(estimated_angle_ls, label='Estimated Angle')
    plt.plot(estimated_angular_velocity_ls, label='Estimated Angular Velocity')

    plt.xlabel('Time')
    plt.ylabel('Value')

    plt.legend()
    plt.show() 


