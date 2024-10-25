import numpy as np

class KalmanFilter:
    def __init__(self, dt, process_variance, measurement_variance):
        # 状态向量 [角度, 角速度]
        self.x = np.zeros(2)  
        # 状态协方差矩阵
        self.P = np.eye(2)
        # 过程噪声协方差矩阵
        self.Q = np.array([[process_variance, 0], [0, process_variance]])
        # 测量噪声协方差矩阵
        self.R = np.array([[measurement_variance, 0], [0, measurement_variance]])
        # 状态转移矩阵 F
        self.F = np.array([[1, dt], [0, 1]])
        # 观测矩阵 H
        self.H = np.eye(2)

    def predict(self):
        # 预测下一时刻的状态
        self.x = self.F @ self.x
        # 更新协方差
        self.P = self.F @ self.P @ self.F.T + self.Q

    def update(self, z):
        # 计算卡尔曼增益
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        # 更新状态
        y = z - self.H @ self.x
        self.x = self.x + K @ y
        # 更新协方差矩阵
        self.P = (np.eye(2) - K @ self.H) @ self.P

    def get_state(self):
        # 返回当前的角度和角速度
        return self.x[0], self.x[1]

# 初始化卡尔曼滤波器
dt = 0.01  # 采样间隔
kf = KalmanFilter(dt, process_variance=1e-4, measurement_variance=1e-2)

# 假设我们有加速度计和陀螺仪数据
for t in range(1000):
    # 从加速度计获取角度估计，从陀螺仪获取角速度
    theta_acc = get_acc_angle()  # 使用加速度计计算得到的角度
    omega_gyro = get_gyro_rate()  # 陀螺仪的角速度

    # 将测量值传入卡尔曼滤波器进行更新
    kf.predict()
    kf.update(np.array([theta_acc, omega_gyro]))

    # 获取融合后的角度和角速度
    angle, angular_velocity = kf.get_state()
    print(f"角度: {angle:.4f}, 角速度: {angular_velocity:.4f}")
