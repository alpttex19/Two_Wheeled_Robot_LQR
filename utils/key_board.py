import keyboard
import time
import numpy as np


# 定义小车的运动控制函数
def control_car(speed, zangle, dt):
    # 设置初始速度
    x_velocity, y_velocity = 0, 0
    a = 0.2  # 定义速度的大小，可以调整
    b = 0.5
    if keyboard.is_pressed("up"):
        speed += a * dt
        x_velocity = speed  # 向前
    elif keyboard.is_pressed("down"):
        speed -= a * dt
        x_velocity = speed  # 向后
    else:
        x_velocity = speed  # 停止

    if keyboard.is_pressed("right"):
        zangle -= b * dt
        y_velocity = zangle  # 向右
    elif keyboard.is_pressed("left"):
        zangle += b * dt
        y_velocity = zangle  # 向左
    else:
        y_velocity = zangle  # 停止

    tmp = y_velocity % (2 * np.pi)
    if tmp >= np.pi:
        tmp = tmp % (-np.pi)
    y_velocity = tmp
    # 将速度应用到小车的仿真控制
    # 例如：car.set_velocity(x_velocity, y_velocity)
    # print(f"Setting car velocity to: x={x_velocity}, y={y_velocity}")

    # 按下 'esc' 键退出控制
    if keyboard.is_pressed("esc"):
        print("Exiting control loop.")
        return

    x_velocity = np.clip(x_velocity, -2, 2)
    # print(x_velocity, y_velocity)
    return x_velocity, y_velocity


if __name__ == "__main__":
    control_car()
