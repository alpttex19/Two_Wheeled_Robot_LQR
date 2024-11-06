import keyboard
import time

# 定义小车的运动控制函数
def control_car():
    # 设置初始速度
    x_velocity, y_velocity = 0, 0
    speed = 0.1  # 定义速度的大小，可以调整
    if keyboard.is_pressed('up'):
        x_velocity = speed  # 向前
    elif keyboard.is_pressed('down'):
        x_velocity = -speed  # 向后
    else:
        x_velocity = 0  # 停止

    if keyboard.is_pressed('right'):
        y_velocity = speed  # 向右
    elif keyboard.is_pressed('left'):
        y_velocity = -speed  # 向左
    else:
        y_velocity = 0  # 停止
    # 将速度应用到小车的仿真控制
    # 例如：car.set_velocity(x_velocity, y_velocity)
    print(f"Setting car velocity to: x={x_velocity}, y={y_velocity}")

    # 按下 'esc' 键退出控制
    if keyboard.is_pressed('esc'):
        print("Exiting control loop.")
        return

    return x_velocity, y_velocity

control_car()