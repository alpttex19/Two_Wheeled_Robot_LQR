import matplotlib.pyplot as plt
import matplotlib.animation as animation
import threading
import queue
import numpy as np
import time

# 数据队列，用于线程间通信
data_queue = queue.Queue(maxsize=100)
# 数据采集线程
def data_collector():
    t = 0
    while True:
        data_point = np.sin(t)  # 模拟采集的信号
        data_queue.put(data_point)  # 将数据放入队列
        t += 0.01
        time.sleep(0.005)  # 模拟采样间隔

# 绘图线程
def plot_data(data_queue):
    # 初始化绘图
    fig, ax = plt.subplots()
    x_data, y_data = [], []
    line, = ax.plot([], [], lw=2)
    ax.set_xlim(0, 10)  # 显示10秒的时间窗口
    ax.set_ylim(-3.2, 3.2)

    # 更新绘图函数
    def update(frame):
        nonlocal x_data, y_data
        while not data_queue.empty():
            y = data_queue.get()  # 从队列中获取数据
            x_data.append(time.time())  # 时间戳
            y_data.append(y)

            # 保持时间窗口
            if len(x_data) > 1 and x_data[-1] - x_data[0] > 10:
                x_data.pop(0)
                y_data.pop(0)

        line.set_data([t - x_data[0] for t in x_data], y_data)  # 时间从0开始
        return line,

    # 使用动画更新图像
    ani = animation.FuncAnimation(fig, update, blit=True, interval=50, cache_frame_data=False)
    plt.show()

collector_thread = threading.Thread(target=data_collector, daemon=True)
collector_thread.start()

if __name__ == "__main__":
    # 启动绘图
    plot_data(data_queue)
