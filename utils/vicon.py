import os
import threading
import time

import numpy as np
import rospy
from geometry_msgs.msg import PoseStamped

from .isaacgym_utils import quat_mul, quat_rotate, quat_rotate_inverse

np.set_printoptions(formatter={'float': '{: .3f}'.format})


class Vicon(object):
    """vicon usage"""

    def __init__(self, print_freq=0):
        ros_core_thread = threading.Thread(target=self.activate_roscore, daemon=True)
        ros_core_thread.start()
        ros_node_thread = threading.Thread(target=self.launch_rosnode, daemon=True)
        ros_node_thread.start()

        node_name = 'robot_state_vicon'
        vicon_object_name = 'wheeled_go1'
        rospy.init_node(node_name, anonymous=True)
        rospy.Subscriber(f'/vrpn_client_node/{vicon_object_name}/pose', PoseStamped, self.update, queue_size=1)

        self.vicon_pos_base_frame = np.array(object=[0.13, 0.0, 0.105], dtype=np.float32)

        self.vicon_pos_raw = np.zeros(shape=(3,), dtype=np.float32)
        self.vicon_quat_raw = np.array(object=[0.0, 0.0, 0.0, 1.0], dtype=np.float32)  # x, y, z, w
        self.pos_null_point = np.zeros(shape=(3,), dtype=np.float32)
        self.quat_null_point = np.array(object=[0.0, 0.0, 0.0, 1.0], dtype=np.float32)
        self.inv_q_null_point = np.array(object=[0.0, 0.0, 0.0, 1.0], dtype=np.float32)
        self.base_pos = np.zeros(shape=(3,), dtype=np.float32)
        self.base_quat = np.array(object=[0.0, 0.0, 0.0, 1.0], dtype=np.float32)
        self.base_lin_vels = []
        self.window_size = 10
        self.base_lin_vel = np.zeros(shape=(3,), dtype=np.float32)

        self.last_update_time = 0.0
        self.last_print_time = 0.0
        self.print_freq = print_freq
        print('init_done')

    @staticmethod
    def activate_roscore():
        os.system('source /opt/ros/noetic/setup.bash && roscore')

    @staticmethod
    def launch_rosnode():
        cmd = ('source /opt/ros/noetic/setup.bash && '
               'rosrun vrpn_client_ros vrpn_client_node _server:=192.168.31.21 _port:=3883'
               ' _update_frequency:=100.0 _frame_id:=world _use_server_time:=false '
               '_broadcast_tf:=true _refresh_tracker_frequency:=1.0')
        os.system(cmd)

    def reset(self):
        # reset时请保持机器狗背部水平地标准趴姿在地上
        latest = self.last_update_time
        while self.last_update_time - latest <= 0.01:
            pass  # wait for update
        self.pos_null_point = quat_rotate(self.vicon_quat_raw[None, :],
                                          quat_rotate_inverse(self.vicon_quat_raw[None, :], self.vicon_pos_raw[None, :])
                                          - self.vicon_pos_base_frame)[0, :]
        self.pos_null_point[2] = 0.0
        self.quat_null_point = self.vicon_quat_raw.copy()
        self.inv_q_null_point = self.quat_null_point * np.array([-1, -1, -1, 1])
        self.base_pos = np.zeros(shape=(3,), dtype=np.float32)
        self.base_quat = np.array(object=[0.0, 0.0, 0.0, 1.0], dtype=np.float32)
        self.base_lin_vel = np.zeros(shape=(3,), dtype=np.float32)

    def update(self, data):
        if time.time() - self.last_update_time > 0.001:
            interval = time.time() - self.last_update_time
            self.last_update_time = time.time()
            self.vicon_pos_raw[:] = [data.pose.position.x, data.pose.position.y, data.pose.position.z]
            self.vicon_quat_raw[:] = [data.pose.orientation.x, data.pose.orientation.y,
                                      data.pose.orientation.z, data.pose.orientation.w]
            base_pos_last = self.base_pos.copy()
            self.base_pos = quat_rotate_inverse(self.quat_null_point[None, :],
                                                quat_rotate(self.vicon_quat_raw[None, :],
                                                            quat_rotate_inverse(self.vicon_quat_raw[None, :],
                                                                                self.vicon_pos_raw[None, :])
                                                            - self.vicon_pos_base_frame) - self.pos_null_point)[0, :]
            self.base_quat = quat_mul(self.vicon_quat_raw[None, :], self.inv_q_null_point[None, :])[0, :]
            self.base_lin_vels = (self.base_lin_vels[1:self.window_size]
                                  + [(self.base_pos - base_pos_last) / interval])
            self.base_lin_vel = np.mean(self.base_lin_vels, axis=0)
        if self.print_freq > 0 and time.time() - self.last_print_time > 1 / self.print_freq:
            self.last_print_time = time.time()
            print(f'pos: {self.base_pos}\nquat: {self.base_quat}\n')


def main():
    wheeled_go1_vicon = Vicon(print_freq=0)
    wheeled_go1_vicon.reset()
    for _ in range(200):
        print(f'pos: {wheeled_go1_vicon.base_pos}')
        print(f'quat: {wheeled_go1_vicon.base_quat}')
        print(f'lin vel: {wheeled_go1_vicon.base_lin_vel}')
        print(f'raw pos: {wheeled_go1_vicon.vicon_pos_raw}')
        print()
        time.sleep(0.5)


if __name__ == "__main__":
    main()
