
import numpy as np
import mujoco as mj
import socket, struct, time, threading, os

from config.go1_conf import Robot_Conf
from utils.state_estimator import RobotStateEstimator

sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
over = False

class Wheeled_Go1:
    def __init__(self, robot_type) -> None:
        assert robot_type in ['real', 'mujoco']
        self.robot_type = robot_type
        xml_path = "./resources/wheeled_go1_mjcf/xml/wheeled_go1.xml"
        self.base_body_name = "trunk"
        self.R_wheel_name = ["RR_wheel", "RL_wheel"]
        self.use_vicon = False

        self.model = mj.MjModel.from_xml_path(xml_path)
        self.mj_data = mj.MjData(self.model)
        if self.robot_type == 'real':
            import go1_interface
            from utils.vicon import Vicon
            from utils.isaacgym_utils import quat_to_rpy, quat_rotate

            self.go1_interface = go1_interface.RobotInterface(0xFF)
            if self.use_vicon:
                self.vicon = Vicon()
                self.vicon.reset()  # reset时请保持机器狗背部水平地标准趴姿在地上 
        
        self.state_estimator = RobotStateEstimator(self, use_external_contact_estimator=False)

    def _init_buffers(self):
        self.base_quat = np.zeros(shape=(4,), dtype=np.float32)
        self.base_rpy = np.zeros(shape=(3,), dtype=np.float32)
        self.dof_pos = np.zeros(shape=(12,), dtype=np.float32)
        self.dof_vel = np.zeros(shape=(12,), dtype=np.float32)
        self.wheel_dof_vel = np.zeros(shape=(4,), dtype=np.float32)  # 前为正方向
        self.dof_acc = np.zeros(shape=(12,), dtype=np.float32)
        self.dof_tor_est = np.zeros(shape=(12,), dtype=np.float32)
        self.lin_acc_raw = np.zeros(shape=(3,), dtype=np.float32)
        self.ang_vel_raw = np.zeros(shape=(3,), dtype=np.float32)

        self.base_pos = np.zeros(shape=(3,), dtype=np.float32)
        self.base_lin_vel = np.zeros(shape=(3,), dtype=np.float32)
        self.base_ang_vel = np.zeros(shape=(3,), dtype=np.float32)
        self.base_ang_acc = np.zeros(shape=(3,), dtype=np.float32)
        self.foot_vel_gt = np.zeros(shape=(4, 3), dtype=np.float32)
        self.base_rot_mat = np.zeros(shape=(3, 3), dtype=np.float32)
        self.base_rot_mat_t = np.zeros(shape=(3, 3), dtype=np.float32)
        self.base_rot_mat_only_yaw = np.zeros(shape=(3, 3), dtype=np.float32)
        self.base_rot_mat_without_yaw = np.zeros(shape=(3, 3), dtype=np.float32)
        self.foot_contact_force = np.zeros(shape=(4, 3), dtype=np.float32)  # contact force in the world frame
        self.foot_contact_state = np.zeros(shape=(4,), dtype=np.bool_)
        self.foot_pos_base_frame = np.zeros(shape=(4, 3), dtype=np.float32)
        self.foot_vel_base_frame = np.zeros(shape=(4, 3), dtype=np.float32)
        self.desired_contact_state = np.zeros(shape=(4,), dtype=np.bool_)
        self.original_trot_contact_state = np.zeros(shape=(4,), dtype=np.bool_)
        self.desired_swing_foot_pos_centered_base = np.zeros(shape=(4, 3), dtype=np.float32)
        self.desired_wheel_dof_vel = np.zeros(shape=(4,), dtype=np.bool_)  # 前为正方向
        self.desired_grf = np.zeros(shape=(4, 3), dtype=np.float32)
        self.qp_cost = 0.0
        self.jacobian = np.zeros(shape=(12, 12), dtype=np.float32)
        self.last_desired_contact_state = np.zeros(shape=(4,), dtype=np.bool_)
        self.last_foot_contact_state = np.zeros(shape=(4,), dtype=np.bool_)
        self.last_switch_contact_time = np.zeros(shape=(4,), dtype=np.bool_)
        self.last_switch_foot_pos_centered_base = np.zeros(shape=(4, 3), dtype=np.float32)

        self.dof_init_pos = [i for i in Robot_Conf.default_joint_pos if i not in Robot_Conf.wheel_idx]

    def reset(self):
        if self.robot_type == 'real':
            # 路由表配置
            self.set_routing_table()

            # 轮子电机速度接收线程
            wheel_listener = threading.Thread(target=self.receive_wheel_motor_vel)
            wheel_listener.daemon = True
            wheel_listener.start()

            # send zero command to ensure the connection
            for _ in range(100):
                self.send_leg_motor_command(do_nothing=True)
                self.go1_raw_state = self.go1_interface.receive_observation()
                time.sleep(0.001)

            # stand up
            current_leg_dof_pos = np.array([motor.q for motor in self.go1_raw_state.motorState[0:12]], dtype=np.float32)
            assert np.sum(np.abs(current_leg_dof_pos)) > 1.0, "check the connection, then try again"
            start_time = time.time()
            while True:
                t = time.time() - start_time
                r = min(t, 1)
                desired_leg_dof_pos = r * self.dof_init_pos + (1 - r) * current_leg_dof_pos
                self.send_leg_motor_command(pos=desired_leg_dof_pos,
                                            vel=np.zeros_like(desired_leg_dof_pos),
                                            tor=np.zeros_like(desired_leg_dof_pos),
                                            kp=np.ones_like(desired_leg_dof_pos) * 100.0,
                                            kd=np.ones_like(desired_leg_dof_pos) * 1.0)
                self.send_wheel_motor_command()
                self.unpack_raw_state()
                self.derive_state()
                # 在state_estimator.reset之前, 别调用state_estimator.update, 否则可能出现估计错误
                self.check_termination()
                time.sleep(0.001)
                if t >= 6.0:
                    break
                self.last_reset_time = time.time()
        elif self.robot_type == 'mujoco':
            self.mj_data.qpos[0:3] = Robot_Conf.base_pos
            self.mj_data.qpos[3:7] = Robot_Conf.base_quat
            self.mj_data.qpos[[i + 7 for i in self.leg_joint_indexes]] = self.dof_init_pos
            self.mj_data.qvel[:] = 0.0
            for _ in range(80):
                self.step_low_level({'pos': self.dof_init_pos,
                                     'kp': np.zeros(shape=(12,), dtype=np.float32) + 100.0,
                                     'vel': np.zeros(shape=(12,), dtype=np.float32),
                                     'kd': np.zeros(shape=(12,), dtype=np.float32) + 1.0,
                                     'tor': np.zeros(shape=(12,), dtype=np.float32)})
            self.last_reset_time = self.mj_data.time
        self.common_step_counter = 0
        self.state_estimator.reset()
        self.base_pos = Robot_Conf.base_pos
        self.base_lin_vel *= 0.0
        self.base_ang_vel *= 0.0
        self.base_lin_vel_base_frame *= 0.0
        self.base_ang_vel_base_frame *= 0.0
        self.derive_state()
        self.last_desired_contact_state = self.desired_contact_state.copy()
        self.last_foot_contact_state = self.foot_contact_state.copy()
        self.last_switch_contact_time = np.array(object=[self.time_since_reset()] * 4, dtype=np.float32)
        self.last_switch_foot_pos_centered_base = self.foot_pos_base_frame.copy()

   
    @staticmethod
    def set_routing_table():
        # 若有线连接机器狗, 可能需要配置一下路由表
        password = 'wr'  # sudo密码
        network_card = 'enx6c1ff7061d19'  # 连接狗狗的网卡名字, 可用ifconfig来查看
        # 让发往192.168.123.x的数据从连接狗狗的网卡发出
        # 192.168.123.x是宇树狗内部各个板载系统在其狗身上的路由器的IP, 192.168.125.161是网关
        os.system(f'echo {password} | sudo -S ip route add 192.168.123.0/24 via 192.168.125.161 dev {network_card}')
        # echo "wr" | sudo -S ip route add 192.168.123.0/24 via 192.168.125.161 dev enx6c1ff7061d19
        os.system('ping -c 3 -i 0.2 192.168.123.10')  # ping三下, 间隔0.2s
    
    @staticmethod
    def send_wheel_motor_command(ip='192.168.123.15', port=12345,
                                 dq=np.array([0.0, 0.0, 0.0, 0.0], dtype=np.float32),
                                 kd=np.array([5.0, 5.0, 5.0, 5.0], dtype=np.float32)):
        number_list = np.concatenate([dq, kd], axis=0)[[1, 0, 3, 2, 5, 4, 7, 6]]
        trans = np.array([1.0, -1.0, 1.0, -1.0, 1.0, 1.0, 1.0, 1.0], dtype=np.float32)
        number_list = (number_list * trans).tolist()
        sock.sendto(struct.pack('8f', *number_list), (ip, port))

    def receive_wheel_motor_vel(self):
        m_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        m_sock.bind(('0.0.0.0', 12345))
        while not over:
            data, addr = m_sock.recvfrom(1024)  # 缓冲区大小为 1024 字节
            if addr[0] == '192.168.123.161':  # 检查数据来源 IP
                vel = struct.unpack('4f', data)
                trans = np.array([1.0, -1.0, 1.0, -1.0], dtype=np.float32)
                self.wheel_dof_vel = (np.array(vel, dtype=np.float32) * trans)[[1, 0, 3, 2]]
        m_sock.close()
    
    def send_leg_motor_command(self, do_nothing=False, pos=None,
                               vel=np.zeros(shape=(12,), dtype=np.float32),
                               tor=np.zeros(shape=(12,), dtype=np.float32),
                               kp=np.zeros(shape=(12,), dtype=np.float32) + 100.0,
                               kd=np.zeros(shape=(12,), dtype=np.float32) + 1.0):
        if do_nothing:
            pos = np.zeros(shape=12, dtype=np.float32)
            kp = np.zeros(shape=12, dtype=np.float32)
            vel = np.zeros(shape=12, dtype=np.float32)
            kd = np.zeros(shape=12, dtype=np.float32) + 1.0
            tor = np.zeros(shape=12, dtype=np.float32)
        else:
            assert pos is not None
        low_cmd = np.zeros(shape=60, dtype=np.float32)
        low_cmd[0::5] = pos  # desired pos
        low_cmd[1::5] = kp  # kp
        low_cmd[2::5] = vel  # desired vel
        low_cmd[3::5] = kd  # kd, 阻尼
        low_cmd[4::5] = tor  # desired extra torque
        self.go1_interface.send_command(low_cmd)
        self.last_send_time = time.time()
    
    
    def unpack_raw_state(self):
        if self.robot_type == 'real':
            self.go1_raw_state = self.go1_interface.receive_observation()
            motor_list = self.go1_raw_state.motorState[0:12]
            self.dof_pos = np.array([motor.q for motor in motor_list], dtype=np.float32)
            self.dof_vel = np.array([motor.dq for motor in motor_list], dtype=np.float32)
            self.dof_acc = np.array([motor.ddq for motor in motor_list], dtype=np.float32)
            self.dof_tor_est = np.array([motor.tauEst for motor in motor_list], dtype=np.float32)
            self.base_quat[0:3] = np.array(self.go1_raw_state.imu.quaternion, dtype=np.float32)[1:4]
            self.base_quat[3] = self.go1_raw_state.imu.quaternion[0]
            base_rpy = np.array(self.go1_raw_state.imu.rpy, dtype=np.float32)
            self.base_rpy = np.where(np.greater_equal(base_rpy, np.pi), base_rpy - 2.0 * np.pi, base_rpy)  # -pi ~ pi
            self.lin_acc_raw = np.array(self.go1_raw_state.imu.accelerometer, dtype=np.float32)
            self.ang_vel_raw = np.array(self.go1_raw_state.imu.gyroscope, dtype=np.float32)
        elif self.robot_type == 'mujoco':
            self.dof_pos = self.mj_data.qpos.astype(np.float32)[[i + 7 for i in self.leg_joint_indexes]]
            self.dof_vel = self.mj_data.qvel.astype(np.float32)[[i + 6 for i in self.leg_joint_indexes]]
            self.wheel_dof_vel = self.mj_data.qvel.astype(np.float32)[[i + 6 for i in self.wheel_joint_indexes]]
            self.wheel_dof_vel[[0, 2]] *= -1.0
            quat = self.mj_data.sensor("BaseQuatWorldFrame").data.astype(np.float32)  # w, x, y, z
            self.base_quat = np.array([quat[1], quat[2], quat[3], quat[0]], dtype=np.float32)  # x, y, z, w
            base_rpy = quat_to_rpy(self.base_quat)
            self.base_rpy = np.where(np.greater_equal(base_rpy, np.pi), base_rpy - 2.0 * np.pi, base_rpy)  # -pi ~ pi
            self.go1_raw_state.imu.accelerometer = self.mj_data.sensor("BaseLinAccBaseFrame").data.astype(np.float32)
            self.go1_raw_state.imu.gyroscope = self.mj_data.sensor("BaseAngVelBaseFrame").data.astype(np.float32)
            self.lin_acc_raw = self.go1_raw_state.imu.accelerometer.copy()
            self.ang_vel_raw = self.go1_raw_state.imu.gyroscope.copy()


    def derive_state(self):
        # quantity from state estimator
        self.base_pos = self.state_estimator.estimated_position
        self.base_lin_vel = self.state_estimator.estimated_velocity
        self.base_ang_vel = self.base_rot_mat_t.dot(self.state_estimator.angular_velocity)
        self.base_lin_vel_base_frame = self.base_rot_mat_t.dot(self.state_estimator.estimated_velocity)
        self.base_ang_vel_base_frame = self.state_estimator.angular_velocity

        if self.robot_type == 'real' and self.use_vicon:
            self.base_pos_gt = self.vicon.base_pos.copy()
            self.base_lin_vel_gt = self.vicon.base_lin_vel.copy()
            self.base_lin_vel_base_frame_gt = self.base_rot_mat_t.dot(self.base_lin_vel_gt)
        elif self.robot_type == 'mujoco':
            self.base_pos_gt = self.mj_data.sensor("BasePosWorldFrame").data.astype(np.float32)
            self.base_lin_vel_gt = self.mj_data.sensor("BaseLinVelWorldFrame").data.astype(np.float32)
            self.base_ang_vel_gt = self.mj_data.sensor("BaseAngVelWorldFrame").data.astype(np.float32)
            self.base_lin_vel_base_frame_gt = self.mj_data.sensor("BaseLinVelBaseFrame").data.astype(np.float32)
            self.base_ang_vel_base_frame_gt = self.mj_data.sensor("BaseAngVelBaseFrame").data.astype(np.float32)
            self.base_ang_acc = self.mj_data.sensor("BaseAngAccWorldFrame").data.astype(np.float32)
            self.foot_vel_gt = np.stack([self.mj_data.sensor("FRLinVelWorldFrame").data.astype(np.float32),
                                         self.mj_data.sensor("FLLinVelWorldFrame").data.astype(np.float32),
                                         self.mj_data.sensor("RRLinVelWorldFrame").data.astype(np.float32),
                                         self.mj_data.sensor("RLLinVelWorldFrame").data.astype(np.float32)], axis=0)
            self.foot_contact_force *= 0.0
            geom_name_to_idx = {"FR_wheel": 0, "FL_wheel": 1, "RR_wheel": 2, "RL_wheel": 3}
            for i in range(len(self.mj_data.contact)):
                geom1_name = self.model.geom(self.mj_data.contact.geom1[i]).name
                geom2_name = self.model.geom(self.mj_data.contact.geom2[i]).name
                if "floor" != geom1_name or "wheel" not in geom2_name:
                    continue
                force_torque_contact_frame = np.zeros(shape=(6,), dtype=np.float64)
                assert np.sum(np.abs(force_torque_contact_frame[3:6])) <= 0.01, "torque should be zero"
                mj.mj_contactForce(self.model, self.mj_data, i, force_torque_contact_frame)
                grf_world_frame = np.zeros(shape=(3,), dtype=np.float64)
                mj.mju_mulMatTVec(grf_world_frame, self.mj_data.contact.frame[i, :].reshape((3, 3)),
                                      force_torque_contact_frame[0:3])
                idx = geom_name_to_idx[geom2_name]
                self.foot_contact_force[idx, :] += grf_world_frame  # 有时候同一个geom可能有多个接触点位, 简单起见, 直接加起来

        if self.cheat_mode:
            if self.robot_type == 'real' and self.use_vicon:
                self.base_pos = self.base_pos_gt.copy()
                self.base_lin_vel = self.base_lin_vel_gt.copy()
                self.base_lin_vel_base_frame = self.base_lin_vel_base_frame_gt.copy()
            if self.robot_type == 'mujoco':
                self.base_pos = self.base_pos_gt.copy()
                self.base_lin_vel = self.base_lin_vel_gt.copy()
                self.base_ang_vel = self.base_ang_vel_gt.copy()
                self.base_lin_vel_base_frame = self.base_lin_vel_base_frame_gt.copy()
                self.base_ang_vel_base_frame = self.base_ang_vel_base_frame_gt.copy()

        # whole body kinematics
        whole_dof_pos = np.zeros(shape=(16,), dtype=np.float32)
        whole_dof_pos[self.leg_joint_indexes] = self.dof_pos
        self.mjc_data_for_cmpt.qpos = np.concatenate([self.base_pos, self.base_quat[3:4],
                                                      self.base_quat[0:3], whole_dof_pos])
        whole_dof_vel = np.zeros(shape=(16,), dtype=np.float32)
        whole_dof_vel[self.leg_joint_indexes] = self.dof_vel
        whole_dof_vel[self.wheel_joint_indexes] = self.wheel_dof_vel * np.array([-1, 1, -1, 1])
        self.mjc_data_for_cmpt.qvel = np.concatenate([self.base_lin_vel, self.base_ang_vel, whole_dof_vel])
        mj.mj_forward(self.mjc_model_for_cmpt, self.mjc_data_for_cmpt)
        M = np.zeros(shape=(22, 22), dtype=np.float64)
        mj.mj_fullM(self.mjc_model_for_cmpt, M, self.mjc_data_for_cmpt.qM)
        C = self.mjc_data_for_cmpt.qfrc_bias
        self.M = M.astype(np.float32)
        self.C = C.astype(np.float32)

    def check_termination(self):
        gravity_rot = quat_rotate(self.base_quat, np.array([0.0, 0.0, 1.0], dtype=np.float32))
        if gravity_rot[2] < 0 or self.go1_interface.terminate():
            self.termination = True
            exit(-1)