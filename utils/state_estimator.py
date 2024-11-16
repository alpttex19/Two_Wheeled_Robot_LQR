"""
simple state estimator for Go1 robot
original author: <Yuxiang Yang>
"""
import collections
import numpy as np
from filterpy.kalman import KalmanFilter


def convert_to_skew_symmetric(x):
    """
    :param x: ndarray (3,)
    """
    return np.array([[0, -x[2], x[1]], [x[2], 0, -x[0]], [-x[1], x[0], 0]])


class MovingWindowFilter(object):
    """
    a stable O(1) moving filter for incoming data streams.
    we implement the Neumaier's algorithm to calculate the moving window average, which is numerically stable.
    """

    def __init__(self, window_size, dim=3):
        """
        :param window_size: int. the moving window size
        :param dim: int.
        """
        assert window_size > 0
        self._window_size = window_size
        self._value_deque = collections.deque(maxlen=window_size)
        # The moving window sum.
        self._sum = np.zeros(dim)
        # The correction term to compensate numerical precision loss during
        # calculation.
        self._correction = np.zeros(dim)

    def _neumaier_sum(self, value):
        """
        update the moving window sum using Neumaier's algorithm
        for more details please refer to: https://en.wikipedia.org/wiki/Kahan_summation_algorithm#Further_enhancements
        :param value: ndarray. the new value to be added to the window.
        """
        new_sum = self._sum + value
        self._correction = np.where(
            np.abs(self._sum) >= np.abs(value),
            self._correction + (self._sum - new_sum) + value,
            self._correction + (value - new_sum) + self._sum)
        self._sum = new_sum

    def calculate_average(self, new_value):
        """
        computes the moving window average in O(1) time
        :param new_value: ndarray. the new value to enter the moving window
        :return: average of the values in the window
        """
        deque_len = len(self._value_deque)
        if deque_len < self._value_deque.maxlen:
            pass
        else:
            # The left most value to be subtracted from the moving sum.
            self._neumaier_sum(-self._value_deque[0])
        self._neumaier_sum(new_value)
        self._value_deque.append(new_value)
        return (self._sum + self._correction) / self._window_size


class RobotStateEstimator(object):
    """
    estimates base velocity of A1 robot
    the velocity estimator consists of a state estimator for CoM velocity
    two sources of information are used:
        the integrated reading of accelerometer
        the velocity estimation from contact legs
    the readings are fused together using a Kalman Filter
    """

    def __init__(self, robot, acc_filter_window_size=10, ang_vel_filter_window_size=10,
                 accelerometer_variance=np.array([1.42072319e-05, 1.57958752e-05, 8.75317619e-05, 2e-5]),
                 sensor_variance=np.array([0.33705298, 0.14858707, 0.68439632, 0.68]) * 0.03,
                 initial_variance=0.1, use_external_contact_estimator=False):
        """
        initiates the velocity/height estimator
        see filterpy documentation in the link for more details: https://filterpy.readthedocs.io/en/latest/kalman/KalmanFilter.html
        Args:
        :param robot: the robot instance for velocity estimation
        :param accelerometer_variance: noise estimation for accelerometer reading
        :param sensor_variance: noise estimation for motor velocity reading
        :param initial_variance: covariance estimation of initial state
        """
        self.robot = robot
        self._use_external_contact_estimator = use_external_contact_estimator
        self._foot_contact = np.ones(4)
        self.filter = KalmanFilter(dim_x=4, dim_z=4, dim_u=4)
        self.filter.x = np.array([0.0, 0.0, 0.0, self.robot.desired_body_height])  # 分别代表vx, vy, vz, height
        self._initial_variance = initial_variance
        self._accelerometer_variance = accelerometer_variance
        self._sensor_variance = sensor_variance
        self.filter.P = np.eye(4) * self._initial_variance  # state covariance
        self.filter.Q = np.eye(4) * accelerometer_variance
        self.filter.R = np.eye(4) * sensor_variance
        self.filter.H = np.eye(4)  # measurement function (y=H*x)
        self.filter.F = np.eye(4)  # state transition matrix
        self.filter.B = np.eye(4)
        self.ma_filter = MovingWindowFilter(window_size=acc_filter_window_size)
        self._angular_velocity_filter = MovingWindowFilter(window_size=ang_vel_filter_window_size)
        self._angular_velocity = np.zeros(3)
        self._estimated_velocity = np.zeros(3)
        self._estimated_position = np.array([0.0, 0.0, self.robot.desired_body_height])
        self._last_timestamp = 0
        self.observed_velocities = np.zeros(3)
        self.observed_heights = -1.0
        self.reset()

    def reset(self):
        self.filter.x = np.array([0.0, 0.0, 0.0, self.robot.desired_body_height])
        self.filter.P = np.eye(4) * self._initial_variance
        self._last_timestamp = 0
        self._estimated_velocity = self.filter.x.copy()[:3]

    def _compute_delta_time(self):
        if self._last_timestamp == 0.0:
            # first timestamp received, return an estimated delta_time
            delta_time_s = self.robot.control_timestep
        else:
            delta_time_s = self.robot.time_since_reset() - self._last_timestamp
        self._last_timestamp = self.robot.time_since_reset()
        return delta_time_s

    def _get_velocity_and_height_observation(self):
        foot_positions = self.robot.foot_pos_base_frame
        rot_mat = self.robot.base_rot_mat
        ang_vel_cross = convert_to_skew_symmetric(self._angular_velocity)
        observed_velocities, observed_heights = [], []
        if self._use_external_contact_estimator:
            foot_contact = self._foot_contact.copy()
        else:
            foot_contact = self.robot.foot_contact_state
        for leg_id in range(4):
            if foot_contact[leg_id]:
                jacobian = self.robot.jacobian[leg_id * 3:leg_id * 3 + 3, leg_id * 3:leg_id * 3 + 3]
                # only pick the jacobian related to joint motors
                joint_velocities = self.robot.dof_vel[leg_id * 3: (leg_id + 1) * 3]
                leg_velocity_in_base_frame = jacobian.dot(joint_velocities)[:3]
                wheel_vel = self.robot.wheel_dof_vel[leg_id] * self.robot.r
                observed_velocities.append(-rot_mat.dot(leg_velocity_in_base_frame
                                                        + ang_vel_cross.dot(foot_positions[leg_id]))
                                           + self.robot.base_rot_mat_only_yaw.dot(np.array([wheel_vel, 0, 0])))
                # observed_velocities.append(-rot_mat.dot(leg_velocity_in_base_frame
                #                                         + ang_vel_cross.dot(foot_positions[leg_id])))
                observed_heights.append(-rot_mat.dot(foot_positions[leg_id])[2])
        return observed_velocities, observed_heights

    def update_foot_contact(self, foot_contact):
        self._foot_contact = foot_contact.cpu().numpy().reshape(4)

    def update(self):
        """propagate current state estimate with new accelerometer reading"""
        robot_state = self.robot.go1_raw_state
        delta_time_s = self._compute_delta_time()
        sensor_acc = np.array(robot_state.imu.accelerometer)
        rot_mat = self.robot.base_rot_mat
        calibrated_acc = np.zeros(4)
        calibrated_acc[:3] = rot_mat.dot(sensor_acc) + np.array([0.0, 0.0, -9.81])
        calibrated_acc[3] = self._estimated_velocity[2]
        self.filter.predict(u=calibrated_acc * delta_time_s)
        observed_velocities, observed_heights = self._get_velocity_and_height_observation()
        if observed_velocities:
            observed_velocities = np.mean(observed_velocities, axis=0)
            observed_heights = np.mean(observed_heights)
            self.filter.update(np.concatenate((observed_velocities, [observed_heights])))
        self.observed_velocities = observed_velocities
        self.observed_heights = observed_heights
        self._estimated_velocity = self.ma_filter.calculate_average(self.filter.x.copy()[:3])
        self._angular_velocity = self._angular_velocity_filter.calculate_average(np.array(robot_state.imu.gyroscope))
        self._estimated_position += delta_time_s * self._estimated_velocity
        self._estimated_position[2] = self.filter.x.copy()[3]

    @property
    def estimated_velocity(self):
        return self._estimated_velocity.copy()

    @property
    def estimated_position(self):
        return self._estimated_position.copy()

    @property
    def angular_velocity(self):
        return self._angular_velocity

    @property
    def use_external_contact_estimator(self):
        return self._use_external_contact_estimator

    @use_external_contact_estimator.setter
    def use_external_contact_estimator(self, use_external_contact_estimator):
        self._use_external_contact_estimator = use_external_contact_estimator
