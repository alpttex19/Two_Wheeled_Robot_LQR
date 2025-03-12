import os
import subprocess  # 引入subprocess库
from launch import LaunchDescription
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch.actions import DeclareLaunchArgument
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    package_name = "piper_description"
    urdf_name = "piper_description.urdf"  # 使用xacro格式文件

    ld = LaunchDescription()
    pkg_share = FindPackageShare(package=package_name).find(package_name)
    urdf_model_path = os.path.join(pkg_share, f"urdf/{urdf_name}")

    # 使用subprocess调用xacro命令来生成URDF文件内容
    urdf_content = subprocess.check_output(["xacro", urdf_model_path]).decode("utf-8")
    robot_description = {"robot_description": urdf_content}

    # Declare arguments
    rviz_arg = DeclareLaunchArgument(
        name="left_rvizconfig",
        default_value=str(os.path.join(pkg_share, "rviz/rviz.rviz")),
        description="Absolute path to rviz config file",
    )

    # Joint State Publisher GUI Node
    joint_state_publisher_node = Node(
        package="joint_state_publisher_gui",
        executable="joint_state_publisher_gui",
        name="joint_state_publisher_gui",
        output="screen",
        remappings=[
            ("/joint_states", "/can_right_processed_joint_ctrl"),
        ],
    )

    # Robot State Publisher Node
    left_robot_state_publisher_node = Node(
        package="robot_state_publisher",
        executable="robot_state_publisher",
        name="robot_state_publisher",
        output="screen",
        parameters=[robot_description],
        remappings=[
            ("/joint_states", "/can_right_processed_joint_ctrl"),
        ],
    )

    # RViz Node
    rviz2_node = Node(
        package="rviz2",
        executable="rviz2",
        name="rviz2",
        output="screen",
        arguments=["-d", LaunchConfiguration("left_rvizconfig")],
    )

    # Add all actions
    ld.add_action(rviz_arg)
    # ld.add_action(joint_state_publisher_node)
    ld.add_action(left_robot_state_publisher_node)

    ld.add_action(rviz2_node)

    return ld
