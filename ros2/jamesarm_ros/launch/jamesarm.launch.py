import xacro
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    urdf = get_package_share_directory("mg400_description") + "/urdf/mg400.urdf.xacro"
    description = xacro.process_file(urdf).toxml()
    return LaunchDescription([
        DeclareLaunchArgument("ip_address", default_value="192.168.1.6"),
        DeclareLaunchArgument("config", default_value=""),
        Node(package="mg400_node", executable="mg400_node_exec", name="mg400_node", namespace="mg400", output="screen",
             parameters=[{"ip_address": LaunchConfiguration("ip_address"), "publish_end_pose": True}]),
        # [cheesecake] The driver refuses moves without the robot's frames
        Node(package="robot_state_publisher", executable="robot_state_publisher", namespace="mg400",
             parameters=[{"robot_description": description}]),
        Node(package="jamesarm_ros", executable="node", output="screen",
             parameters=[{"config": LaunchConfiguration("config")}]),
    ])
