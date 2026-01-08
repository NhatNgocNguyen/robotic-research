"""
Simple test launch file to verify robot movement.
Launches one robot and allows manual control.
"""

import os
from launch import LaunchDescription
from launch.actions import ExecuteProcess, TimerAction
from launch.substitutions import Command
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory


def generate_launch_description():
    pkg_ugv_description = get_package_share_directory('ugv_description')
    pkg_ugv_gazebo = get_package_share_directory('ugv_gazebo')
    
    world_file = os.path.join(pkg_ugv_gazebo, 'worlds', 'formation_world.sdf')
    urdf_file = os.path.join(pkg_ugv_description, 'urdf', 'robot.urdf.xacro')
    
    # Launch Gazebo with -r flag to auto-run simulation
    gz_sim = ExecuteProcess(
        cmd=['gz', 'sim', '-r', world_file],
        output='screen'
    )
    
    robot_desc = Command(['xacro ', urdf_file])
    
    # Robot state publisher
    robot_state_pub = Node(
        package='robot_state_publisher',
        executable='robot_state_publisher',
        namespace='ugv1',
        parameters=[{'robot_description': robot_desc}],
        output='screen'
    )
    
    # Spawn robot
    spawn_robot = Node(
        package='ros_gz_sim',
        executable='create',
        arguments=['-name', 'ugv1', '-topic', '/ugv1/robot_description',
                  '-x', '0', '-y', '0', '-z', '0.2'],
        output='screen'
    )
    
    # Bridge for cmd_vel and odometry
    bridge = Node(
        package='ros_gz_bridge',
        executable='parameter_bridge',
        name='ugv1_bridge',
        arguments=[
            '/model/ugv1/cmd_vel@geometry_msgs/msg/Twist]gz.msgs.Twist',
            '/model/ugv1/odometry@nav_msgs/msg/Odometry[gz.msgs.Odometry',
        ],
        remappings=[
            ('/model/ugv1/cmd_vel', '/ugv1/cmd_vel'),
            ('/model/ugv1/odometry', '/ugv1/odom'),
        ],
        output='screen'
    )
    
    return LaunchDescription([
        gz_sim,
        robot_state_pub,
        spawn_robot,
        bridge,
    ])
