"""
Test launch file using SDF model directly.
This should work reliably since plugins are defined in native SDF format.
"""

import os
from launch import LaunchDescription
from launch.actions import ExecuteProcess, SetEnvironmentVariable
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory


def generate_launch_description():
    pkg_ugv_description = get_package_share_directory('ugv_description')
    pkg_ugv_gazebo = get_package_share_directory('ugv_gazebo')
    
    world_file = os.path.join(pkg_ugv_gazebo, 'worlds', 'formation_world.sdf')
    models_path = os.path.join(pkg_ugv_description, 'models')
    
    # Set Gazebo model path
    set_gz_model_path = SetEnvironmentVariable(
        name='GZ_SIM_RESOURCE_PATH',
        value=models_path
    )
    
    # Launch Gazebo with -r flag to auto-run simulation
    gz_sim = ExecuteProcess(
        cmd=['gz', 'sim', '-r', world_file],
        output='screen',
        additional_env={'GZ_SIM_RESOURCE_PATH': models_path}
    )
    
    # Spawn robot using SDF model
    spawn_robot = ExecuteProcess(
        cmd=[
            'gz', 'service', '-s', '/world/formation_world/create',
            '--reqtype', 'gz.msgs.EntityFactory',
            '--reptype', 'gz.msgs.Boolean',
            '--timeout', '5000',
            '--req', 'sdf_filename: "ugv/model.sdf", name: "ugv1", pose: {position: {x: 0, y: 0, z: 0.1}}'
        ],
        output='screen',
        additional_env={'GZ_SIM_RESOURCE_PATH': models_path}
    )
    
    # Bridge for cmd_vel and odometry
    # Note: Diff drive plugin creates topics at /model/{name}/cmd_vel by default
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
        set_gz_model_path,
        gz_sim,
        spawn_robot,
        bridge,
    ])
