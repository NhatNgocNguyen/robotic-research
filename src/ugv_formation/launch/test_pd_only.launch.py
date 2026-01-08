"""
PD-only control launch file (baseline for comparison).
"""

import os
from launch import LaunchDescription
from launch.actions import ExecuteProcess, TimerAction, SetEnvironmentVariable
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory


def generate_launch_description():
    pkg_ugv_description = get_package_share_directory('ugv_description')
    pkg_ugv_gazebo = get_package_share_directory('ugv_gazebo')
    
    world_file = os.path.join(pkg_ugv_gazebo, 'worlds', 'formation_world.sdf')
    models_path = os.path.join(pkg_ugv_description, 'models')
    
    robots = [
        {'name': 'ugv1', 'x': 0.0, 'y': 0.0},
        {'name': 'ugv2', 'x': -3.0, 'y': -2.0},
        {'name': 'ugv3', 'x': -3.0, 'y': 2.0},
    ]
    
    set_gz_model_path = SetEnvironmentVariable(
        name='GZ_SIM_RESOURCE_PATH',
        value=models_path
    )
    
    gz_sim = ExecuteProcess(
        cmd=['gz', 'sim', '-r', world_file],
        output='screen',
        additional_env={'GZ_SIM_RESOURCE_PATH': models_path}
    )
    
    spawn_nodes = []
    bridge_nodes = []
    
    for robot in robots:
        name = robot['name']
        x = robot['x']
        y = robot['y']
        
        spawn_nodes.append(ExecuteProcess(
            cmd=[
                'gz', 'service', '-s', '/world/formation_world/create',
                '--reqtype', 'gz.msgs.EntityFactory',
                '--reptype', 'gz.msgs.Boolean',
                '--timeout', '5000',
                '--req', f'sdf_filename: "ugv/model.sdf", name: "{name}", pose: {{position: {{x: {x}, y: {y}, z: 0.1}}}}'
            ],
            output='screen',
            additional_env={'GZ_SIM_RESOURCE_PATH': models_path}
        ))
        
        bridge_nodes.append(Node(
            package='ros_gz_bridge',
            executable='parameter_bridge',
            name=f'{name}_bridge',
            arguments=[
                f'/model/{name}/cmd_vel@geometry_msgs/msg/Twist]gz.msgs.Twist',
                f'/model/{name}/odometry@nav_msgs/msg/Odometry[gz.msgs.Odometry',
            ],
            remappings=[
                (f'/model/{name}/cmd_vel', f'/{name}/cmd_vel'),
                (f'/model/{name}/odometry', f'/{name}/odom'),
            ],
            output='screen'
        ))
    
    leader_node = TimerAction(
        period=8.0,
        actions=[
            Node(
                package='ugv_formation',
                executable='leader_sine',
                name='leader_sine',
                output='screen',
                parameters=[{
                    'velocity': 0.5,
                    'amplitude': 5.0,
                    'omega': 0.2,
                    'duration': 120.0,
                }]
            )
        ]
    )
    
    # PD-only controller (mode=0)
    controller_node = TimerAction(
        period=8.0,
        actions=[
            Node(
                package='ugv_control',
                executable='formation_controller',
                name='formation_controller',
                output='screen',
                parameters=[{
                    'control_mode': 0,  # PD-only
                    'control_rate': 20.0,
                }]
            )
        ]
    )
    
    return LaunchDescription([
        set_gz_model_path,
        gz_sim,
        *spawn_nodes,
        *bridge_nodes,
        leader_node,
        controller_node,
    ])
