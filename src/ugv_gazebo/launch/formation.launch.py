import os
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, ExecuteProcess
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution, Command
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare
from ament_index_python.packages import get_package_share_directory


def generate_launch_description():
    """Launch Gazebo with formation world and spawn 3 UGVs."""
    
    # Package paths
    pkg_ugv_description = get_package_share_directory('ugv_description')
    pkg_ugv_gazebo = get_package_share_directory('ugv_gazebo')
    
    # World file
    world_file = os.path.join(pkg_ugv_gazebo, 'worlds', 'formation_world.sdf')
    
    # Robot URDF
    urdf_file = os.path.join(pkg_ugv_description, 'urdf', 'robot.urdf.xacro')
    
    # Formation positions (V-formation from paper)
    # Leader at origin, followers offset by Δ₁₂ = (-3, -2), Δ₁₃ = (-3, 2)
    robots = [
        {'name': 'ugv1', 'x': 0.0, 'y': 0.0, 'yaw': 0.0, 'role': 'leader'},
        {'name': 'ugv2', 'x': -3.0, 'y': -2.0, 'yaw': 0.0, 'role': 'follower'},
        {'name': 'ugv3', 'x': -3.0, 'y': 2.0, 'yaw': 0.0, 'role': 'follower'},
    ]
    
    # Launch Gazebo
    gz_sim = ExecuteProcess(
        cmd=['gz', 'sim', '-r', world_file],
        output='screen'
    )
    
    # Create spawn and bridge nodes for each robot
    spawn_nodes = []
    bridge_nodes = []
    robot_state_publishers = []
    
    for robot in robots:
        robot_name = robot['name']
        
        # Generate robot description with namespace
        robot_desc = Command([
            'xacro ', urdf_file,
        ])
        
        # Robot state publisher
        robot_state_pub = Node(
            package='robot_state_publisher',
            executable='robot_state_publisher',
            name='robot_state_publisher',
            namespace=robot_name,
            parameters=[{
                'robot_description': robot_desc,
                'frame_prefix': f"{robot_name}/",
            }],
            output='screen'
        )
        robot_state_publishers.append(robot_state_pub)
        
        # Spawn robot in Gazebo
        spawn_robot = Node(
            package='ros_gz_sim',
            executable='create',
            arguments=[
                '-name', robot_name,
                '-topic', f'/{robot_name}/robot_description',
                '-x', str(robot['x']),
                '-y', str(robot['y']),
                '-z', '0.1',
                '-Y', str(robot['yaw']),
            ],
            output='screen'
        )
        spawn_nodes.append(spawn_robot)
        
        # ROS-Gazebo bridge for each robot
        bridge = Node(
            package='ros_gz_bridge',
            executable='parameter_bridge',
            name=f'{robot_name}_bridge',
            arguments=[
                # Command velocity
                f'/model/{robot_name}/cmd_vel@geometry_msgs/msg/Twist@gz.msgs.Twist',
                # Odometry
                f'/model/{robot_name}/odometry@nav_msgs/msg/Odometry@gz.msgs.Odometry',
                # Joint states
                f'/world/formation_world/model/{robot_name}/joint_state@sensor_msgs/msg/JointState@gz.msgs.Model',
            ],
            remappings=[
                (f'/model/{robot_name}/cmd_vel', f'/{robot_name}/cmd_vel'),
                (f'/model/{robot_name}/odometry', f'/{robot_name}/odom'),
            ],
            output='screen'
        )
        bridge_nodes.append(bridge)
    
    return LaunchDescription([
        gz_sim,
        *robot_state_publishers,
        *spawn_nodes,
        *bridge_nodes,
    ])
