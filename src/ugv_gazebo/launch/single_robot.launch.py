import os
from launch import LaunchDescription
from launch.actions import ExecuteProcess
from launch.substitutions import Command
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory


def generate_launch_description():
    """Launch Gazebo with a single UGV for testing."""
    
    # Package paths
    pkg_ugv_description = get_package_share_directory('ugv_description')
    pkg_ugv_gazebo = get_package_share_directory('ugv_gazebo')
    
    # World file
    world_file = os.path.join(pkg_ugv_gazebo, 'worlds', 'formation_world.sdf')
    
    # Robot URDF
    urdf_file = os.path.join(pkg_ugv_description, 'urdf', 'robot.urdf.xacro')
    
    robot_name = 'ugv1'
    
    # Generate robot description
    robot_desc = Command(['xacro ', urdf_file])
    
    # Launch Gazebo
    gz_sim = ExecuteProcess(
        cmd=['gz', 'sim', '-r', world_file],
        output='screen'
    )
    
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
    
    # Spawn robot in Gazebo
    spawn_robot = Node(
        package='ros_gz_sim',
        executable='create',
        arguments=[
            '-name', robot_name,
            '-topic', f'/{robot_name}/robot_description',
            '-x', '0.0',
            '-y', '0.0',
            '-z', '0.1',
        ],
        output='screen'
    )
    
    # ROS-Gazebo bridge
    bridge = Node(
        package='ros_gz_bridge',
        executable='parameter_bridge',
        name=f'{robot_name}_bridge',
        arguments=[
            f'/model/{robot_name}/cmd_vel@geometry_msgs/msg/Twist@gz.msgs.Twist',
            f'/model/{robot_name}/odometry@nav_msgs/msg/Odometry@gz.msgs.Odometry',
        ],
        remappings=[
            (f'/model/{robot_name}/cmd_vel', f'/{robot_name}/cmd_vel'),
            (f'/model/{robot_name}/odometry', f'/{robot_name}/odom'),
        ],
        output='screen'
    )
    
    return LaunchDescription([
        gz_sim,
        robot_state_pub,
        spawn_robot,
        bridge,
    ])
