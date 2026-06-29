"""Launch trained SAC+ATT behavior-based navigation policy."""

from launch import LaunchDescription
from launch.actions import TimerAction
from launch_ros.actions import Node

from ugv_formation.sim_launch import behavior_simulation_actions


def generate_launch_description():
    controller_node = TimerAction(
        period=8.0,
        actions=[
            Node(
                package="ugv_control",
                executable="behavior_controller",
                name="behavior_controller",
                output="screen",
                parameters=[
                    {
                        "control_rate": 20.0,
                        "model_path": "./checkpoints/episode_100",
                        "dist_robots": 1.5,
                    }
                ],
            )
        ],
    )

    return LaunchDescription([*behavior_simulation_actions(), controller_node])
