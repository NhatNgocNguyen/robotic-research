"""Launch SAC+ATT behavior-based navigation training."""

from launch import LaunchDescription
from launch.actions import TimerAction
from launch_ros.actions import Node

from ugv_formation.sim_launch import behavior_python_env_actions, behavior_simulation_actions


def generate_launch_description():
    trainer_node = TimerAction(
        period=12.0,
        actions=[
            Node(
                package="ugv_control",
                executable="behavior_train_node",
                name="behavior_trainer",
                output="screen",
                parameters=[
                    {
                        "control_rate": 20.0,
                        "max_steps": 1500,
                        "num_episodes": 4000,
                        "checkpoint_interval": 100,
                        "output_dir": "./checkpoints",
                        "train_interval": 4,
                        "train_batch_size": 128,
                    }
                ],
            )
        ],
    )

    return LaunchDescription([*behavior_python_env_actions(), *behavior_simulation_actions(), trainer_node])
