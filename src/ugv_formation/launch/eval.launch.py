"""Launch paper-style evaluation for a trained SAC+ATT policy."""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, TimerAction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

from ugv_formation.sim_launch import behavior_python_env_actions, behavior_simulation_actions


def generate_launch_description():
    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "model_path",
                default_value="./checkpoints/stage2/stage2_final",
                description="Checkpoint prefix (no file extension)",
            ),
            DeclareLaunchArgument(
                "num_trials",
                default_value="100",
                description="Trials per scenario (paper uses 1000)",
            ),
            DeclareLaunchArgument(
                "max_steps",
                default_value="1500",
                description="Max steps per trial",
            ),
            DeclareLaunchArgument(
                "dist_robots",
                default_value="1.5",
                description="Fixed inter-robot distance (m)",
            ),
            DeclareLaunchArgument(
                "output_dir",
                default_value="./eval_results",
                description="Directory for eval_results.json",
            ),
            DeclareLaunchArgument(
                "scenario",
                default_value="all",
                description="all | no_obstacles | with_obstacles",
            ),
            DeclareLaunchArgument(
                "use_mpc",
                default_value="true",
                description="Enable MPC safety filter during evaluation",
            ),
            DeclareLaunchArgument(
                "control_rate",
                default_value="20.0",
                description="Control rate (Hz)",
            ),
            *behavior_python_env_actions(),
            *behavior_simulation_actions(),
            TimerAction(
                period=12.0,
                actions=[
                    Node(
                        package="ugv_control",
                        executable="behavior_eval_node",
                        name="behavior_evaluator",
                        output="screen",
                        parameters=[
                            {
                                "control_rate": LaunchConfiguration("control_rate"),
                                "max_steps": LaunchConfiguration("max_steps"),
                                "num_trials": LaunchConfiguration("num_trials"),
                                "model_path": LaunchConfiguration("model_path"),
                                "dist_robots": LaunchConfiguration("dist_robots"),
                                "output_dir": LaunchConfiguration("output_dir"),
                                "scenario": LaunchConfiguration("scenario"),
                                "use_mpc": LaunchConfiguration("use_mpc"),
                            }
                        ],
                    )
                ],
            ),
        ]
    )
