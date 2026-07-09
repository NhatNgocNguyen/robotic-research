"""Launch paper-style two-stage SAC+ATT curriculum training."""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, TimerAction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

from ugv_formation.sim_launch import behavior_python_env_actions, behavior_simulation_actions


def generate_launch_description():
    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "training_stage",
                default_value="0",
                description="0=full curriculum, 1=stage1 only, 2=stage2 only",
            ),
            DeclareLaunchArgument(
                "stage1_episodes",
                default_value="4000",
                description="Stage 1 episodes (empty room, no obstacles)",
            ),
            DeclareLaunchArgument(
                "stage2_episodes",
                default_value="4000",
                description="Stage 2 episodes (random obstacles)",
            ),
            DeclareLaunchArgument(
                "num_episodes",
                default_value="4000",
                description="Episodes when running a single stage (1 or 2) only",
            ),
            DeclareLaunchArgument(
                "checkpoint_interval",
                default_value="100",
                description="Save checkpoint every N episodes per stage",
            ),
            DeclareLaunchArgument(
                "output_dir",
                default_value="./checkpoints",
                description="Checkpoint root directory",
            ),
            DeclareLaunchArgument(
                "pretrained_model_path",
                default_value="",
                description="Required for training_stage=2 (stage 1 checkpoint prefix)",
            ),
            DeclareLaunchArgument(
                "control_rate",
                default_value="20.0",
                description="Control / training step rate (Hz)",
            ),
            DeclareLaunchArgument(
                "max_steps",
                default_value="1500",
                description="Max steps per episode",
            ),
            DeclareLaunchArgument(
                "train_interval",
                default_value="4",
                description="SAC update every N environment steps",
            ),
            DeclareLaunchArgument(
                "train_batch_size",
                default_value="128",
                description="SAC minibatch size",
            ),
            *behavior_python_env_actions(),
            *behavior_simulation_actions(),
            TimerAction(
                period=12.0,
                actions=[
                    Node(
                        package="ugv_control",
                        executable="behavior_train_node",
                        name="behavior_trainer",
                        output="screen",
                        parameters=[
                            {
                                "control_rate": LaunchConfiguration("control_rate"),
                                "max_steps": LaunchConfiguration("max_steps"),
                                "num_episodes": LaunchConfiguration("num_episodes"),
                                "checkpoint_interval": LaunchConfiguration("checkpoint_interval"),
                                "output_dir": LaunchConfiguration("output_dir"),
                                "training_stage": LaunchConfiguration("training_stage"),
                                "stage1_episodes": LaunchConfiguration("stage1_episodes"),
                                "stage2_episodes": LaunchConfiguration("stage2_episodes"),
                                "pretrained_model_path": LaunchConfiguration("pretrained_model_path"),
                                "train_interval": LaunchConfiguration("train_interval"),
                                "train_batch_size": LaunchConfiguration("train_batch_size"),
                            }
                        ],
                    )
                ],
            ),
        ]
    )
