"""Launch stage 2 fine-tuning from a stage 1 checkpoint."""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from ament_index_python.packages import get_package_share_directory
import os


def generate_launch_description():
    pkg_share = get_package_share_directory("ugv_formation")
    train_launch = os.path.join(pkg_share, "launch", "train.launch.py")

    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "pretrained_model_path",
                default_value="./checkpoints/stage1/stage1_final",
                description="Stage 1 checkpoint prefix to continue from",
            ),
            DeclareLaunchArgument(
                "num_episodes",
                default_value="4000",
                description="Stage 2 training episodes",
            ),
            DeclareLaunchArgument(
                "output_dir",
                default_value="./checkpoints",
                description="Checkpoint root directory",
            ),
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(train_launch),
                launch_arguments={
                    "training_stage": "2",
                    "pretrained_model_path": LaunchConfiguration("pretrained_model_path"),
                    "num_episodes": LaunchConfiguration("num_episodes"),
                    "output_dir": LaunchConfiguration("output_dir"),
                }.items(),
            ),
        ]
    )
