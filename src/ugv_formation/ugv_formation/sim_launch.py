"""Shared launch helpers for behavior-based navigation."""

import os

from ament_index_python.packages import get_package_share_directory
from launch.actions import ExecuteProcess, SetEnvironmentVariable, TimerAction
from launch_ros.actions import Node


def behavior_python_env_actions():
    """Env vars for Acados MPC (must match the Python env with casadi/acados_template)."""
    actions = []
    acados_dir = os.path.expanduser("~/acados")
    if os.path.isdir(acados_dir):
        actions.append(SetEnvironmentVariable("ACADOS_SOURCE_DIR", acados_dir))
        lib_dir = os.path.join(acados_dir, "lib")
        ld_path = os.environ.get("LD_LIBRARY_PATH", "")
        actions.append(
            SetEnvironmentVariable(
                "LD_LIBRARY_PATH",
                f"{lib_dir}:{ld_path}" if ld_path else lib_dir,
            )
        )
    return actions


def _headless_by_default():
    """Run Gazebo server-only when no display is available (e.g. WSL without WSLg)."""
    return not os.environ.get("DISPLAY") and not os.environ.get("WAYLAND_DISPLAY")


def behavior_simulation_actions(headless=None):
    pkg_ugv_description = get_package_share_directory("ugv_description")
    pkg_ugv_gazebo = get_package_share_directory("ugv_gazebo")

    world_file = os.path.join(pkg_ugv_gazebo, "worlds", "formation_behavior_world.sdf")
    models_path = os.path.join(pkg_ugv_description, "models")

    robot_names = ["ugv1", "ugv2", "ugv3"]

    if headless is None:
        headless = _headless_by_default()

    gz_env = {
        "GZ_SIM_RESOURCE_PATH": models_path,
        "GZ_IP": "127.0.0.1",
    }

    set_gz_model_path = SetEnvironmentVariable(
        name="GZ_SIM_RESOURCE_PATH",
        value=models_path,
    )
    set_gz_ip = SetEnvironmentVariable(
        name="GZ_IP",
        value="127.0.0.1",
    )

    gz_cmd = ["gz", "sim", "-r"]
    if headless:
        gz_cmd.append("-s")
    gz_cmd.append(world_file)

    gz_sim = ExecuteProcess(
        cmd=gz_cmd,
        output="screen",
        additional_env=gz_env,
    )

    world_name = "formation_world"

    bridge_args = [
        (
            f"/world/{world_name}/control@ros_gz_interfaces/srv/ControlWorld"
            "@gz.msgs.WorldControl@gz.msgs.Boolean"
        ),
        (
            f"/world/{world_name}/set_pose@ros_gz_interfaces/srv/SetEntityPose"
            "@gz.msgs.Pose@gz.msgs.Boolean"
        ),
    ]
    remappings = []

    for name in robot_names:
        bridge_args.extend(
            [
                f"/model/{name}/cmd_vel@geometry_msgs/msg/Twist]gz.msgs.Twist",
                f"/{name}/scan@sensor_msgs/msg/LaserScan[gz.msgs.LaserScan",
                f"/model/{name}/odometry@nav_msgs/msg/Odometry[gz.msgs.Odometry",
            ]
        )
        remappings.append((f"/model/{name}/cmd_vel", f"/{name}/cmd_vel"))
        remappings.append((f"/model/{name}/odometry", f"/{name}/odom"))

    bridge_node = TimerAction(
        period=3.0,
        actions=[
            Node(
                package="ros_gz_bridge",
                executable="parameter_bridge",
                name="behavior_gz_bridge",
                arguments=bridge_args,
                remappings=remappings,
                output="screen",
            )
        ],
    )

    return [set_gz_model_path, set_gz_ip, gz_sim, bridge_node]
