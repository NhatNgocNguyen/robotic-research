"""Gazebo Harmonic helpers for behavior-based navigation (paper-style reset)."""

import math
import subprocess
import time

from geometry_msgs.msg import Pose
from rclpy.callback_groups import ReentrantCallbackGroup
from ros_gz_interfaces.msg import WorldControl, WorldReset
from ros_gz_interfaces.msg import Entity
from ros_gz_interfaces.srv import ControlWorld, SetEntityPose

SET_POSE_DELAY_S = 0.05
SET_POSE_RETRIES = 2
SERVICE_WAIT_S = 10.0
SERVICE_CALL_TIMEOUT_S = 2.0
SENSOR_SETTLE_S = 0.1
GZ_SERVICE_TIMEOUT_MS = 2000


class PoseSyncer:
    """Set model poses via ROS SetEntityPose bridge, with gz CLI fallback."""

    def __init__(self, node, world_name="formation_world", logger=None):
        self._node = node
        self._world_name = world_name
        self._logger = logger
        self._service_ready = False
        self._cb_group = ReentrantCallbackGroup()
        self._client = node.create_client(
            SetEntityPose,
            f"/world/{world_name}/set_pose",
            callback_group=self._cb_group,
        )

    def _wait_for_service(self):
        if self._service_ready and self._client.service_is_ready():
            return True
        if not self._client.wait_for_service(timeout_sec=SERVICE_WAIT_S):
            if self._logger:
                self._logger.warn(
                    f"SetEntityPose not available at /world/{self._world_name}/set_pose "
                    "(is the ros_gz_bridge set_pose service running?)"
                )
            return False
        self._service_ready = True
        return True

    def _set_pose_via_gz(self, model_name, x, y, z, yaw):
        qw = math.cos(yaw / 2.0)
        qz = math.sin(yaw / 2.0)
        req = (
            f'name: "{model_name}", '
            f"position: {{x: {float(x)}, y: {float(y)}, z: {float(z)}}}, "
            f"orientation: {{w: {float(qw)}, z: {float(qz)}}}"
        )
        try:
            proc = subprocess.run(
                [
                    "gz",
                    "service",
                    "-s",
                    f"/world/{self._world_name}/set_pose",
                    "--reqtype",
                    "gz.msgs.Pose",
                    "--reptype",
                    "gz.msgs.Boolean",
                    "--timeout",
                    str(GZ_SERVICE_TIMEOUT_MS),
                    "--req",
                    req,
                ],
                capture_output=True,
                text=True,
                timeout=3.0,
                check=False,
            )
            return "data: true" in proc.stdout
        except Exception as exc:
            if self._logger:
                self._logger.debug(f"gz set_pose fallback failed for {model_name}: {exc}")
            return False

    def set_model_pose(self, model_name, x, y, z, yaw=0.0):
        qw = math.cos(yaw / 2.0)
        qz = math.sin(yaw / 2.0)

        req = SetEntityPose.Request()
        req.entity = Entity(name=model_name, type=Entity.MODEL)
        req.pose = Pose()
        req.pose.position.x = float(x)
        req.pose.position.y = float(y)
        req.pose.position.z = float(z)
        req.pose.orientation.w = float(qw)
        req.pose.orientation.z = float(qz)

        last_error = "service unavailable"
        if self._wait_for_service():
            for attempt in range(SET_POSE_RETRIES):
                try:
                    resp = self._client.call(req, timeout_sec=SERVICE_CALL_TIMEOUT_S)
                    if resp is not None and resp.success:
                        time.sleep(SET_POSE_DELAY_S)
                        return True
                    if resp is None:
                        last_error = "service call timed out"
                    else:
                        last_error = "service returned success=false"
                except Exception as exc:
                    last_error = str(exc)
                time.sleep(0.1 * (attempt + 1))

        if self._set_pose_via_gz(model_name, x, y, z, yaw):
            time.sleep(SET_POSE_DELAY_S)
            return True

        if self._logger:
            self._logger.warn(f"set_pose failed for {model_name}: {last_error}")
        return False

    def reset_robots(self, robot_names, poses):
        failed = []
        for name, pose in zip(robot_names, poses):
            ok = self.set_model_pose(
                name,
                pose["x"],
                pose["y"],
                pose["z"],
                pose.get("yaw", 0.0),
            )
            if not ok:
                failed.append(name)
        return failed

    def sync_goal_marker(self, goal_x, goal_y, z=0.1):
        return self.set_model_pose("goal", goal_x, goal_y, z)

    def sync_obstacles(self, obstacle_poses):
        names = ["obstacle_1", "obstacle_2", "obstacle_3"]
        failed = []
        for name, pose in zip(names, obstacle_poses):
            ok = self.set_model_pose(name, pose["x"], pose["y"], pose.get("z", 0.25))
            if not ok:
                failed.append(name)
        return failed


class GazeboEpisodeReset:
    """Paper-style episode reset: reset sim -> pause -> teleport -> unpause."""

    def __init__(self, node, world_name="formation_world", logger=None):
        self._node = node
        self._world_name = world_name
        self._logger = logger
        self._cb_group = ReentrantCallbackGroup()
        self._control_client = node.create_client(
            ControlWorld,
            f"/world/{world_name}/control",
            callback_group=self._cb_group,
        )
        self._pose_syncer = PoseSyncer(node, world_name, logger)

    def _wait_for_control(self):
        return self._control_client.wait_for_service(timeout_sec=SERVICE_WAIT_S)

    def _control_world_gz(self, pause=None, reset_all=False):
        parts = []
        if pause is not None:
            parts.append(f"pause: {'true' if pause else 'false'}")
        if reset_all:
            parts.append("reset: {all: true}")
        req = ", ".join(parts)
        if not req:
            return True
        try:
            proc = subprocess.run(
                [
                    "gz",
                    "service",
                    "-s",
                    f"/world/{self._world_name}/control",
                    "--reqtype",
                    "gz.msgs.WorldControl",
                    "--reptype",
                    "gz.msgs.Boolean",
                    "--timeout",
                    str(GZ_SERVICE_TIMEOUT_MS),
                    "--req",
                    req,
                ],
                capture_output=True,
                text=True,
                timeout=3.0,
                check=False,
            )
            return "data: true" in proc.stdout
        except Exception:
            return False

    def _control_world(self, pause=None, reset_all=False):
        if not self._wait_for_control():
            if self._logger:
                self._logger.warn(
                    f"ControlWorld not available at /world/{self._world_name}/control "
                    "(is the ros_gz_bridge control service running?)"
                )
            return self._control_world_gz(pause=pause, reset_all=reset_all)

        req = ControlWorld.Request()
        req.world_control = WorldControl()
        if pause is not None:
            req.world_control.pause = bool(pause)
        if reset_all:
            req.world_control.reset = WorldReset(all=True)

        try:
            resp = self._control_client.call(req, timeout_sec=SERVICE_CALL_TIMEOUT_S)
        except Exception as exc:
            if self._logger:
                self._logger.warn(f"ControlWorld call failed: {exc}")
            return self._control_world_gz(pause=pause, reset_all=reset_all)

        if resp is None:
            if self._logger:
                self._logger.warn("ControlWorld call timed out")
            return self._control_world_gz(pause=pause, reset_all=reset_all)
        if not resp.success:
            if self._logger:
                self._logger.warn("ControlWorld returned success=false")
            return self._control_world_gz(pause=pause, reset_all=reset_all)
        return True

    def reset_episode(self, robot_names, robot_poses, goal_x, goal_y, obstacle_poses=None):
        """Match env_coop.reset(): reset_simulation, pause, set states, unpause."""
        if not self._control_world(reset_all=True):
            if self._logger:
                self._logger.warn("World reset failed; continuing with pose teleport only")

        if not self._control_world(pause=True):
            if self._logger:
                self._logger.warn("Failed to pause physics before teleport")

        failed = self._pose_syncer.reset_robots(robot_names, robot_poses)
        if not self._pose_syncer.sync_goal_marker(goal_x, goal_y):
            failed.append("goal")
        if obstacle_poses is not None:
            obs_failed = self._pose_syncer.sync_obstacles(obstacle_poses)
            failed.extend(obs_failed)

        if not self._control_world(pause=False):
            if self._logger:
                self._logger.warn("Failed to unpause physics after teleport")

        time.sleep(SENSOR_SETTLE_S)
        return failed

    def sync_goal_marker(self, goal_x, goal_y, z=0.1):
        return self._pose_syncer.sync_goal_marker(goal_x, goal_y, z)

    def sync_obstacles(self, obstacle_poses):
        return self._pose_syncer.sync_obstacles(obstacle_poses)
