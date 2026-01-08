#!/bin/bash
# Post-build script to create symlinks for ROS2 Python packages
# Run this after: colcon build --symlink-install

INSTALL_DIR="/home/home/prj/ugv_formation/install"

# ugv_control package
mkdir -p "$INSTALL_DIR/ugv_control/lib/ugv_control"
ln -sf "$INSTALL_DIR/ugv_control/bin/formation_controller" "$INSTALL_DIR/ugv_control/lib/ugv_control/formation_controller"
ln -sf "$INSTALL_DIR/ugv_control/bin/pd_controller" "$INSTALL_DIR/ugv_control/lib/ugv_control/pd_controller"
ln -sf "$INSTALL_DIR/ugv_control/bin/training_node" "$INSTALL_DIR/ugv_control/lib/ugv_control/training_node"

# ugv_formation package
mkdir -p "$INSTALL_DIR/ugv_formation/lib/ugv_formation"
ln -sf "$INSTALL_DIR/ugv_formation/bin/leader_sine" "$INSTALL_DIR/ugv_formation/lib/ugv_formation/leader_sine"
ln -sf "$INSTALL_DIR/ugv_formation/bin/leader_waypoint" "$INSTALL_DIR/ugv_formation/lib/ugv_formation/leader_waypoint"
ln -sf "$INSTALL_DIR/ugv_formation/bin/leader_mow" "$INSTALL_DIR/ugv_formation/lib/ugv_formation/leader_mow"

echo "Symlinks created for ROS2 Python package executables"
