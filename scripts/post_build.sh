#!/bin/bash
# Post-build script to create symlinks for ROS2 Python packages
# Run this after: colcon build --symlink-install

INSTALL_DIR="$(pwd)/install"

mkdir -p "$INSTALL_DIR/ugv_control/lib/ugv_control"
ln -sf "$INSTALL_DIR/ugv_control/bin/behavior_train_node" "$INSTALL_DIR/ugv_control/lib/ugv_control/behavior_train_node"
ln -sf "$INSTALL_DIR/ugv_control/bin/behavior_controller" "$INSTALL_DIR/ugv_control/lib/ugv_control/behavior_controller"
ln -sf "$INSTALL_DIR/ugv_control/bin/behavior_eval_node" "$INSTALL_DIR/ugv_control/lib/ugv_control/behavior_eval_node"

mkdir -p "$INSTALL_DIR/ugv_formation/lib/ugv_formation"
ln -sf "$INSTALL_DIR/ugv_formation/bin/world_pose_relay" "$INSTALL_DIR/ugv_formation/lib/ugv_formation/world_pose_relay"

# Use the active env Python when ML/MPC deps live outside system /usr/bin/python3.
if [ -n "$VIRTUAL_ENV" ] && [ -x "$VIRTUAL_ENV/bin/python3" ]; then
    PYTHON="$VIRTUAL_ENV/bin/python3"
elif [ -n "$CONDA_PREFIX" ] && [ -x "$CONDA_PREFIX/bin/python3" ]; then
    PYTHON="$CONDA_PREFIX/bin/python3"
elif [ -x "$HOME/myenv/bin/python3" ]; then
    PYTHON="$HOME/myenv/bin/python3"
else
    PYTHON=""
fi

if [ -n "$PYTHON" ]; then
    for exe in behavior_train_node behavior_controller behavior_eval_node; do
        target="$INSTALL_DIR/ugv_control/bin/$exe"
        if [ -f "$target" ]; then
            sed -i "1s|^#!/usr/bin/python3|#!$PYTHON|" "$target"
            echo "Patched $exe shebang -> $PYTHON"
        fi
    done
    relay="$INSTALL_DIR/ugv_formation/bin/world_pose_relay"
    if [ -f "$relay" ]; then
        sed -i "1s|^#!/usr/bin/python3|#!$PYTHON|" "$relay"
        echo "Patched world_pose_relay shebang -> $PYTHON"
    fi
fi

echo "Symlinks created for ROS2 Python package executables"
