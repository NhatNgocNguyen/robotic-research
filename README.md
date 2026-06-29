# hawkbot-sim

ROS 2 + Gazebo Harmonic simulation for **SAC+ATT** behavior-based cooperative navigation with 3 differential-drive UGVs.

Implementation of the approach from [*Safe Multi-Agent Reinforcement Learning for Behavior-Based Cooperative Navigation*](https://ieeexplore.ieee.org/abstract/document/10964685) (RA-L 2025).

## Overview

| Component | Description |
|-----------|-------------|
| Robots | 3 UGVs (`ugv1`, `ugv2`, `ugv3`) with diff-drive + 2D lidar (40 rays) |
| Algorithm | SAC actor + centralized attention critic + optional MPC safety filter |
| Task | Cooperative navigation to a shared goal while maintaining inter-robot distance |
| Simulator | Gazebo Harmonic (`gz sim`) with GUI |

## Requirements

- Ubuntu 24.04
- [ROS 2 Jazzy](https://docs.ros.org/en/jazzy/)
- Gazebo Harmonic (`gz sim`, via `ros-jazzy-ros-gz`)
- Python 3.12
- PyTorch, NumPy
- **Required:** [Acados](https://github.com/acados/acados) + CasADi (same as the paper repo — RL actions are filtered through MPC before reaching the robot)

Install ROS/Gazebo dependencies:

```bash
sudo apt install ros-jazzy-ros-gz ros-jazzy-ros-gz-bridge
```

Install MPC dependencies (match `Behavior-based_Navigation`):

```bash
pip install casadi numpy scipy
# Build acados from source and install acados_template — see Behavior-based_Navigation/README.md
export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:/path/to/acados/lib
export ACADOS_SOURCE_DIR=/path/to/acados
```

## Build

```bash
cd ~/Research/Robotic/hawkbot-sim   # or your clone path
source /opt/ros/jazzy/setup.bash
colcon build --symlink-install
./scripts/post_build.sh              # required for Python executables
source install/setup.bash
```

Re-run `colcon build` and `./scripts/post_build.sh` after changing Python code.

## Run

### Train

```bash
source /opt/ros/jazzy/setup.bash
source install/setup.bash

ros2 launch ugv_formation train.launch.py
```

This starts Gazebo, spawns 3 UGVs, and runs the SAC+ATT training loop at 20 Hz.

Checkpoints are saved to `./checkpoints/` (every 100 episodes by default).

**Launch parameters** (optional):

```bash
ros2 launch ugv_formation train.launch.py \
  num_episodes:=1000 \
  checkpoint_interval:=50 \
  output_dir:=./checkpoints
```

| Parameter | Default | Description |
|-----------|---------|-------------|
| `control_rate` | `20.0` | Control / training step rate (Hz) |
| `max_steps` | `1500` | Steps per episode |
| `num_episodes` | `4000` | Total training episodes |
| `checkpoint_interval` | `100` | Save model every N episodes |
| `output_dir` | `./checkpoints` | Checkpoint directory |

### Test a trained policy

```bash
ros2 launch ugv_formation test.launch.py \
  model_path:=./checkpoints/episode_100
```

| Parameter | Default | Description |
|-----------|---------|-------------|
| `model_path` | `./checkpoints/episode_100` | Checkpoint prefix (no file extension) |
| `dist_robots` | `1.5` | Desired inter-robot distance (m) |
| `control_rate` | `20.0` | Control rate (Hz) |

A checkpoint prefix `episode_100` loads these files:

- `episode_100_actor`
- `episode_100_central_attention`
- (+ optimizer state files)

## Verify simulation

In a second terminal (while training or testing is running):

```bash
source install/setup.bash
ros2 topic list | grep -E "ugv|scan"
ros2 topic hz /ugv1/scan
```

You should see `/ugv1/odom`, `/ugv1/scan`, etc.

## Project structure

```
hawkbot-sim/
├── src/
│   ├── ugv_description/
│   │   └── models/ugv_behavior/       # UGV SDF + gpu_lidar
│   ├── ugv_gazebo/
│   │   └── worlds/
│   │       └── formation_behavior_world.sdf
│   ├── ugv_control/
│   │   └── ugv_control/
│   │       ├── behavior/              # SAC+ATT, replay buffer, MPC, env logic
│   │       ├── behavior_train_node.py
│   │       └── behavior_controller.py
│   └── ugv_formation/
│       ├── launch/
│       │   ├── train.launch.py
│       │   └── test.launch.py
│       └── ugv_formation/sim_launch.py
├── scripts/post_build.sh
└── checkpoints/                       # created during training (gitignored)
```

## Algorithm

- **Actor (per agent)**: CNN over 40-ray lidar + MLP over 12D state → linear/angular velocity
- **Critic**: Centralized attention over all 3 agents (dual Q-networks)
- **Safety**: MPC filter clamps RL actions (Acados); passthrough if Acados is not installed
- **Reward**: Inter-robot distance, goal distance, MPC tracking error, collision penalty

## Troubleshooting

**`package 'ugv_formation' not found`** — source the workspace:

```bash
source /opt/ros/jazzy/setup.bash
source install/setup.bash
```

**Nodes not found after build** — re-run the post-build script:

```bash
./scripts/post_build.sh
source install/setup.bash
```

**Gazebo Gtk `xim` warnings** — harmless; safe to ignore.

**Training stuck on Episode 1** — check that lidar topics are publishing (`ros2 topic hz /ugv1/scan`). If Gazebo crashed, restart the launch.

**Every new terminal** needs both `setup.bash` files sourced before `ros2 launch`.

## License

MIT
