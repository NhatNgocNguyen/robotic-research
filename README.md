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
source /opt/ros/jazzy/setup.bash
colcon build --symlink-install
./scripts/post_build.sh              # required for Python executables
source install/setup.bash
```

Re-run `colcon build` and `./scripts/post_build.sh` after changing Python code.

## Run

### Train

The paper uses a **two-stage curriculum** (4,000 episodes each):

| Stage | Environment | Goal |
|-------|-------------|------|
| **1** | Empty walled room, no obstacles | Learn formation + centroid navigation |
| **2** | Random cylindrical obstacles | Continue from stage 1 checkpoint + obstacle avoidance |

**Full curriculum (recommended — matches the paper):**

```bash
source /opt/ros/jazzy/setup.bash
source install/setup.bash

ros2 launch ugv_formation train.launch.py
```

This runs stage 1 (4,000 eps, no obstacles), saves `./checkpoints/stage1/stage1_final`, then automatically continues stage 2 (4,000 eps, obstacles) and saves `./checkpoints/stage2/stage2_final`.

**Stage 1 only:**

```bash
ros2 launch ugv_formation train.launch.py training_stage:=1
```

**Stage 2 only** (load a stage 1 checkpoint):

```bash
ros2 launch ugv_formation train_stage2.launch.py \
  pretrained_model_path:=./checkpoints/stage1/stage1_final
```

Checkpoints are saved per stage under `./checkpoints/stage1/` and `./checkpoints/stage2/` (every 100 episodes by default).

| Parameter | Default | Description |
|-----------|---------|-------------|
| `training_stage` | `0` | `0`=full curriculum, `1`=stage 1 only, `2`=stage 2 only |
| `stage1_episodes` | `4000` | Stage 1 episodes (empty room) |
| `stage2_episodes` | `4000` | Stage 2 episodes (with obstacles) |
| `num_episodes` | `4000` | Episodes when running stage 1 or 2 alone |
| `pretrained_model_path` | `""` | Required for `training_stage:=2` |
| `control_rate` | `20.0` | Control / training step rate (Hz) |
| `max_steps` | `1500` | Steps per episode |
| `checkpoint_interval` | `100` | Save model every N episodes per stage |
| `output_dir` | `./checkpoints` | Checkpoint root directory |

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

### Evaluate (paper-style)

Runs randomized goal-reaching trials and reports success / collision / timeout rates (Table I goal-reaching columns from the paper).

```bash
ros2 launch ugv_formation eval.launch.py \
  model_path:=./checkpoints/stage2/stage2_final \
  num_trials:=100
```

Use `num_trials:=1000` to match the paper. Results are saved to `./eval_results/eval_results.json`.

| Parameter | Default | Description |
|-----------|---------|-------------|
| `model_path` | `./checkpoints/stage2/stage2_final` | Checkpoint prefix (no file extension) |
| `num_trials` | `100` | Trials per scenario (paper uses 1000) |
| `max_steps` | `1500` | Max steps per trial |
| `dist_robots` | `1.5` | Fixed inter-robot distance (m) |
| `scenario` | `all` | `all`, `no_obstacles`, or `with_obstacles` |
| `use_mpc` | `true` | Enable MPC safety filter during eval |
| `output_dir` | `./eval_results` | JSON results directory |
| `control_rate` | `20.0` | Control rate (Hz) |

Metrics per trial: **success** (centroid reaches goal), **collision** (contact or stuck), **timeout** (max steps), plus completion time and average formation error.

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
│       │   ├── train_stage2.launch.py
│       │   ├── test.launch.py
│       │   └── eval.launch.py
│       └── ugv_formation/sim_launch.py
├── scripts/post_build.sh
└── checkpoints/                       # created during training (gitignored)
```

## Algorithm

- **Actor (per agent)**: CNN over 40-ray lidar + MLP over 12D state → linear/angular velocity
- **Critic**: Centralized attention over all 3 agents (dual Q-networks)
- **Safety**: MPC filter clamps RL actions (Acados); passthrough if Acados is not installed
- **Reward**: Formation spacing, centroid goal distance, obstacle clearance (`-d_obs`), MPC tracking error, collision penalty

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
