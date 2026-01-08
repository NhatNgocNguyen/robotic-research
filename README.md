# UGV Formation Control - MADDPG+RBF

Implementation of MADDPG+RBF formation control algorithm for UGV (Unmanned Ground Vehicle) with differential drive, based on research paper approach.

## Features

- **3 UGVs** in V-formation (1 leader + 2 followers)
- **Hybrid control**: PD base controller + MADDPG+RBF residual policy
- **3 Mission scenarios**: Sine trajectory, Waypoint loop, Mow-the-lawn survey
- **Training pipeline** with proper episode reset

## Requirements

- Ubuntu 24.04
- ROS2 Jazzy
- Gazebo Harmonic (gz sim)
- Python 3.12, PyTorch, NumPy

## Build

```bash
cd ~/prj/ugv_formation
source /opt/ros/jazzy/setup.bash
colcon build --symlink-install
./scripts/post_build.sh
source install/setup.bash
```

## Usage

### Run Missions (PD-only)

```bash
# Mission 1: Sine trajectory
ros2 launch ugv_formation mission_sine.launch.py

# Mission 2: Waypoint loop
ros2 launch ugv_formation mission_waypoint.launch.py

# Mission 3: Mow-the-lawn
ros2 launch ugv_formation mission_mow.launch.py
```

### Training MADDPG+RBF

```bash
ros2 launch ugv_formation train.launch.py
```

Models saved to `./checkpoints/`

### Test with Trained Model

```bash
ros2 launch ugv_formation test_maddpg.launch.py model_path:=./checkpoints/best_model.pt
```

### Compare PD vs MADDPG+RBF

```bash
# PD-only baseline
ros2 launch ugv_formation test_pd_only.launch.py

# MADDPG+RBF (requires trained model)
ros2 launch ugv_formation test_maddpg.launch.py
```

## Project Structure

```
ugv_formation/
├── src/
│   ├── ugv_description/     # Robot model (SDF)
│   ├── ugv_gazebo/          # Gazebo world & launch
│   ├── ugv_control/         # Controllers (PD, MADDPG)
│   └── ugv_formation/       # Missions & launch files
├── scripts/
│   ├── post_build.sh        # Build helper
│   └── train.py             # Standalone training
└── checkpoints/             # Saved models
```

## Algorithm

Based on paper: Hybrid MADDPG+RBF approach
- **Actor**: RBF network with 15 Gaussian centers
- **Critic**: Centralized MLP (64-64-1)
- **Control**: u = u_PD + a_RL (hybrid)
- **Reward**: Multi-objective (formation error, collision, energy)

## License

MIT
