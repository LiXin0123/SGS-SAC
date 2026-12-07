# SGS-SAC: Skeleton-Guided Spectral Graph RL for Robot Exploration

Code, trained policy and maps for the IROS 2026 paper

> **Skeleton-Guided Spectral Graph Reinforcement Learning for Autonomous Robot Exploration in Multi-Scale Environments**
> Xin Li, Chee Kiat Seow, Nicolas Pugeault, Qi Cao
> *IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS), 2026*

<p align="center">
  <img src="docs/exploration.gif" width="620"><br>
  <em>Exploring an unknown map. Node colours are spectral clusters, red diamonds are bridge nodes.</em>
</p>

Environments that mix large rooms with narrow corridors are hard to explore: uniform waypoint grids miss narrow
passages, and without knowledge of the global layout the robot gets trapped in finished regions. SGS-SAC combines

1. **Skeleton-guided graph generation** – waypoints are placed preferentially on the morphological skeleton of the known
   free space, so narrow passages are covered while the graph stays small;
2. **Spectral-topology reinforcement learning** – the Laplacian of the navigation graph gives clusters (regions) and
   *bridge nodes* (gateways between regions). Both enter the policy's six-dimensional node features and its reward.

<p align="center"><img src="docs/overview.png" width="720"></p>

## Installation

Python 3.10 or newer. A GPU is recommended for training; evaluation runs on the CPU.

```bash
git clone https://github.com/LiXin0123/SGS-SAC.git
cd SGS-SAC
pip install -r requirements.txt
```

## Evaluation

The trained policy is in `model/sgs_sac/policy.pth`.

```bash
# quick check: 4 maps, with a GIF of every episode in gifs/sgs_sac/
python test_driver.py --num_maps 4 --num_runs 1 --save_gif

# full protocol of the paper: 200 test maps x 2 runs, at most 128 steps
python test_driver.py --num_workers 8
```

Per-episode results are written to `results/episodes.csv` and the averages to `results/summary.json`. The policy is
greedy; waypoint sampling is random and seeded (`--seed`). An episode takes about one minute on one CPU core.

## Training

```bash
python driver.py
tensorboard --logdir train
```

All settings are in `parameter.py`; set `NUM_META_AGENT` to the number of parallel workers your machine can handle.
Checkpoints are saved to `model/sgs_sac/` every 32 episodes and can be evaluated with
`python test_driver.py --checkpoint model/sgs_sac/checkpoint.pth`. Training runs until it is interrupted.

## Results

Exploration rate (share of the free space observed within 128 steps) on 200 test maps x 2 runs, as reported in the paper:

| Method | Graph | Node features | Exploration rate |
|---|---|---|---|
| STGPlanner | native topological | – | 67.0% ± 13.8% |
| ARiADNE | 30 x 30 grid | 4D | 65.9% ± 13.6% |
| Skeleton-guided graph only | skeleton-guided | 4D | 61.2% ± 8.6% |
| **SGS-SAC (ours)** | skeleton-guided | 6D | **84.0% ± 9.6%** |

## Maps

`DungeonMaps/train` (1,000) and `DungeonMaps/test` (200) are 640 x 480 occupancy grids with large hubs, rooms and narrow
corridors. Light grey is free space, dark grey is occupied, and the yellow square marks the start.

<p align="center"><img src="docs/dataset.png" width="420"></p>

## ROS deployment

`ros/enhanced_rl_planner` is the ROS Noetic package behind the Gazebo case study. It uses the interface of
[ARiADNE-ROS-Planner](https://github.com/marmotlab/ARiADNE-ROS-Planner) and runs with the
[CMU Autonomous Exploration Development Environment](https://www.cmu-exploration.com/).

<p align="center">
  <img src="docs/gazebo_env.png" height="260"> &nbsp; <img src="docs/gazebo_map.png" height="260">
</p>

```bash
sudo apt install ros-noetic-octomap-server
cp model/sgs_sac/policy.pth ros/enhanced_rl_planner/scripts/model/enhanced_checkpoint.pth
ln -s $(pwd)/ros/enhanced_rl_planner ~/catkin_ws/src/
cd ~/catkin_ws && catkin_make && source devel/setup.bash

# with the simulator (e.g. system_indoor.launch) already running
roslaunch enhanced_rl_planner enhanced_rl_planner.launch
```

| | Topic | Type | |
|---|---|---|---|
| in | `/projected_map` | `nav_msgs/OccupancyGrid` | 2D occupancy grid (from `octomap_server`, started by the launch file) |
| in | `/state_estimation` | `nav_msgs/Odometry` | robot pose |
| out | `/way_point` | `geometry_msgs/PointStamped` | next waypoint |

For large maps the ROS version uses robot-relative coordinates, a denser graph and an optional bonus for distant nodes;
see `scripts/enhanced_parameter.py`.

## Code structure

| File | |
|---|---|
| `driver.py` | SAC training loop |
| `runner.py` | Ray workers for data collection |
| `worker.py` | one episode: observation, action selection, replay data |
| `env.py` | exploration environment, frontiers and reward |
| `enhanced_graph_generator.py` | skeleton-guided navigation graph and temporal decay |
| `spectral_analysis.py` | spectral clustering and bridge detection |
| `model.py` | attention-based policy and Q networks |
| `sensor.py`, `node.py`, `graph.py` | range sensor, node utility, graph structure |
| `parameter.py` | all settings |
| `test_driver.py` | evaluation |

## Citation

```bibtex
@inproceedings{li2026sgssac,
  title     = {Skeleton-Guided Spectral Graph Reinforcement Learning for Autonomous Robot Exploration in Multi-Scale Environments},
  author    = {Li, Xin and Seow, Chee Kiat and Pugeault, Nicolas and Cao, Qi},
  booktitle = {IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS)},
  year      = {2026}
}
```

## Acknowledgements and licence

This code builds on [ARiADNE](https://github.com/marmotlab/ARiADNE) and
[ARiADNE-ROS-Planner](https://github.com/marmotlab/ARiADNE-ROS-Planner) by the MARMot Lab, NUS. Released under the
[MIT licence](LICENSE).
