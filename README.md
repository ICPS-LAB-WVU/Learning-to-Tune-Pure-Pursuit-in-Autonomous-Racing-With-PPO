# Learning to Tune Pure Pursuit in Autonomous Racing

Mohamed Elgouhary and Amr S. El-Wakeel, [IEEE Robotics and Automation Letters, 11(4), 5041–5048, 2026](https://doi.org/10.1109/LRA.2026.3669765).

**Status** — Prospective reconstruction of the joint controller and training objective. The public weights and logs predate this revision. No claim is made that this revision generated the published tables. See [previous documentation](docs/README-before-alignment.md) for historical context. This snapshot starts from upstream commit `5000828187298b7cc2d4cd360508243ab9e0b79c`. See [artifact checksums](docs/SHA256SUMS).

## Equation mapping

| Paper | Implementation |
|---|---|
| Eq. 1 | Measured longitudinal speed, absolute curvature at indices 0, 5, 12 from the nearest waypoint with wraparound, then mid minus near. The hardware prose mentions heading error, but the formal five-channel specification takes precedence. |
| Eqs. 2–3 | Joint action clipped to [0.35, 4] m and [0.45, 1.15]. Each new prediction contributes 20% to the filtered pair initialized at (1, 0.7), as in training. No extra straight or curvature constraints. |
| Eqs. 4–5 and Table I | See paper_control.reward. Lookahead agreement 3, lookahead change 0.4, curvature 1.5. Both gain weights zero. No annealing or extra terminal bonus. The terms for straight behavior discussed in prose have no separate Table I weights and are omitted. Thresholds for bends, pre-shortening and slow speed inherit the public environment. Progress uses signed wrapped waypoint increments. |
| Eq. 6 | Interpolate forward along the closed raceline from the nearest waypoint by the filtered lookahead. Use the local lateral coordinate and saturate at ±0.35 rad. No further steering filter. |
| Deployment | Speed-linear fallback from the training controller on unavailable or stale predictions. Timeout defaults to 0.5 seconds from the public evaluator. This is separate from the curvature-dependent training target. |

The outer pure_pursuit_eval.py delegates to the installed iv_pkg module. The evaluation policy worker runs in-process with one outstanding request. Its output is held between results. Startup uses the teacher until the first result and counts those steps. Observation timestamps in the CSV refer to the current pose callback. Raw actions can come from an earlier callback, with age in seconds. The evaluation node publishes pp_action (PointStamped x=lookahead, y=gain) and pp_target for inspection. Training retains separate ROS publishers. Missing pose or speed requests zero drive. Use an independent drive watchdog and emergency stop on hardware.

## Build and test

Use your F1TENTH simulator workspace with ROS 2 sourced, ackermann_msgs, geometry_msgs, nav_msgs, rclpy, NumPy, SciPy, Gym, PyTorch and Stable-Baselines3 compatible with your saved models. Training uses the legacy Gym API. Run from this checkout in an isolated overlay.

~~~bash
python3 -B tests/test_ral.py
colcon build --packages-select iv_pkg --symlink-install
source install/setup.bash
export RAL_CSV_DIR="$PWD/src/csv_data"
ls "$RAL_CSV_DIR"
~~~

## Included artifacts

The two supplied checkpoints in src were saved with Stable-Baselines3 1.8.0. Both declare five inputs and two actions with the bounds in Eq. 2. Their metadata records 1,200,128 steps each. The previous evaluation script selected the suffix-2 files. To try that historical configuration in simulation, substitute these flags for the model and stats flags in the example below.

~~~bash
-p model:="$PWD/src/ppo_lookahead_gain_model2.zip" -p stats:="$PWD/src/vecnorm2.pkl"
~~~

File names and model metadata do not identify the published run. Keep both inner model ZIPs intact. This package requires an external F1TENTH simulator.

## Evaluate in simulation

Start a matching simulator and map separately. Use absolute paths to trusted model and VecNormalize files from the same training step. SB3 and pickle files can execute code. Historical files with matching suffixes are candidates only. A valid shape cannot prove provenance. Use a fresh process per run. Example for a newly trained pair follows.

~~~bash
ros2 run iv_pkg pure_pursuit_eval --ros-args \
  -p profile:=yasmarina -p track:="$RAL_CSV_DIR/YasMarina_fast.csv" \
  -p model:="$PWD/runs/joint/ppo_lookahead_gain_model.zip" \
  -p stats:="$PWD/runs/joint/vecnorm.pkl"
~~~

Use a semicolon-separated TUM raceline with three header rows, x/y in columns 2–3, curvature in 5 and unscaled speed in 6 (one-based). Verify filenames and scaling against the actual track. Simulation consumes /ego_racecar/odom and publishes /drive. The montreal profile scales by 1.16 and yasmarina by 1.172. Switch track and profile together. Do not scale an already accelerated CSV again.

The hardware profile consumes /pf/viz/inferred_pose and a separate Odometry speed_topic (default /odom). The default hardware_cap is 2 m/s. Table IV used a 6 m/s ceiling, selectable explicitly only after independent commissioning. Ensure simulation commands cannot reach a physical drive interface. The hardware path is unvalidated.

## Train a new pair

Use Hockenheim_fast.csv and a matching simulator. From the checkout root after build, run ros2 run iv_pkg pure_pursuit_train in one sourced terminal. In another sourced terminal with the same RAL_CSV_DIR run the command below with a new output path.

~~~bash
ros2 run iv_pkg train_rl --outdir "$PWD/runs/joint" --timesteps 1200000 --seed 0
~~~

Training uses the existing +30% speed profile. Check simulator resets, topic isolation and the training/evaluation environments before a long run. Separate Python environments may still share a simulator through ROS topics. Save matched weights and normalization statistics for best, periodic and final snapshots. The new reward requires new training for claims about that objective. Older weights can be evaluated as a separate experiment.

## Reproduction checklist

Record commit, track and artifact checksums, software versions, seed, reference profile, cap and timeout. Verify raw and applied actions in joint-*.csv. Report fallback startup and steady-state counts separately. Use independent lap and collision detection. Run ten consecutive laps per configuration and report failures, lap times, tracking error and steering smoothness. Confirm the best multiplier satisfying 10/10 rather than assuming a published multiplier still succeeds. The numerical tests do not validate simulator dynamics, ROS timing, checkpoint provenance or published performance. The other baseline scripts remain historical. This update does not provide a verified reproduction of the MPC or all ablations.
