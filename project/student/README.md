# RFMP for fixed-container insertion

**Terminal 1** — start the simulator and leave it running.

```bash
conda activate ./miniconda_env
rby1-sim
```

**Terminal 2** — watch held-out demonstrations.

```bash
conda activate ./miniconda_env
python student/pose_flow_policy.py run
```

**Terminal 2** — evaluate.

```bash
python student/pose_flow_policy.py evaluate
```

**Terminal 2** — train.

```bash
conda activate ./miniconda_env
python student/pose_flow_policy.py train
```

The launcher calls the course trainer after installing the coordinate and history steps. Training can run with the simulator closed.

## What goes into one prediction?

![RFMP flowchart showing how the current wrist pose and container embedding combine with the previous observation to predict one wrist pose and gripper command.](rfmp-flowchart.svg)

The policy reads 26 values: 7 wrist-pose values and 6 container-embedding values now, plus the same 13 from the previous prediction. 

It sends 8 values: an absolute wrist pose and a gripper command.

The six camera values are three coordinates for the centre of the observed container cloud and three PCA components of its PointNet++ shape features. At the first prediction of each rollout, the current observation fills both slots. After that the history contains what the robot **observed** at the previous prediction. Gripper feedback is absent from the current input list. Demonstrated gripper **commands** are available as training labels.

The controller receives **one absolute wrist pose and one gripper command** (8 numbers). Internally the network predicts the target as an offset from the measured wrist. Translation and grip use ordinary addition. Orientation uses a three-component rotation update composed with the wrist quaternion. That treatment of orientation is the Riemannian part.

## How the code works

1. **Prepare the demonstrations.** `train_policy()` adds two steps after the course preprocessing. First, `StockPoseCoordinates` recovers the measured wrist’s base-frame XYZ by undoing its scaling and adding the observed container centre back. The demonstrated target already uses the base frame. Both then use the measured wrist’s fitted XYZ offset and scale, so equal positions have equal numbers. `link_stock_normalizers()` supplies references to the course steps that hold the original wrist and container scaling values. Second, `PreviousObservation` pairs observations within each demonstration and resets history between rollouts.
2. **Learn from a demonstrated command.** In `RFMP.loss()`, sample a noisy starting action around the measured wrist, pick a random flow time between 0 and 1, and move partway toward the demonstration’s command. Given the observation, intermediate action and flow time, the network learns the update still needed. If the demonstration commands open (`grip <= 0.36`), only the gripper component of the squared error gets **4×** weight. This applies to every open-labeled step. The network learns when to release.
3. **Generate a command.** In `RFMP.predict()`, start with fresh noise at half the training spread (0.15 vs. 0.30). Hold the observation fixed and call `forward()` for 16 Euler steps. These are 16 internal refinements of one candidate. The runner converts the final XYZ back to metres and sends one command. With `chunk_size: 1` and `execute_steps: 1`, the policy gets a new observation before predicting again. The demonstration interval is 50 ms. Actual simulator command intervals can be longer.

## TODOs:

1. Update pose_flow_policy to work with euclidean. Should be very similar to what we have now, in the same pose_flow_policy
