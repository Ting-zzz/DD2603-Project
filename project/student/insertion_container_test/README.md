# Varying-container test

Run from `project/` in the course environment. [starts.json](starts.json) freezes five new container placements and four starting angles per placement. The right hand stays still during each trial. Both policies use their existing `insertion_container` best checkpoints.

## Start a fresh seven-pass comparison

```bash
GALLIUM_DRIVER=d3d12 MESA_D3D12_DEFAULT_ADAPTER_NAME=NVIDIA MUJOCO_GL=glfw \
python student/insertion_container_test/benchmark.py evaluate --passes 7
```

The first line selects GPU rendering on the project's NVIDIA WSL setup. The benchmark starts at pass 1, start ID 0. Seven passes over 20 starts with both policies give 280 trials. The launcher starts its own headless camera simulator on the local ports in [sim.toml](sim.toml) and stops it on exit.

Each run creates a new `results/<timestamp>/` folder. To continue an interrupted local session, add `--resume SESSION` using the folder name and the original total pass count. Each completed 20-start pass per policy is reused. A partial pass restarts at start 0.

Once all passes finish, the launcher writes `insertion_container_test.zip` in the session folder. Download the [seven-pass results](results/insertion_container_test/insertion_container_test.zip) and see [GRAPHS.md](GRAPHS.md) for the columns, grouping and interpretation.

## Watch a running comparison

Open a second terminal in `project/` with the same environment active.

```bash
GALLIUM_DRIVER=d3d12 MESA_D3D12_DEFAULT_ADAPTER_NAME=NVIDIA MUJOCO_GL=glfw \
python student/insertion_container_test/watch.py
```

The read-only window mirrors the robot, grippers and rod at up to 15 Hz. Closing it leaves the benchmark running. Rendering the window uses additional GPU time.

## Test design

| Training anchor | 30° ID | 90° ID | 120° ID | 150° ID | Tip to opening at 30° |
|---|---:|---:|---:|---:|---:|
| 3  | 0  | 1  | 2  | 3  | 25.8 cm |
| 22 | 4  | 5  | 6  | 7  | 29.7 cm |
| 19 | 8  | 9  | 10 | 11 | 36.6 cm |
| 1  | 12 | 13 | 14 | 15 | 34.5 cm |
| 0  | 16 | 17 | 18 | 19 | 24.4 cm |

[generate.py](generate.py) uses seed 2603 and training data only. It perturbs each right arm, moves the left wrist 1–2 cm from a recorded start and solves inverse kinematics. Each row keeps wrist XYZ, rotation axis and container pose matched across all angles. A whole group must have enough space at 30°.

The reference is training demo 15's final wrist transform in the container frame. Its rotation has the smallest mean angular distance to the other training endpoints in that frame. Each placement maps this transform back into the robot base frame. The reference measures endpoint error. Success uses the simulated rod and container.

## Verify the test set offline

```bash
python student/insertion_container_test/check.py --paths
```

The check verifies joint limits, workspace, initial grasps, contacts, angles and matched placements. With `--paths`, it also checks sampled routes to insertion and verifies the wrist can approach without retreat for all five 30° starts. No reference paths are provided to either policy.

The benchmark shares the [fixed test's scoring and export code](../fixed_container_test/benchmark.py). Keep the 1.25 simulator multiplier in [project.yaml](../project.yaml) for comparison with the fixed test. A safety stop counts as a failed trial. The wrist limits are 6.25 cm and 18.75° per command.
