# Tabletop obstacle test

These are 20 synthetic test starts for the two retrained `insertion_container_with_obstacle` policies. Run from `project/` in the course environment. Leave `student/project.yaml` unchanged during a comparison.

## Run seven passes

Wait for any other benchmark to finish. This launcher starts and stops its own headless camera simulator on the local ports in [sim.toml](sim.toml). Benchmarks still share the log directory, camera encoder cache and computer resources.

```bash
GALLIUM_DRIVER=d3d12 MESA_D3D12_DEFAULT_ADAPTER_NAME=NVIDIA MUJOCO_GL=glfw \
python student/insertion_container_with_obstacle_test/benchmark.py evaluate --passes 7
```

The first line selects GPU rendering on NVIDIA WSL. Both policies use their existing `best.pt` files. Seven passes × 20 starts × two policies gives 280 trials. Each run creates a new `results/<timestamp>/` folder. To continue an interrupted local session, add `--resume SESSION` using the folder name and the original total pass count. Each completed pass per policy is reused. A partial pass restarts at ID 0.

To watch, run `python student/insertion_container_with_obstacle_test/watch.py` in a second terminal. Closing the viewer leaves the benchmark running. Download the [seven-pass results](results/insertion_container_with_obstacle_test/insertion_container_with_obstacle_test.zip) for plotting. See [GRAPHS.md](GRAPHS.md).

## What varies

| Start IDs | Training anchor | Container X (cm) | Container Y (cm) |
|---|---:|---:|---:|
| 0–3 | 14 | 65.16 | 36.73 |
| 4–7 | 17 | 64.69 | 31.02 |
| 8–11 | 10 | 67.56 | 34.19 |
| 12–15 | 5 | 63.37 | 34.03 |
| 16–19 | 15 | 67.22 | 36.20 |

Within each row the wrist turns through **30°, 90°, 120° and 150°** relative to the reference, in that order. The axis runs from the wrist to the rod tip so both start positions stay matched. The obstacle stays at its demonstrated location. The container stands on the table and can move on contact. Each trial resets both objects.

All 17 training demos begin with the same wrist pose. Their start-to-end rotations span 0.1° to 38.6°. **The three larger angles test extrapolation.** Even the 30° starts use a new rotation axis. The policies observe the container and wrist history and receive no separate obstacle pose.

## Offline checks

```bash
python student/insertion_container_with_obstacle_test/benchmark.py prepare
python student/insertion_container_with_obstacle_test/check.py --paths
```

[generate.py](generate.py) reproduces [starts.json](starts.json) on stdout with seed 2603. It samples new centres inside the training region, perturbs the initial wrist by 1–2 cm and solves for joint angles. Training demo 9 supplies the final wrist transform relative to the container. Its orientation minimizes the sum of angular distances to the other training endpoints.

The checks cover the grasp, joint limits, workspace, initial contacts, blocked direct tip paths and sampled routes over the obstacle. Those routes only test geometric feasibility. Neither the route nor the reference pose is passed to the policy. Keep these starts out of training and checkpoint selection.
