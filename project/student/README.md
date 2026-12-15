# Flow matching for RB-Y1 rod insertion

We test whether rotation geometry helps the RB-Y1 insert and release a rod. Both policies learn to refine a noisy wrist pose into a demonstrated pose and gripper command.

- **EFMP** (Euclidean) updates four quaternion components and normalizes the final quaternion.
- **RFMP** (Riemannian) applies three-component rotation updates that keep the quaternion on the unit sphere.

## Code structure

| File | Role |
|---|---|
| [pose_flow_policy.py](pose_flow_policy.py) | Implements both policies and connects them to the course trainer, simulator and evaluator. |
| [project.yaml](project.yaml) | Selects the dataset, policy class, training settings and checkpoint. |
| [visualize_evaluation.py](visualize_evaluation.py) | Repeats simulator trials and plots success rates and wrist trajectories. |
| [compute_theta.py](compute_theta.py) | Compares the demonstration’s start-to-end rotation (θ) with each policy’s final orientation error (θₑ). |
| [plot_heldout_tests.py](plot_heldout_tests.py) | Plots the three held-out start suites (completion vs designed θ, failure modes, θₑ). |
| [fixed_container_test/](fixed_container_test/README.md) | 20 synthetic starts on the fixed hole (5 positions × 30°/90°/120°/150°). |
| [insertion_container_test/](insertion_container_test/README.md) | Same design with a moving container. |
| [insertion_container_with_obstacle_test/](insertion_container_with_obstacle_test/README.md) | Same design with the tabletop obstacle. |

Both policies use two consecutive wrist poses and container point-cloud observations to infer motion direction. `StockPoseCoordinates` gives the wrist and target a shared frame and scale for learning pose offsets. In all three insertion tasks, offline replay keeps each demo’s initial container cloud in place while the left hand moves the rod. The container rests on the table in the obstacle task. Live simulation uses fresh camera observations.

## Run a saved policy

Run commands from `project/` after the [course setup](../README.md). These examples use `RFMP_insertion_fixed_container_pose` and validation demo 11.

**Terminal 1** — leave the simulator running.

```bash
conda activate ./miniconda_env
rby1-sim
```

**Terminal 2** — run one trial from the control panel, then close the runner before evaluating.

```bash
conda activate ./miniconda_env
python student/pose_flow_policy.py run --demo 11
python student/pose_flow_policy.py evaluate --demos validation
```

To compare EFMP on the same starts, run

```bash
python student/pose_flow_policy.py evaluate --demos validation \
  --checkpoint policies/EFMP_insertion_fixed_container_pose/checkpoints/best.pt
```

Each evaluation replaces `sim_evaluation.json` in the selected policy folder. A successful trial ends with the tip inside, the rod released and no safety stop (`rod_inside_and_free`). A safety stop counts as a failure and evaluation continues.

The student launcher and [fixed-container benchmark](fixed_container_test/README.md) use `simulator.ee_step_scale` in [project.yaml](project.yaml) for local simulation. The current 1.25 setting allows 6.25 cm and 18.75° per command. Use 1.0 for the course limits of 5 cm and 15°.

## Train a new policy

In [project.yaml](project.yaml), set `dataset`, choose `student/pose_flow_policy.py:EFMP` or `student/pose_flow_policy.py:RFMP` for `policy.type`, and give `policy_name` a unique name. Training runs without the simulator.

```bash
python student/pose_flow_policy.py train
```

The trainer selects `policies/<policy_name>/checkpoints/best.pt` by the lowest mean final wrist position error on offline validation rollouts. Restart the simulator after changing datasets so it loads the matching scene.

## Held-out starts (designed θ)

The recorded demonstrations cluster at large net wrist rotations. To vary θ independently of those demos, each `*_test/` folder freezes **20 new simulator starts**: five spatial anchors × four designed angles (30°, 90°, 120°, 150°). Starts were generated from the training split only and were **not** used for training or checkpoint selection. Each policy is the corresponding frozen `best.pt`, run **seven times** per start (35 trials per angle, 280 trials per scene).

Success is the same as elsewhere: rod tip inside, rod released, no safety stop. The CSVs live in `student/<suite>/results/<suite>/trials.csv`. How the starts were built and how to re-run a benchmark is in each folder’s README.

`compute_theta.py` bins **demonstration** rollouts from `sim_evaluation_repeats.json`. For the synthetic starts, plot from the CSVs instead:

```bash
python student/plot_heldout_tests.py
```

Figures go to [heldout_plots/](heldout_plots/). The three-panel bar chart `00_overview_success_by_angle.png` is the one used in the report (copied as `heldout_success_by_theta.png`). Each suite folder also has per-start success vs θ, the same θ bins as `compute_theta.py`, θₑ plots, and stacked **failure modes** (completed / inside but still held / miss / safety stop). On the obstacle suite, 90° and above are all safety stops.
