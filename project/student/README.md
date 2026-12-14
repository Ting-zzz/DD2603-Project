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
