# Fixed-container test starts

[starts.json](starts.json) freezes 20 synthetic starts for the two fixed-container policies. Each row below uses the same left-wrist XYZ and rotation axis for four different angles. The torso, right arm and container stay fixed across all rows.

| Anchor demo | 30° ID | 90° ID | 120° ID | 150° ID |
|---|---:|---:|---:|---:|
| 6 | 0 | 1 | 2 | 3 |
| 1 | 4 | 5 | 6 | 7 |
| 8 | 8 | 9 | 10 | 11 |
| 7 | 12 | 13 | 14 | 15 |
| 0 | 16 | 17 | 18 | 19 |

## Run from `project/` in the course environment

Leave the fixed scene running in one terminal.

```bash
rby1-sim --scene scenes/insertion_fixed_container_pose.xml
```

In another terminal, run both frozen `best.pt` checkpoints seven times on each of the 20 starts. This gives 140 trials per policy, 35 per angle and 280 total.

```bash
python student/fixed_container_test/benchmark.py evaluate --passes 7
```

Omit `--passes 7` for a single pass or use `evaluate RFMP --passes 7` for one policy. To inspect one start interactively, use `python student/fixed_container_test/benchmark.py run RFMP --demo 0`.

The benchmark prints the session folder under `results/`. If interrupted, repeat the command with `--resume SESSION` using that folder's name and the original total pass count. Each completed 20-start pass for one policy is reused. An interrupted pass restarts from start 0.

## Share the results

The completed seven-pass comparison is in [results/fixed_container_test/](results/fixed_container_test/). Share [fixed_container_test.zip](results/fixed_container_test/fixed_container_test.zip).

New sessions save their own `fixed_container_test.zip` under `results/<timestamp>/`. It contains two CSVs for scores and trajectories, the start poses, counts, session settings and [plotting notes](GRAPHS.md). No camera files, model weights or separate logs are needed for these plots.

Local runs also keep checkpoint copies, `pass_001/` and subsequent pass folders with scores and wrist and gripper logs. The two `*_sim_evaluation_repeats.json` files include every repeat for `student/compute_theta.py` with `--dataset student/fixed_container_test/data`. The top-level `*_sim_evaluation.json` files contain only the latest pass.

Completion requires the rod tip inside, the rod released and no safety stop. Stops count as failures and the benchmark continues. Use `summary.json` or the `success` column for comparisons. The course JSON's `success_rate` only measures tip placement.

The student launcher uses `simulator.ee_step_scale` in [project.yaml](../project.yaml) for local simulation. At 1.25 the maximum wrist step is 6.25 cm and 18.75°. Use 1.0 to reproduce the course limits of 5 cm and 15°. Each trial records the effective limits in `step_limits`. Compare both policies under the same settings.

## Interpretation

[generate.py](generate.py) used seed 2603 and the training split only. It perturbed five recorded start positions by 1–2 cm and their rotation axes by up to 3°, then solved for left-arm joints. It rejected incomplete groups, joint-limit violations, near-singular wrist bends and initial collisions. No policy scores were used. To reproduce the file in the course environment, run `OPENBLAS_NUM_THREADS=1 python student/fixed_container_test/generate.py`. Use the saved file for scoring so both policies get identical joints.

θ measures the shortest rotation from the starting wrist to one shared reference in the robot base frame. Demo 1’s final wrist had the smallest mean angular distance to the training endpoints. This reference defines θ and endpoint errors. Successful insertion allows other wrist orientations.

These are **new simulator starts near recorded examples**. The 30° condition extends below the recorded minimum of 67.5°. Freeze both models before scoring and keep these starts out of tuning and checkpoint selection.

The launcher rebuilds `data/` from the saved poses. Its wrist records contain only the start and scoring reference, with placeholder time indices. Use them for simulator resets and endpoint analysis only. There is no demonstrated path. To build the files without running a policy, use `python student/fixed_container_test/benchmark.py prepare`.
