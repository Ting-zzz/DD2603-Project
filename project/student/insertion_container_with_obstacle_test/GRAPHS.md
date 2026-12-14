# Tabletop obstacle results

Use `trials.csv` for outcomes and `trajectories.csv` for wrist traces. Join on `policy`, `pass_number` and `start_id`. Exact start, object and reference poses are in `starts.json`.

- Average `success` by policy and `theta_deg`. Completion requires the tip inside the container, release and no safety stop. Use `rod_inside` and `rod_free_at_end` to distinguish failure modes. Insertion depth is blank outside the container.
- Report `obstacle_displacement_m` separately. It measures the distance between the initial and final obstacle centres, rounded to 0.1 mm. The obstacle settled by about 0.1 mm during an offline hold with no robot contact. It can also move and return to its start. Displacement alone cannot establish whether the robot touched it.
- Seven passes give 35 trials per angle per policy across **five placements**. Average repeats by start before estimating variability across placements. Pair EFMP and RFMP by start ID. Each `anchor_demo` identifies one placement with matched wrist and rod-tip positions across the four angles.
- Initial angle `theta_deg` and final error `theta_e_deg` use the shortest 3D wrist rotation to the reference. Position error is in metres. The reference uses training demo 9’s final wrist pose relative to the new container. Wrist trajectories use the robot base frame, seconds from rollout start, metres and quaternions in w, x, y, z order. Stops before the first command have no wrist trace or final angle.

The training demos start from a single wrist pose and rotate by 0.1°–38.6° from start to finish. The 90°, 120° and 150° groups are stress tests. These synthetic starts have no recorded expert path. Avoid interpreting endpoint errors as path tracking errors.
