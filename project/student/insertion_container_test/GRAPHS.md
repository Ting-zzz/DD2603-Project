# Insertion container test

The right hand holds the container at five different placements. It stays still within each trial. At each placement, the left wrist starts at one XYZ position with four different orientations. EFMP and RFMP use the same 20 starts. Each pass repeats those starts with live simulator camera observations.

## Plotting the data

- Use `trials.csv` for one row per trial. Join it to `trajectories.csv` on `policy`, `pass_number` and `start_id`.
- For completion by angle, average `success` (0 or 1) by `policy` and `theta_deg`. Completion requires the rod tip inside the container, release and no safety stop. Outside the container, insertion depth is blank. The two flags `rod_inside` and `rod_free_at_end` separate placement and release.
- Seven passes provide 35 trials per angle per policy across **five distinct starts**. For error bars across placements, average repeats within each start first. Pair the policies by start ID. Each `anchor_demo` identifies one matched placement across angles.
- `position_error_m` and `theta_e_deg` compare the final wrist pose with that placement's reference pose. The latter is the shortest 3D rotation in degrees. `theta_deg` is the starting rotation to that reference. A first-command rejection counts as a failure and has no measured angular error or trajectory.
- The traces give time in seconds from rollout start, measured left wrist XYZ in metres and quaternions in **w, x, y, z** order in the robot base frame. Gripper signals are matched by timestamp. Use elapsed time to inspect delays. Separate truncated runs from complete movements for trajectory averages.

## How to interpret the starts

`starts.json` contains the exact container, initial wrist and reference poses. We took training demo 15's final left wrist relative to its container and expressed it at each new placement. These synthetic starts have no recorded expert trajectory, so there is no expert path error to plot.

At 30° the tip starts at least 24 cm from the opening. The 30° condition is below the smallest observed training rotation (about 49.6°). The starts and trained checkpoints differ from the fixed-container experiment. Compare EFMP and RFMP within each test before comparing experiments.
