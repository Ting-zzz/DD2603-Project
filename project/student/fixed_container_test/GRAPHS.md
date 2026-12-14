# EFMP and RFMP on fixed-container test starts

Use `trials.csv` for success and endpoint graphs. Each row is a trial. Join it to the measured left-wrist samples in `trajectories.csv` using `policy`, `pass_number` and `start_id`. The CSV files are self-contained. `source_run` records the original log location for traceability.

## What to plot

- **Completion by angle.** Group by `policy` and `theta_deg` and average `success` (0 or 1). The rod tip must be inside, the rod released and the trial free of safety stops. `summary.json` gives the counts. Use `rod_inside` and `rod_free_at_end` to separate placement from release failures.
- **Endpoint error.** `position_error_m` and `theta_e_deg` compare the wrist with the shared reference in `starts.json`. The angle is the shortest 3D rotation from the final logged wrist orientation to the reference. Depth is blank when the tip is outside. A first-command safety stop counts as a failure, with no measured trajectory or angular error. Report how many traces contribute to each mean.
- **Motion.** For a given start and policy, use `time_s` (seconds since rollout start), XYZ in metres and quaternions in **w, x, y, z** order in the robot base frame. For mean curves, resample each trial separately onto a common time grid. Separate early stops from complete movements. Gripper closing and commands are matched by timestamp, with blanks for missing readings.

There are five matched starting positions at each of 30°, 90°, 120° and 150°. Each `anchor_demo` identifies the same position across angles. `theta_deg` measures the starting rotation to the shared reference. With seven passes, each policy has 35 trials per angle across **five distinct starts**. For variability across starts, average the repeats per start first.

The right hand and container stay fixed. These synthetic starts have no recorded expert trajectory. The anchor demo supplied a nearby starting pose only. Compare the two policies' tracks and endpoint errors without drawing an expert path between the endpoints.
