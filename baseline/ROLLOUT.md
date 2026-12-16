# Object-Only Dynamics Segments, Rollout, and Predictions

This directory connects the released Deform360 dynamics model (`deform360/model.py`,
`deform360/data.py`, `deform360/prepare.py`, and `deform360/train.py`) to object-only
latents and prescribed gripper trajectories without modifying any upstream file.

## 1. Gripper Conventions and Action Vector

Every segment file stores 22-column float32 actions (`action` `[T, 22]`). At training and
inference time, `deform360.data.with_stride` appends the frame stride as column 22 to form
the 23-column vector expected by `SpatialCoarse`:

- Arm 0 (columns `0..9`): contact point `(x, y, z)` in simulator meters, the first two rows
  of the simulator-frame gripper rotation matrix flattened row-major (`6` values), and
  opening in meters (`1` value).
- Arm 1 (columns `10..19`): identical layout; all zeros when only one arm is present.
- Presence flags (columns `20..21`): `1.0` for present arms, `0.0` for absent arms.
- Stride (column `22`, added by `with_stride`): integer frame stride (`1` during validation
  and inference; `1..min(5, floor((T-1)/10))` during training).

Two source gripper conventions are supported by `baseline/segments.py`:

1. **`deform360_raw`** (Deform360 recordings): Calls `deform360.prepare.gripper_actions`
   unchanged. For `Y_UP_TO_Z_UP` rotation $R$ mapping $(x,y,z)\mapsto(x,-z,y)$ and recorded
   pose $(p, Q)$, $Q_m = R Q$ and $p_{\text{contact}} = R p + Q_m (0, 0.17, 0)^\mathsf{T}$
   (17 centimeters along the gripper's local second axis). An identity rotation at the origin
   produces contact `(0, 0, 0.17)` meters.
2. **`lab_pad`** (In-lab robot recordings, Panda then UR10): Row 0 already holds the
   calibrated opposing pad center midpoint in meters, rows 1 to 3 hold the calibrated tool
   rotation, and row 4 column 0 holds the non-negative opening in meters (negative nominal
   Robotiq kinematic gaps are clamped to zero upstream). `lab_pad_actions` applies
   `model_T_world` once to position and rotation, and never applies the Deform360 Y-up
   rotation or the 17 cm fingertip offset.

For lab workspaces, `baseline/rollout.py:bind_workspace` binds `SpatialCoarse.lo` and
`SpatialCoarse.vs` to `(workspace_max_m - workspace_min_m) / 32` after loading model
weights so spatial contact heatmaps (`SIGMA = 1.5` voxels) and gripper loss boxes match the
encoder grid.

## 2. Closed-Gripper Segmentation and Exceptions

Training segments use `deform360.prepare.opening_levels` and `closed_frames` (`MIN_GAP = 0.015` m,
closed threshold `lo + 0.15 * (hi - lo)`, `EDGE_FRAMES = 3` -> 7-frame binary erosion with
zero border, `MIN_FRAMES = 30`).

- **Single full-timeline erosion.** Unlike upstream `deform360/prepare.py`, which erodes
  `closed[raw]` after slicing, `baseline/segments.py:select_closed_segments` computes
  `closed_frames` and erodes **once** on the complete prescribed gripper timeline `[0, L)`,
  then intersects with admitted indices `raw_frame`, splits at every index or raw-frame gap,
  and keeps runs of length `>= 30`. Missing full prescribed grippers raise an error for
  `deform360_raw` so a clipped prefix cannot be eroded a second time.
- **Strict counts vs named evaluation exceptions.** Across the 25 Deform360 evaluation
  prefixes, the strict rule yields qualifying runs on 23 cases totaling **2,067 states**
  (including `c20-05`, whose 31-state run survives full-timeline erosion instead of dropping
  to 28 under slice erosion). Both strict and effective counts are recorded in
  `summary.json`. Two named exceptions yield **2,128 available dynamics states**:
  - `c20-20` (`060-bread-cloth/episode_9`): keeps the full 26-state eroded run `[263, 289)`
    (`c20-20_short_eroded_run`), supplying 16 eleven-state starts.
  - `c20-07` (`061-cup/episode_3`): the whole-recording opening gap is 14.317 mm (< 15 mm),
    so `opening_levels` returns `None`; keeps the 35 contiguous fitting states `[98, 133)`
    (`c20-07_sub_min_gap_contiguous_fit`).
- **Lab sustained grasps.** Lab robot fitting windows are sustained grasps without reliable
  open/closed clusters. `select_closed_segments` reports the strict two-level result first
  and, when the detector is undefined, keeps contiguous finite runs of length `>= 30`
  (`lab_sustained_grasp_fallback`).
- **Role isolation.** `write_segments_from_latents`, `compute_action_norm_from_segments`,
  and `verify_segment_batches` inspect every file's `role` attribute before reading array
  datasets and reject `development_reference` and any non-training role.

## 3. Action Normalization, Sampler Behavior, and Complete Batches

- **Action normalization.** `compute_action_norm_from_segments` delegates to
  `SegmentDataset.compute_action_norm_params()` on the training population only: near-constant
  dimensions with standard deviation `< 0.02` keep standard deviation `1.0`, and the stride
  column uses mean `0.0` and standard deviation `1.0`. Validation and inference use frozen
  training statistics.
- **Upstream sampler limitation (`default_rng(None)`).** In `deform360/data.py`,
  `SegmentDataset.__getitem__` creates `np.random.default_rng(None)` when `train=True`
  (ignoring `torch.manual_seed` and `np.random.seed` for stride, start, reference, and
  encoding-variant draws). Validation (`train=False`) uses deterministic `default_rng(1200 + i)`,
  stride 1, encoding variant 0, and reference `ref <= s + 4` (never later than the last
  history frame). Because upstream files stay unmodified, training runs cannot achieve
  bit-identical data order from `--seed` alone.
- **Complete-batch check.** `deform360/train.py` uses `DataLoader(..., drop_last=True)` for
  both training and validation. If a split has fewer than `batch_size` eleven-state starts
  (default `batch_size = 8`, `seq_len = 11`), `val_loader` produces zero batches and logs a
  spurious `0.0` loss. `verify_segment_batches` fails closed unless both train and validation
  populations form at least one complete batch.

## 4. Open-Loop Rollout, Comparisons, and True-History Diagnostic

All rollouts use `SpatialCoarse` in `eval()` mode with frozen weights, frozen normalization
statistics, clean history latents, `INFER_HIST_NOISE = 0.02` for all five history slots,
noise label `1.0` for the target slot (via `deform360.train.step`), and unit stride `1`.

- **Normal open-loop rollout (`run_open_loop_rollout`, `control_rule="recorded"`):**
  Accepts only a five-frame `forecast_seed` (`[s, s+1, s+2, s+3, s+4]`), prescribed controls
  covering `[s, e)` with `e >= s + 6`, a frozen model, and frozen statistics. It has no
  reference-file argument. The reference anchor stays fixed at state `s` (`z[s]` and
  `action[s]`). Target `s+5` is predicted first; every predicted latent is fed back into the
  five-frame history continuously through `e - 1` without restarting at split boundary `b` or
  skipping open-gripper frames.
- **Stationary-control comparison (`control_rule="stationary"`):** Uses the identical
  five-frame observed history and history actions `s..s+4` and fixed anchor `s`, then holds
  both gripper pose and opening at state `s+4` for every target `s+5..e-1`.
- **Decoded persistence (`run_decoded_persistence`):** Marks `s..s+4` as `observed_history`
  and repeats the decoded retained Gaussians of state `s+4` across all predicted endpoints
  `[s+5, e)`.
- **Flagged true-history diagnostic (`rollout.py --true-history`):** Restricted strictly to
  `role == "development_reference"` with an empty `case_id` (refused before array reads on
  evaluation files). Uses frozen training statistics and fixed anchor `s`. For target frame
  `k >= s + 5`, feeds the five real latents and actions `[k-5, k-4, k-3, k-2, k-1]` and
  target action `k`. Observation `t+1` is never read when predicting `t+1`; it first enters
  history when predicting `t+2`. Every step records exact read frame indices in the action
  trace.

## 5. Final-Stage Checkpoint Selection

The released `deform360/train.py` uses five autoregressive feedback stages
(`ar_schedule = [1, 2, 3, 4, 5]`, `ar_schedule_epochs = [20, 40, 60, 80, 240]`). Because
`best.pth` compares validation losses across changing horizons (`1 + max_ar` from 2 to 6)
and `latest.pth` is a rolling file, neither establishes the best final-stage model. The
release provides no Deform360 checkpoint selection script.

`baseline/rollout.py:select_final_stage_checkpoint` implements our reproducible rule:

1. Exclude `best.pth`, `latest.pth`, and any checkpoint flagged as rolling or mixed.
2. Require `epoch >= ar_schedule_epochs[-2]` (epoch `>= 80` for default stages).
3. Require fixed evaluation horizon `1 + ar_schedule[-1]` (6 predictions for default stages),
   nonempty validation batches (`val_batches > 0`), finite validation loss, and identical
   `val_population_id` across all eligible candidates.
4. Select the minimum `val_loss`, breaking ties by earliest `epoch`.

## 6. Prediction File Filtering and Frame Conversion

`baseline/prediction.py` writes and reads `wsim_prediction_v1` HDF5 files:

- Before filtering, checks raw finiteness, strictly positive scales, nonzero quaternion
  norms, opacity in `[0, 1]`, and direct RGB in `[0, 1]`. Failures are recorded explicitly
  with zero retained Gaussians and their prefilter `raw_count`.
- Applies the common `WorldModel.decode` inference filter **once**: retains Gaussians with
  `scale.max() <= 0.02` meters and `opacity > 0.003`. An empty retained set is recorded as
  `empty_retained`. Passing `already_filtered=True` raises an error to prevent double
  filtering.
- Stores direct `[0, 1]` colors without a second conversion (`signed_rgb=False` by default).
- Maps retained centers, unit scalar-first quaternions ($R^\mathsf{T} R_{\text{Gaussian}}$),
  optional degree-1 spherical harmonics ($P R^\mathsf{T} P^\mathsf{T} c_m$ matching
  `gsplat`'s `[-y, +z, -x]` basis), and optional occupied-cell centers from model coordinates
  back to native recording coordinates using `inv(model_T_world)`.
