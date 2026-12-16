# Object-Only Dynamics Segments, Rollout, and Predictions

This directory connects the released Deform360 dynamics model (`deform360/model.py`,
`deform360/data.py`, `deform360/prepare.py`, and `deform360/train.py`) to object-only
latents and prescribed gripper trajectories without modifying any upstream file.

## 1. One-Line Sprint Commands (Deform360)

All commands run with the site's read-only isolated Python 3.10 interpreter (`PY310`) and
`PYTHONPATH="$FORK"`:

- **Build dynamics segments (released erosion order, default):**
  ```bash
  PYTHONPATH="$FORK" "$PY310" -B -m baseline.segments --latents "$LATENTS_DIR" --out "$SEGMENTS_DIR" --batch-size 8
  ```
- **Train dynamics (unmodified released Deform360 trainer):**
  ```bash
  PYTHONPATH="$FORK" "$PY310" -B -m deform360.train --latent-dir "$TRAIN_SEGMENTS" --val-latent-dir "$VAL_SEGMENTS" --out-dir "$DYN_RUN_DIR" --seed 0
  ```
- **Run open-loop rollout (restricted checkpoint load, explicit exclusive stop frame):**
  ```bash
  PYTHONPATH="$FORK" "$PY310" -B -m baseline.rollout --checkpoint "$DYN_RUN_DIR/checkpoints/model_239.pth" --seed-latents "$SEED_LATENTS_H5" --seed-episode "$SEED_EPISODE_H5" --stop-frame "$END_FRAME" --seed 0 --bf16 --out-latents "$OUT_LATENTS_H5" --out-trace "$OUT_TRACE_TSV"
  ```

## 2. Gripper Conventions and Action Vector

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
   rotation, and row 4 column 0 holds the non-negative opening in meters. `lab_pad_actions`
   applies `model_T_world` once to position and rotation, and never applies the Deform360
   Y-up rotation or the 17 cm fingertip offset.

## 3. Closed-Gripper Segmentation (Contract Update 2)

Training segments use `deform360.prepare.opening_levels` and `closed_frames` (`MIN_GAP = 0.015` m,
closed threshold `lo + 0.15 * (hi - lo)`, `EDGE_FRAMES = 3` -> 7-frame binary erosion with
zero border, `MIN_FRAMES = 30`). Opening levels are always estimated on the complete
prescribed robot stream `full_gripper`.

- **Default order (`erosion_order="released"`, no episode exceptions):**
  - On `role == "evaluation_fit"`, matches `deform360/prepare.py` on the actual fitting-prefix
    indices: index `closed_full[raw_frame]`, erode once with 7 ones and zero border, split on
    array and raw-index discontinuities, and keep runs `>= 30`. Across the 25 Deform360
    evaluation fitting prefixes, this yields **22 eligible prefixes, 1,932 states, and 1,712
    eleven-state starts** (`c20-05`, `c20-07`, and `c20-20` yield 0 dynamics segments while
    all 2,344 fitting observations remain available for the observation autoencoder).
  - On `role == "development_train"` (pre-selected development/external recordings and clips),
    preserves the single full-stream erosion made before clipping accepted spans so an already
    selected clip is never eroded a second time: the first rope clip keeps frames `69..108`
    (**40 states, 30 starts**) and the 6 rope training recordings keep **764 states and 674
    starts** whether exported as full recordings or accepted spans.
- **Labelled option (`erosion_order="full_stream"`, off by default):** Erodes `closed_full`
  once on the full timeline `[0, L)` before intersecting with `raw_frame` (no episode
  exceptions). Across the 25 evaluation prefixes, this yields **23 eligible prefixes, 2,067
  states, and 1,837 starts** (`c20-05` retains its 31-state run).
- **Lab sustained grasps (Contract Update 11):** Lab robot fitting windows are independently
  verified sustained grasps without reliable open/closed clusters. When the two-level detector
  is undefined, `select_closed_segments` erodes each contiguous admitted valid run by 3 states
  at both ends (`binary_erosion` with 7 ones and zero border) before selecting runs of length
  `>= 30` (`lab_sustained_grasp_eroded`, **no uneroded fallback**): an uninterrupted 500-state
  window yields **494 states and 484 starts**.
- **Role isolation:** `write_segments_from_latents`, `compute_action_norm_from_segments`,
  `verify_segment_batches`, and `SeededSegmentDataset` inspect every file's `role` attribute
  before reading arrays and reject `development_reference` and any non-training role.

## 4. Action Normalization, Seeded Wrapper, Noise Logging, and Curves (Contract Update 6)

- **Action normalization:** `compute_action_norm_from_segments` delegates to
  `SegmentDataset.compute_action_norm_params()` on the training population only: near-constant
  dimensions with standard deviation `< 0.02` keep standard deviation `1.0`, and the stride
  column uses mean `0.0` and standard deviation `1.0`.
- **Seeded window & noise sampler (`SeededSegmentDataset` + `SeededDynamicsBatchSampler`, Contract Updates 6 & 9):**
  Upstream `deform360/data.py` uses `np.random.default_rng(None)` when `train=True`. Without
  editing any released file, `build_seeded_dynamics_loader` pairs `SeededDynamicsBatchSampler`
  (yielding `(sample_idx, epoch, batch_idx, sample_pos)` keys across deterministic reshuffled
  passes) with `SeededSegmentDataset`. Repeated visits to the same window across a loader wrap
  inside one epoch receive independent draws of `(stride, start, ref, variant, hist_noise_std,
  noise_seed)` reproducible by `(seed, epoch, batch_idx, sample_pos)`, strictly independent of
  `DataLoader` worker order, and bit-identical after a restart from `(epoch, start_batch)`.
- **History-noise recording and finiteness monitoring:** `HistoryNoiseRecorder` applies
  per-sample batch noise via `sample_train_from_batch` (keyed by `(seed, epoch, batch,
  sample_pos, ar_step)`) or logs inference labels (`0.02`) to TSV.
  `check_finite_loss_and_grads` verifies finite loss and parameter gradients before an
  optimizer step.
- **Trainer curve parsing:** `parse_trainer_log` and `write_training_curve_tsv` parse
  `deform360/train.py` stdout (`[ep ...] ar ... train ... val ... lr ...`) into a curve TSV,
  preserving non-finite flags when a run diverges.
- **Complete-batch check:** `deform360/train.py` uses `DataLoader(..., drop_last=True)`.
  `verify_segment_batches` fails closed unless both train and validation populations form at
  least one complete batch (`len(ds) >= batch_size`).
- **Generator reset before step `s+5`:** `run_open_loop_rollout` and
  `run_true_history_rollout` reset a dedicated generator to `run_seed` inside an isolated
  `torch.random.fork_rng` scope immediately before the first predicted step (`s+5` for
  five-frame seeds, `s+1` for one-frame starts) across every rollout condition.

## 5. Open-Loop Rollout, Exclusive Stop Frame, One-Frame Start, and True-History Diagnostic

All rollouts load checkpoints via `restricted_load_dynamics_checkpoint` (`weights_only=True`
with an explicit NumPy array/scalar allowlist for `deform360/train.py`'s saved `action_mean`
and `action_std`, never switching restricted loading off) and execute `SpatialCoarse` in
`eval()` mode with clean history, noise label `0.02`, target label `1.0`, and unit stride.

- **Explicit exclusive stop frame (Contract Updates 7 & 11):** `run_open_loop_rollout`,
  `run_decoded_persistence`, and `run_true_history_rollout` accept an explicit exclusive
  `stop_frame` (`--stop-frame` in CLI) alongside the roster's original `end_frame`
  (`stop_frame <= end_frame`). The rollout accepts action rows up to `stop_frame` exclusive,
  keeps the roster's original `end_frame` in metadata, and refuses any extra row at or beyond
  `stop_frame` before executing dynamics or reading observations.
- **Normal open-loop rollout (`start_rule="five_real_seed"`, `control_rule="recorded"`):**
  Accepts only a five-frame `forecast_seed` (`[s..s+4]`), prescribed controls `[s, stop_frame)`,
  a frozen model, and frozen statistics (no reference-file argument). Fixed anchor at `s`,
  first target `s+5`, continuous open-loop feedback across split `b` and open grippers.
- **Stationary-control comparison (`control_rule="stationary"`):** Identical observed history
  and fixed anchor `s`, holding both pose and opening at the last observed seed frame (`s+4`
  for five-frame seeds) for all predicted targets.
- **Decoded persistence (`run_decoded_persistence`):** Marks `s..s+4` as `observed_history`
  and repeats the decoded retained Gaussians of state `s+4` across `[s+5, stop_frame)`.
- **Labelled one-frame start (`start_rule="one_frame_repeat_5"`, inference-only):** Optional,
  off by default, never used in training. Repeats the single real latent and action at frame
  `s` five times into the five history slots with fixed anchor `s`, predicting `[s+1, stop_frame)`
  under a distinct method label (`world_simulator_open_loop_one_frame_start`). Its prediction
  array has 1 `observed_history` row (`s`) followed by `predicted` rows `[s+1, stop_frame)`.
- **Flagged true-history diagnostic (`--true-history`):** Restricted strictly to
  `role == "development_reference"` with an empty `case_id` (refused before array reads on
  evaluation files). For target `k >= s+5`, feeds real frames `[k-5..k-1]` and anchor `s`;
  observation `t+1` is first read for target `t+2`.

## 6. Final-Stage Checkpoint Selection

`select_final_stage_checkpoint` excludes `best.pth`, `latest.pth`, early stages
(`epoch < ar_schedule_epochs[-2]`), mismatched horizons (`eval_horizon != 1 + ar_schedule[-1]`),
empty validation batches, non-finite losses, and mismatched `val_population_id`, then selects
minimum `val_loss` breaking ties by earliest `epoch`.

## 7. Prediction Schema, Shared Status Vocabulary, and Counts (Contract Update 7)

`baseline/prediction.py` writes and reads `wsim_prediction_v1` HDF5 files directly compatible
with Task 2's shared parent reader (`belt_perception.world_simulator_baseline.formats.read_prediction`):

- **Status vocabulary:** `observed_history` for observed seed rows, `predicted` for valid
  predicted targets, and `failed:<reason>` for explicit failures (never bare `valid`).
- **One decoded set and separate count logging:** Checks raw finiteness, positive scales,
  nonzero quaternion norms, opacity in `[0, 1]`, and direct RGB in `[0, 1]` before filtering.
  Applies `WorldModel.decode`'s filter once (`scale.max() <= 0.02` m and `opacity > 0.003`),
  retaining that single decoded set for distance, silhouette, and rendering, and logs
  `frames/raw_count`, `frames/kept_count` (retained), and `frames/active_count`
  (`opacity >= 1/255`) separately.
- **Rigid frame conversion:** Maps centers, unit scalar-first quaternions
  ($R^\mathsf{T} R_{\text{Gaussian}}$), optional degree-1 spherical harmonics
  ($P R^\mathsf{T} P^\mathsf{T} c_m$), and optional occupied-cell centers from model
  coordinates to native recording coordinates via `inv(model_T_world)` while storing direct
  `[0, 1]` colors without a second conversion.

## 8. Lab Workspace Adapter (Contract Update 5, Separate from Deform360)

Deform360 jobs use `deform360/train.py` and `SpatialCoarse` with default `BOUNDS` unchanged.
For lab jobs, `baseline/rollout.py` provides a separate audited adapter:

- `LabWorkspaceSpec` requires transfer bounds frozen without evaluation-object observations.
- `build_lab_dynamics_adapter` and `reload_lab_dynamics_weights` bind the frozen lab origin
  and `(workspace_max_m - workspace_min_m) / 32` spacing to `SpatialCoarse.lo` and
  `SpatialCoarse.vs` both at construction and after every restricted checkpoint load so
  checkpoint buffers from Deform360 never overwrite the lab box.
- `verify_lab_workspace_binding` verifies encoder bounds, `spatial_action` contact-map
  peaks, `gripper_region` loss boxes, and decoded metric cell coordinates against the same
  frozen box before any optimization begins.
