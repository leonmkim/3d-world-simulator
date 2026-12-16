# Object-Only Dynamics Segments, Rollout, and Predictions

This directory connects the released Deform360 dynamics model (`deform360/model.py`,
`deform360/data.py`, `deform360/prepare.py`, and `deform360/train.py`) to object-only
latents and prescribed gripper trajectories without modifying any upstream file.

## 1. Sprint Procedure Commands (Deform360)

All commands run with the site's read-only isolated Python 3.10 interpreter (`PY310`) and
`PYTHONPATH="$FORK"`.

### Approved Dynamics Schedules and Selected Checkpoints

| Sprint run | Total updates | Epochs x `--iters` | `--ar-schedule` | `--ar-schedule-epochs` (cumulative ends) | `--save-interval` | Final-stage checkpoint |
|---|---:|---|---|---|---|---|
| **E** (40-frame clip) | 500 | `5 x 100` | `1 2 3 4 5` | `1 2 3 4 5` | `1` | `model_4.pth` |
| **S1** (6 rope recordings) | 5,000 | `50 x 100` | `1 2 3 4 5` | `4 8 13 17 50` | `10` | `model_49.pth` |
| **8,000-update runs** | 8,000 | `80 x 100` | `1 2 3 4 5` | `7 13 20 27 80` | `10` | `model_79.pth` |

### Step 1 — Build Dynamics Segments (released erosion order, preserves pre-clip `development_train` spans)

```bash
PYTHONPATH="$FORK" "$PY310" -B -m baseline.segments --latents "$LATENTS_DIR" --out "$SEGMENTS_DIR" --batch-size 8
```

### Step 2 — Monitored, Seeded Dynamics Training (Sprint Wrappers Only)

Do **not** invoke bare `python -m deform360.train` for sprint runs. Sprint training runs
through the monitored wrapper so window draws are seeded across loader wraps, pre-step
finiteness checks preserve `last_valid.pth`, and draw logs, noise draws, and curve files
are recorded without editing `deform360/train.py`.

- **GRASP (and resumable workstation runs) via `dyn_worker.py`:**
  Set `DYN_WORKER="/mnt/data0/magna/belt_perception_runs/world_simulator_baseline_20261215/COORD/sprint1/S0_grasp/run_r1/runner/dyn_worker.py"`.
  - **Run E (500 updates, selects `model_4.pth`):**
    ```bash
    PYTHONPATH="$FORK" "$PY310" -B "$DYN_WORKER" --run E --attempt "$ATTEMPT" --site "$SITE" --segments-dir "$TRAIN_SEGMENTS" --out-dir "$DYN_RUN_DIR" --parent-commit "$PARENT_SHA" --fork-commit "$FORK_SHA" --seed 1701 --iters 100 --ar-schedule 1 2 3 4 5 --ar-schedule-epochs 1 2 3 4 5 --save-interval 1
    ```
  - **Run S1 (5,000 updates, selects `model_49.pth`):**
    ```bash
    PYTHONPATH="$FORK" "$PY310" -B "$DYN_WORKER" --run S1 --attempt "$ATTEMPT" --site "$SITE" --segments-dir "$TRAIN_SEGMENTS" --out-dir "$DYN_RUN_DIR" --parent-commit "$PARENT_SHA" --fork-commit "$FORK_SHA" --seed 1701 --iters 100 --ar-schedule 1 2 3 4 5 --ar-schedule-epochs 4 8 13 17 50 --save-interval 10
    ```
  - **8,000-update runs (selects `model_79.pth`):**
    ```bash
    PYTHONPATH="$FORK" "$PY310" -B "$DYN_WORKER" --run "$RUN_ID" --attempt "$ATTEMPT" --site "$SITE" --segments-dir "$TRAIN_SEGMENTS" --out-dir "$DYN_RUN_DIR" --parent-commit "$PARENT_SHA" --fork-commit "$FORK_SHA" --seed 1701 --iters 100 --ar-schedule 1 2 3 4 5 --ar-schedule-epochs 7 13 20 27 80 --save-interval 10
    ```
- **Workstation wrapper (`dynamics_monitor_wrapper.py`, once its checkpoint-save recursion fix is cleared):**
  Set `MON_WRAPPER="/mnt/data0/magna/belt_perception_runs/world_simulator_baseline_20261215/COORD/sprint1/E/run_r1/runner/dynamics_monitor_wrapper.py"`.
  - **Run E (`model_4.pth`):**
    ```bash
    PYTHONPATH="$FORK" "$PY310" -B "$MON_WRAPPER" -- --latent-dir "$TRAIN_SEGMENTS" --val-latent-dir "$VAL_SEGMENTS" --out-dir "$DYN_RUN_DIR" --seed 1701 --iters 100 --ar-schedule 1 2 3 4 5 --ar-schedule-epochs 1 2 3 4 5 --save-interval 1
    ```
  - **Run S1 (`model_49.pth`):**
    ```bash
    PYTHONPATH="$FORK" "$PY310" -B "$MON_WRAPPER" -- --latent-dir "$TRAIN_SEGMENTS" --val-latent-dir "$VAL_SEGMENTS" --out-dir "$DYN_RUN_DIR" --seed 1701 --iters 100 --ar-schedule 1 2 3 4 5 --ar-schedule-epochs 4 8 13 17 50 --save-interval 10
    ```
  - **8,000-update runs (`model_79.pth`):**
    ```bash
    PYTHONPATH="$FORK" "$PY310" -B "$MON_WRAPPER" -- --latent-dir "$TRAIN_SEGMENTS" --val-latent-dir "$VAL_SEGMENTS" --out-dir "$DYN_RUN_DIR" --seed 1701 --iters 100 --ar-schedule 1 2 3 4 5 --ar-schedule-epochs 7 13 20 27 80 --save-interval 10
    ```
- **Reference only (NOT a sprint procedure):** Bare `PYTHONPATH="$FORK" "$PY310" -B -m deform360.train --latent-dir "$TRAIN_SEGMENTS" --val-latent-dir "$VAL_SEGMENTS" --out-dir "$DYN_RUN_DIR"` runs the unmodified upstream 120,000-update schedule (`240 epochs x 500 updates`, ending at `model_239.pth`) with unseeded window draws and without pre-step finiteness checks, draw logs, or curve output.

### Step 3 — Open-Loop Rollout (Restricted Checkpoint Load, Explicit Exclusive `--stop-frame`)

Set `SELECTED_CKPT` to the run's approved final-stage checkpoint (`$DYN_RUN_DIR/dynamics/checkpoints/model_4.pth` for E, `model_49.pth` for S1, `model_79.pth` for 8,000-update runs; or `$DYN_RUN_DIR/checkpoints/model_*.pth` for `dynamics_monitor_wrapper.py`):

```bash
PYTHONPATH="$FORK" "$PY310" -B -m baseline.rollout --checkpoint "$SELECTED_CKPT" --seed-latents "$SEED_LATENTS_H5" --seed-episode "$SEED_EPISODE_H5" --stop-frame "$STOP_FRAME" --seed 0 --bf16 --out-latents "$OUT_LATENTS_H5" --out-trace "$OUT_TRACE_TSV" --out-noise-log "$OUT_NOISE_TSV"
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
  observation `t+1` is first read for target `t+2`. When the true-history HDF5 specifies a
  different workspace than the loaded model, `rollout.py` refuses unless `--rebind-workspace`
  (or explicit `--workspace-min`/`--workspace-max`) is passed; it never infers another
  workspace silently from file attributes.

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

## 9. Monitored Dynamics Wrapper (`baseline/train_dynamics.py`) for Pretraining and Adaptation

`baseline/train_dynamics.py` wraps the unchanged released `deform360/train.py` in `baseline/`
without modifying any file under `deform360/`:

- **Bounded segment handle pool (`--max-open-handles`, default `64`):** Both
  `SeededSegmentDataset` (`baseline/segments.py`) and `MonitoredSegmentDataset`
  (`baseline/train_dynamics.py`) cap concurrently open segment HDF5 handles per worker via an
  LRU pool and compute `compute_action_norm_params()` while closing every file immediately,
  matching `deform360.data.SegmentDataset` bit-for-bit across `1,500+` segments.
- **Seeded draws, atomic single-file checkpoints, and sprint monitoring records:** Uses
  `DeterministicWrapBatchSampler` and `MonitoredSegmentDataset` to seed window draws across
  loader wraps independently of `DataLoader` workers, verifies finite loss and gradients
  before every `optimizer.step()` (preserving `last_valid.pth`), embeds the `weights_only=True`-safe
  `restart_state` (epoch, global step, dataset identity, and Python/NumPy/PyTorch RNG states)
  directly inside every atomically written `.pth` checkpoint so a kill at any moment leaves a
  matching model-and-RNG pair (never writing a separate `.restart_state.pt` sidecar; legacy
  checkpoints without embedded `restart_state` require a matching-epoch sidecar and refuse
  both torn pairs and missing sidecars unless `--allow-legacy-missing-restart-state` is passed
  explicitly), and records `draws.tsv`, `noise_draws.tsv`, `rng_states.tsv`, `updates.tsv`,
  and `curve.tsv`.
- **Per-interaction adaptation (`--init-from`):**
  - Loads parent weights and parent `action_mean`/`action_std` via
    `restricted_load_dynamics_checkpoint` (`weights_only=True` with explicit NumPy allowlist)
    and writes the parent statistics to `out_dir/action_norm_params.npz` before invoking
    `deform360.train.main()`, so action statistics are never recomputed from a single clip.
  - Starts a fresh `AdamW` optimizer and fresh `CosineAnnealingLR` at epoch `0`, update `0`.
  - Supports a fixed number of feedback steps via `--fixed-ar <K>` (for example `--fixed-ar 5
    --n-epochs 20 --iters 100 --lr 1e-5 --min-lr 1e-6`) while keeping the released five-stage
    schedule (`1 2 3 4 5` / `20 40 60 80 240`) as default.
  - Saves immutable restricted-loadable checkpoints at requested update counts via
    `--checkpoint-updates` (for example `--checkpoint-updates 250 500 1000 2000` ->
    `checkpoints/update_000250.pth`, `update_000500.pth`, `update_001000.pth`,
    `update_002000.pth`, including mid-epoch boundaries right after `opt.step()` and
    `sched.step()`).
  - Supports cross-workspace adaptation via `--rebind-workspace --workspace-min ...
    --workspace-max ...`, binding `SpatialCoarse.lo` and `vs` to the new box after loading
    parent weights while preserving parent `action_mean` and `action_std` (and refusing silent
    workspace mismatches when `--rebind-workspace` is omitted).
- **Strict `--resume` identity binding and action-stat preservation:** `--resume` continues
  the same run using restricted loading, binds strictly to the actual input segment files via
  `dataset_identity["input_files"]`, and refuses any differing file (even with identical
  segment labels) with a message naming the first differing file and recommending `--init-from`.
  Manifest digests (from `--manifest-tsv` or sibling `outputs.tsv`/`inputs.tsv`) are matched
  strictly by resolved full path (never basename); unlisted paths are hashed directly, every
  matched file verifies byte size when provided, a deterministic sample of up to 8 files is
  verified against real SHA-256 on every run, and on `--resume` of fine-tuning/small runs
  (`<= 32` files) every file's real SHA-256 is verified. Before `deform360/train.py` builds its
  datasets, `--resume` also validates the checkpoint's `action_mean`/`action_std` against its
  model buffers, restores them into `out_dir/action_norm_params.npz` when resuming into a fresh
  output directory, and refuses conflicting existing `action_norm_params.npz` files.
