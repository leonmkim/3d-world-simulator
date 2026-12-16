# Object-Only Autoencoder and Latent Export

This document describes the object-only hybrid particle-voxel autoencoder,
training objective, monitoring/restart contract, and latent exporter in
`baseline/` under Contract Updates 1, 3, 4, 6, and 7. It explicitly
distinguishes the released executable code (`e17a08a20`), the unpublished
Deform360 description in the paper (Table 3 and Appendix B of
`iclr2027_conference.tex`), and every remaining difference in our object-only
adaptation.

## 1. Builder and Spatial Hierarchy

The released repository does not include a Deform360 autoencoder builder or
checkpoint. Our adaptation uses the released executable builder (`models/build.py`
and `models/particle_vae.py`) as the primary two-level model and supports a
separate three-level diagnostic decoder to test finer spatial resolution on the
same `32 x 32 x 32` latent bottleneck. Neither claims to reproduce the
unpublished paper Table 3 widths or two-stage refinement head.

| Component | Released executable (`make_vae` / `scripts/train_vae.py`) | Paper Deform360 description (Table 3) | Object-only adaptation (`baseline/codec.py`) |
|---|---|---|---|
| Bottleneck latent grid `(X, Y, Z)` | Task-dependent (e.g., `64x32x64` cloth) | `32 x 32 x 32` | `32 x 32 x 32` (default) |
| Workspace extent `(X, Y, Z)` | Task-dependent (`tasks.py`) | `0.515 x 0.525 x 0.380` m | Supplied by episode/settings; Deform360 `BOUNDS`: `[-0.025, 0.490] x [-0.415, 0.110] x [-0.100, 0.280]` m |
| Input features | 6 (`xyz` normalized + signed RGB) | 6 (`xyz` + RGB) | 6 (`xyz` normalized + signed RGB; zero RGB channels when geometry-only) |
| Sparse encoder channels | `(16, 32, 64)`, residual + feat skip + RGB branch | `(8, 16, 32, 64)` | `(16, 32, 64)` (exact `make_vae` encoder) |
| Latent channels and normalization | `8`, four-plus-four L2 normalization (`latent_split=4`) | `8`, no KL regularization | `8`, four-plus-four L2 normalization (`normalize_latent`) |
| Decoder channels | `(128, 64)` (2 levels, `up_scales=[1, 2]`, `finest=1`) | `(320, 160, 80)` (3 levels) | Primary: `(128, 64)` (`64^3`, `finest=1`); Diagnostic: `(128, 64, 64)` (`128^3`, `finest=2`) |
| Deform360 finest cell edges `(X, Y, Z)` | N/A | `4.02 x 4.10 x 2.97` mm (`128^3`) | Two-level (`64^3`): `8.05 x 8.20 x 5.94` mm; Three-level (`128^3`): `4.02 x 4.10 x 2.97` mm |
| Gaussian head | `BigHeadRoundShim(64, K=16, hidden=1024, shape="aniso")` | Hidden `64`, 2 refinement stages, degree-1 spherical harmonics | `BigHeadRoundShim(64, K=16, hidden=1024, shape="aniso")`, direct RGB only (`sh1=False`), single refinement |
| Feature hook for Gaussian head | `decoder.up_finest` hook (pre-`final_z_mix`, `train_vae.py:377`) | Unspecified | `decoder.up_finest` hook (pre-`final_z_mix`, matching `train_vae.py:377` and `world_model.py:102`) |
| Precision | Full precision (`float32`) for autoencoder & head; released `lpips_masked_loss` runs VGG under `bfloat16` autocast on CUDA (`PERCEP_AUTOCAST=True`) | Unspecified | Full precision (`float32`) for autoencoder & head (no autocast); calls released `lpips_masked_loss` unchanged (VGG autocast to `bfloat16` on CUDA, scalar cast back to `float32`) |

### Important upstream notes

- `_ParticleDecoder` in `models/particle_vae.py` defines `FINEST_ALIAS = 2` and
  copies level-1 keys (`scene_occ_1`, `rgb_1`, ...) to `*_2` when `finest == 1`.
  Presence of `scene_occ_2` in the two-level model does **not** establish a third
  decoder level. `ObjectCodec` verifies true spatial hierarchy through
  `vae.grid_shapes` and `vae.decoder.finest` (`1` for two-level `64^3`, `2` for
  three-level `128^3`).
- `BigHeadRoundShim.forward` returns `(r, r)` (the same dictionary twice). Our
  trainer and decoder treat this as a single refinement stage and evaluate
  particle and rendering losses once.
- The three-level `(128, 64, 64)` diagnostic variant changes decoder capacity,
  occupancy supervision depth, and the physical extent of `3 x 3 x 3` local
  Chamfer neighborhoods in addition to halving finest cell edges; it evaluates
  that decoder variant rather than isolating voxel size alone.

## 2. Coordinates, Input Sampling, and Normalization

- **Single frame transform:** `baseline/episode.py` reads `wsim_episode_v1`
  files using `h5py` directly and maps native world points and cameras into
  simulator coordinates once using `model_T_world` (`xyz_model = xyz_world @ R^T + t`,
  `camera_T_model = camera_T_world @ inv(model_T_world)`). Spatial tensors use
  `(z, y, x)` indexing; metric vectors use `(x, y, z)`.
- **Bounds filtering before sampling:** Points outside
  `[workspace_min_m, workspace_max_m]` are counted per frame and filtered out
  before sampling and voxelization so out-of-range points never clamp onto
  boundary voxels. Complete clouds remain retained on `FramePointCloud` and in
  independent scoring references.
- **Training-only position statistics:** `ObjectEpisodeDataset.compute_norm_params`
  follows `AlohaPackedPCDataset.compute_norm_params` (`datasets/aloha_packed.py:107-118`):
  fixed generator seed `0`, up to `200` training frames, up to `4,000` in-bounds
  points per frame, `pos_std = std + 1e-6`, computed strictly on admitted
  training observations (`development_reference` and `forecast_seed` rejected
  before array reads). `model.encode(xyz_norm, rgb_signed, pos_mean=pos_mean, pos_std=pos_std)`
  recovers metric positions inside the encoder so voxelization occurs at true
  metric coordinates.
- **Point sampling and recorded draws:** Training and export sample up to
  `50,000` unpadded in-bounds points without replacement (preserving all points
  when fewer than `50,000` exist). Consistency regularization draws a fresh
  permutation of half that sampled count (up to `25,000` points). Every step
  fixes and records `sample_seed`, `consistency_seed`, `view_draw_seed`,
  `seed_choice_seed`, and `noise_std`.
- **Byte color conversion:** Unsigned 8-bit RGB arrays are converted to
  `float32` before computing `2.0 * rgb / 255.0 - 1.0`.
- **Geometry-only inputs:** When `color_available=False` (`points/rgb` and
  `images/rgb_png` absent), no fake RGB images or targets are synthesized.
  The 6-channel encoder receives zero-filled color channels, voxel RGB weight
  and Chamfer RGB weight are set to `0.0`, and RGB/SSIM/LPIPS render losses are
  skipped while occupancy, geometry Chamfer, and valid depth losses remain
  active.
- **Empty support:** Frames with zero in-bounds points are preserved without
  crashing; the encoder emits a zero latent with `empty_support=True`, and
  consistency uses the whole-grid fallback.

## 3. Supervision Targets, Head Seeding, and Loss Terms

All supervision uses `scene_occ_{i}` alone for objects and reuses the upstream
helpers in `models/losses.py`, `models/seed_upsample.py`, and
`models/gsplat_render_loss.py`:

1. **Occupancy and voxel color (`compute_occupancy_loss`):**
   - Binary cross-entropy with logits at every decoder level against
     `compute_occupancy_targets(xyz_model, bmin, bmax, grid_shapes)` with
     positive-class weight clamped at `20`.
   - Mean absolute color error on occupied finest cells against
     `compute_rgb_target` (plus the upstream `0.1x` empty-cell regularizer),
     weighted by `1.0` when color is available and `0.0` when geometry-only.
2. **Subsampling consistency (`100.0 * MSE`):**
   - Mean squared error between normalized latent means of the primary sample
     (`<= 50,000`) and half-sized consistency sample (`<= 25,000`) restricted to
     occupied bottleneck cells from `encoder._compute_bottleneck_occ_mask`, with
     whole-grid `F.mse_loss` fallback when the bottleneck mask is empty.
3. **Head seeding and empty-head handling (Update 3, `scripts/train_vae.py:249-264`, M1):**
   - During **training** (`train=True`), 50% of updates (`gt_seed_prob=0.5`,
     seeded via `seed_choice_seed`) take the **deduplicated union** of observed
     ground-truth finest occupancy and detached predicted finest occupancy
     (`(occ_logits[-1].detach() > 0.0) | (occ_targets[-1] > 0.5)`, matching the
     union footprint of `models/class_seeds.py`), and 50% take detached
     predicted finest occupancy only (`occ_logits[-1].detach() > 0.0`). Both
     branches apply the released training cap of `100,000` seeds
     (`DEFAULT_MAX_SEEDS`) after deduplication.
   - During **validation and inference** (`train=False`), seeds come strictly
     from predicted `scene_occ > 0` only, and inference (`decode_raw` /
     `decode_object`) is **uncapped** by default (`max_seeds=None`), matching
     `WorldModel.decode`.
   - When zero seeds are selected (`n_seeds == 0`, recorded as
     `empty_head=True`), the Gaussian head, local Chamfer, and rendering losses
     are skipped cleanly (`0.0`); in Phase B (frozen autoencoder), the step is
     logged with `stepped=False` without crashing.
4. **Local particle Chamfer (`local_chamfer_loss`, single refinement):**
   - Evaluated once on valid `3 x 3 x 3` finest-voxel neighborhoods with the
     released forward and backward unsquared Euclidean distances (`bwd_weight=1.0`)
     and nearest-assignment color L1 error at weight `0.1` (`0.0` when
     geometry-only). Distinct from the benchmark one-way L1 coordinate distance.
   - Weighted by `1.0` in Phase B (frozen autoencoder) and `0.3` in Phase C
     (joint training).
5. **Antialiased rendering and depth (`render_round_loss`, `render_depth_loss`):**
   - Uses fixed workspace crops `images/crop_xyxy` and shifted intrinsics
     (`K_crop[0,2] = K[0,2] - x0`, `K_crop[1,2] = K[1,2] - y0`), black
     object-only background (`bg=None`), and `gsplat`
     `rasterize_mode="antialiased"` with `0.05 m` / `10.0 m` near/far planes.
   - **Object pixel weighting (Update 3):** Retains the released full-recipe
     object weighting in `render_round_loss`: `obj_alpha=9.0`, `obj_band_px=10`,
     `band_outside_valid=False` (weighting object pixels plus a 10-pixel halo
     `10x` over empty visible crop background in L1 and SSIM).
   - **View selection:** Defaults to all calibrated views per update
     (`--render-views-per-step None`). Setting `--render-views-per-step 4` on
     32- or 36-camera Deform360 recordings uniformly draws 4 views per update
     with recorded `view_draw_seed`, `sampled_view_indices`, and
     `view_sampling_adaptation=True` (explicitly labeled as a throughput
     adaptation). Validation always evaluates all views.
   - Qualified full-resolution exclusion masks (`images/ignore_png`) are sliced
     to the crop; the object mask takes precedence over exclusions.
   - Signed head colors `r["rgb"]` in `[-1, 1]` are passed directly to
     `render_round_loss` and `render_depth_loss`, which convert to `[0, 1]`
     internally once.
   - Rendering objective:
     `4.0 * (L_RGB + 0.5 * L_SSIM + 1.0 * L_LPIPS) + 2.0 * L_depth`
     where `L_RGB` is object-weighted masked L1, `L_SSIM = (1 - SSIM) / 2`,
     `L_depth` applies `gt_minpool=1` over valid positive depth and re-masks
     qualified exclusions after pooling (`pool_valid_depth`) so excluded depth
     pixels remain strictly excluded before `render_depth_loss(..., min_alpha=0.05)`
     (decoded from 16-bit millimeter `images/depth_png` with `depth_unit_m=0.001`
     per Contract Update 1, or legacy `images/depth_m`), and `L_LPIPS` uses real
     VGG16 perceptual similarity through the released `lpips_masked_loss`
     helper (which runs VGG in `bfloat16` autocast on CUDA via
     `PERCEP_AUTOCAST=True` and returns a `float32` scalar, distinct from the
     AlexNet benchmark metric). We follow the executable depth weight `2.0`
     (`scripts/train_vae.py`) rather than the paper's printed `1.0`.

### Verified local VGG16 perceptual weights (Contract Update 4)

`baseline/train_codec.py` loads real VGG16 + LPIPS strictly offline via
`load_local_vgg_lpips`, verifying that `vgg16-397923af.pth` has SHA-256 prefix
`397923af` (`397923af8e79cdbb6a7127f12361acd7a2f83e06b05044ddf496e83de57a5bf0`),
loading all 26 convolutional tensors with `weights_only=True` alongside
`lpips`'s bundled `v0.1/vgg.pth` linear calibration weights, and refusing
implicit downloads, AlexNet, or synthetic substitutes.

| Site | `TORCH_HOME` path (contains `hub/checkpoints/vgg16-397923af.pth`) |
|---|---|
| `labcomputer` | `/mnt/extra-ssd/magna/world_simulator_baseline_20261215/environment/torch_home` (verified on disk) |
| `pbody` | `/mnt/data0/leonmkim/belt_perception_runs/world_simulator_baseline_20261215/environment/torch_home` |
| GRASP / PARCC | Staged alongside the site environment (Tasks 18, 19); pass `TORCH_HOME` or `--vgg-weights` |

## 4. Exhaustive List of Remaining Differences vs. Released Code and Paper

| Area | Released `scripts/train_vae.py` (ALOHA) | Paper Table 3 (Deform360) | Object-Only Adaptation (`baseline/`) |
|---|---|---|---|
| Input point cap & padding | `673,000` points, oversampled with replacement when shorter | `50,000` points | Up to `50,000` unpadded in-bounds object points (`sample_point_indices`) |
| Latent export point cap | All points (`n_points=None`) | Unspecified | Up to `50,000` unpadded in-bounds points, 1 clean export (`M=1`) by default |
| Occupancy classes & tactile | 3 classes (`scene`, `robot`, `object`) + tactile heads & loss | Object-only, tactile disabled | Scene occupancy alone (`scene_occ_{i}`); no robot/tactile heads or `class_masks` dilation |
| Extra voxel/Chamfer/gripper weights | Object `9x` and gripper `19x`/`20x` in voxel & Chamfer + gripper LPIPS crops | None stated | Omitted in voxel & Chamfer; retained `obj_alpha=9.0, obj_band_px=10` in `render_round_loss` |
| Background & depth carving | Learned `BackgroundGaussians` + `free_space_violators` carving + wrist cam holdout | Object-only | Omitted (`bg=None`, no carving, no wrist holdout) |
| Views per render step | All available non-held views | All surround views | Default all views; optional `--render-views-per-step 4` labeled speed adaptation |
| Encoder / decoder widths & head | Enc `(16,32,64)`, Dec `(128,64)`, `BigHead` hidden `1024`, 1 stage, `sh1=False` | Enc `(8,16,32,64)`, Dec `(320,160,80)`, hidden `64`, 2 stages, `sh1=True` | Exact released encoder + `BigHead`; Dec `(128,64)` (`64^3`) or diagnostic `(128,64,64)` (`128^3`) |
| Latent noise & depth weight | `U(0, 0.03)` training noise, depth weight `2.0` | Fixed `0.1` noise, depth weight `1.0` | Executable `U(0, 0.03)` training noise (`0` in val/export), depth weight `2.0` |
| Display post-processing | `gripper_hue_shift`, table cuts/feathering, `_isolated`, white composite, exposure gamma | None stated | Omitted from inference (`decode_object`); `_isolated` kept solely as development diagnostic |
| Checkpoint & monitoring | Rolling `latest.pth` with NumPy arrays (`weights_only=False`), epoch stdout only | Unspecified | `weights_only=True` checkpoints (`last_valid.pth`, `latest.pth`, `best.pth`, `model_<ep>.pth`), pre-step finite checks, full RNG resume, `curve.tsv` with `update_time_s` |

## 5. Schedule, Monitoring, Restart, and Inference Contracts

- **Color variants (`M >= 1`):** `ColorTransform` applies a deterministic,
  zero-preserving gain/saturation/gamma transform shared across both consistency
  subsamples and all color targets. In latent export, variant `0` is always
  unaugmented and variants `1..M-1` are temporally consistent across an episode.
- **Three-phase schedule:** Epochs `0..phase_a-1` (`phase_a=10`): voxel only;
  `phase_a..phase_a+phase_b-1` (`phase_b=10`): autoencoder frozen (`requires_grad=False`,
  `.eval()`), head & render active (`particle_weight=1.0`); `>= phase_a+phase_b`:
  joint training (`particle_weight=0.3`). Batch size `1`, AdamW (`lr=2e-4`,
  `min_lr=1e-5`, `weight_decay=1e-4`, 2-epoch warmup + cosine epoch scheduler,
  gradient clip `10.0`).
- **Pre-step finite checks, `last_valid.pth`, frame-pass sampling, subset TSV, and `curve.tsv` (Updates 6, 9, 10):**
  - `FramePassSampler` draws admitted frames without replacement across all
    training frames and reshuffles on wrap using a deterministic permutation
    seeded by `(seed, pass_index)`. Its state (`pass_index`, `cursor`) is stored
    in `rng_state["frame_sampler"]` (`weights_only=True` safe) so resumed runs
    continue the exact same frame order.
  - `--train-frames-tsv <path>` accepts a TSV (`recording_id`, `frame`)
    restricting both training and position statistics (`compute_norm_params`)
    strictly to listed absolute frames so frames outside the list are never
    read. Without it, all admitted frames of `--train-episodes` are used. The
    trainer writes `training_frames.tsv` and `norm_frames.tsv` and logs
    `recording_id`, `frame_index`, `pass_index`, and `pass_pos` per update in
    `curve.tsv`.
  - Every run allocates a monotonic `attempt_id` (`attempt_0001`, `attempt_0002`,
    ... recorded in `attempts.jsonl`, `curve.tsv`, `updates.jsonl`, and
    `metrics.jsonl`) so any replayed `global_step` after preemption between
    periodic saves is unambiguously marked.
  - At epoch end, `save_epoch_checkpoints` settles `val_loss < best_val_loss`
    **before** writing `last_valid.pth`, `latest.pth`, `best.pth`, and
    `model_<epoch>.pth` so resuming from `last_valid.pth` never loses the
    updated `best_val_loss` or overwrites a better `best.pth`.
  - Before every `optimizer.step()`, `check_step_finite` verifies finite loss,
    finite scalar components, finite parameter gradients, and finite clipped
    gradient norm. Non-finite steps never step the optimizer, never overwrite
    `last_valid.pth`, and stop fail-closed once `max_nonfinite_steps` (default `1`)
    is reached. Every update appends one row to `curve.tsv` including all loss
    terms, `grad_norm`, `loss_finite`, `grad_finite`, `stepped`, `empty_head`,
    `used_gt_seeds`, `sample_seed`, `consistency_seed`, `view_draw_seed`,
    `noise_std`, and `update_time_s`. Checkpoints store Python, PyTorch CPU/CUDA,
    NumPy `step_rng`, and `FramePassSampler` states as `weights_only=True`-compatible
    primitives so `--resume auto` continues deterministically from `last_valid.pth`.
- **Inference decode & counts (Update 7):** `decode_object` validates raw
  finiteness and positive scales before applying `scale.max() <= 0.02` m
  (inclusive) and `opacity > 0.003` (strict) once, converting signed color once
  via `(rgb.clamp(-1, 1) + 1) * 0.5`, and logging `raw_count`, `kept_count`,
  and `active_count` (`opacity >= 1/255`) separately.
- **Role gates & latent HDF5 schema (Section 4.7):** `EpisodeReader` rejects
  `development_reference` before array reads in training, normalization, and
  ordinary export. Only `export_latents.py --true-history` encodes
  `development_reference` into `true_history_diagnostic/` using frozen training
  statistics, and refuses evaluation files.

## 6. Opt-In Fast Data Loading (`--fast-loader`)

By default (`TrainConfig.fast_loader = False`), `train_codec.py` keeps the
unmodified synchronous loader (`ObjectEpisodeDataset.get_frame`) which reads
and decodes all available camera views on every update. Passing `--fast-loader`
enables an opt-in bit-identical data pipeline (`FastEpisodeLoader` and
`iter_epoch_prepared_steps`) with three complementary optimizations:

1. **Selected-view reading and decoding:** Reads `exposures/available` once on
   open, skips all image reads and PNG decodes in Phase A (while still logging
   the true `total_available_views`), and in Phases B/C evaluates the exact
   `view_draw_seed` draw before reading and decoding only the drawn views (e.g.,
   4 of 36 cameras, `9x` fewer PNG decodes). Validation continues to decode all
   available views in parallel across `--decode-workers` threads (default `4`).
2. **Bounded in-memory cache (`--cache-mb`, default `4096` MiB; `0` disables):**
   A single thread-safe `ByteBudgetLRU` (shared across training and validation
   loaders under separate namespaces) enforces a strict
   `current_bytes <= max_bytes` ceiling while caching compact in-bounds
   simulator-frame points (`xyz_model` float32 + `rgb_u8` uint8, skipping
   unused `points/camera` and `points/uv`) and compressed per-view raw
   PNG/depth payloads (`RawRenderViewPayload`). Measured across every frame of
   the six 36-camera Deform360 rope recordings (`episode_3`–`episode_9`, 764
   frames total, mean `127.3` frames), full-recording cache size averages
   **`1.25 GiB` (`1,284.7 MiB`)** (`1,046.9 MiB` points + `237.9 MiB`
   compressed PNGs; range `346.4`–`1,985.3 MiB`, max `1.94 GiB` for 175-frame
   `episode_3`), compared to `85.0 GiB` for uncompressed float32 views.
   When `--cache-mb` is smaller than one recording, LRU eviction holds the most
   recent frames/views within budget; if `--cache-mb` is smaller than a single
   frame's point cloud (`~5–11 MiB`), `ByteBudgetLRU.put` skips oversized point
   entries without error while still caching smaller PNG views (`~50–203 KiB`),
   and `--cache-mb 0` disables caching while keeping selected-view decode and
   prefetch active. Setting `--cache-mb 8192` holds all 6 recordings of S1
   (`7.53 GiB`), and `--cache-mb 32768` holds ~20 recordings of S3 (`~25.1 GiB`)
   so network storage (such as GRASP NFS) is read at most once per frame.
3. **Deterministic background prefetching and thread safety (`--prefetch-steps`,
   default `2`; `0` disables):** Advances `FramePassSampler` and `step_rng`
   strictly within the current epoch on the main thread, snapshots each step's
   exact post-step RNG and sampler state into `StepSpec`, and runs point
   subsampling, color transform, normalization, and parallel PNG decoding on a
   background worker while the GPU executes the current update. Mid-epoch and
   epoch-end checkpoints save the exact post-step RNG and sampler snapshot so a
   killed run (`SIGKILL`) resumed via `--resume auto` (with `--fast-loader`
   either ON or OFF) produces the exact same next draws as an uninterrupted
   baseline run. Both `transform_points_rigid` and `validate_rigid_transform`
   use explicit float64 arithmetic with zero BLAS/LAPACK calls (avoiding
   non-reentrant OpenBLAS thread-buffer corruption), and a process-wide
   `_HDF5_IO_LOCK` serializes all `h5py` calls across threads and readers.

**Equivalence, measured throughput, and projected sprint times (RTX 4090, 4 render views/step):**
Single-threaded OFF batches match cleared `main` (`1c61640`) bit-for-bit across
200 updates on `first_clip.h5` and 200 updates across all 6 full recordings;
ON matches OFF bit-for-bit across 3 independent repeats (200 batches each on
`first_clip.h5` and 6 full recordings, plus 20-update GPU runs where all draws
and inputs are bit-identical and loss diffs stay within intrinsic CUDA atomic
jitter). Every parallel-path component passes 600 concurrent calls across 8
threads with 0 mismatches. On `episode_3/episode.h5`, mean update time drops
from `0.932 s` -> `0.146 s` in Phase A (`6.4x`), `1.117 s` -> `0.424 s` in
Phase B (`2.6x`), and `1.298 s` -> `0.504 s` in Phase C (`2.6x`), reducing
main-thread data wait from `~770–860 ms/update` to `1.4–8.5 ms/update`.
Projected wall-clock times (local NVMe baseline vs cached `--fast-loader`):
- **S1 (6 recordings, 6,000 updates; `7.53 GiB` full cache):** `1.94 h` -> `0.67 h` (`2.91x`)
- **S3 (20 recordings, 12,000 updates; `~25.1 GiB` full cache):** `3.87 h` -> `1.34 h` (`2.88x`)
- **S17 (50,000 updates, 10/10/80 ep split; `~25.1 GiB` full cache):** `17.26 h` -> `6.42 h` (`2.69x`)

## 7. Large-Scale Pretraining, Per-Interaction Adaptation (`--init-from`), and Workspace Rebinding

To support 1,500-recording pretraining and per-interaction fine-tuning without changing any default behavior:

1. **Lazy bounded reader pool (`--max-open-readers`, default `64`):**
   - `ObjectEpisodeDataset` validates every episode's role, workspace, and frame index during initialization, keeps only compact per-episode metadata (`recording_id`, `uuid`, `frame_indices`), and immediately closes each HDF5 file (`0` open handles after `__init__`).
   - Reads in `get_frame`, `compute_norm_params`, and `FastEpisodeLoader` lease `EpisodeReader` handles from a thread-safe LRU pool (`BoundedEpisodeReaderPool`) capped at `--max-open-readers` (`64` by default), keeping resident memory and open file descriptors bounded independent of corpus size (`1,500+` recordings) while producing bit-identical draws and position statistics.
   - `--train-episodes-file`, `--val-episodes-file` (in `train_codec.py`), and `--episodes-file` (in `export_latents.py`) accept newline-delimited lists or TSVs with a `path` column so thousands of paths need not be passed on one shell command line.
2. **Adaptation initialization (`--init-from`), phase plans, and per-component learning rates:**
   - `--init-from <parent.pth>` loads parent `model_state_dict`, `seed_head_state_dict`, and parent `pos_mean`/`pos_std` using restricted `weights_only=True` loading, writes the parent statistics to `out_dir/norm_params.npz` (never recomputed from the single adaptation clip), and starts a fresh `AdamW` optimizer, fresh `LambdaLR` schedule, and fresh `FramePassSampler` at epoch `0`, update `0`.
   - `--phase-plan` selects the adaptation schedule while leaving `default` unchanged:
     - `default`: existing three-phase schedule (`phase_a_voxel` -> `phase_b_frozen_vae` -> `phase_c_joint`).
     - `joint_only`: joint objective (`particle_weight=0.3`) from epoch `0` with all codec and head parameters trainable.
     - `frozen_encoder`: joint objective (`particle_weight=0.3`) from epoch `0` with `codec.vae.encoder` (parameters and running buffers via `.eval()`) frozen and only `conv_decoder`, `decoder`, and `head` trained.
   - Optional `--encoder-lr`, `--decoder-lr`, and `--head-lr` set per-component learning rates (for example `--lr 5e-5 --min-lr 5e-5 --warmup 0 --encoder-lr 1e-5` for Recipe B); when omitted, the existing single parameter group is unchanged.
   - `--resume` retains its exact continuation meaning (continuing the same run from saved optimizer, scheduler, RNG, and sampler state) and binds strictly to the actual input files: every checkpoint stores `dataset_identity` containing both the frame list digest and the per-file SHA-256 digest and byte-size list (`input_files`). Manifest digests (from `--train-episodes-file` TSV or direct `train_loop(..., train_manifest_digests=..., train_manifest_sizes=...)` callers such as the GRASP worker) are matched strictly by resolved full path (never basename); unlisted paths are hashed directly. Every manifest-matched file checks byte size when provided, a deterministic sample of up to 8 files is verified against real SHA-256 on every run, and on `--resume` of fine-tuning/small runs (`<= 32` files) every file's real SHA-256 is verified. Any differing file (even with identical recording and frame labels) is refused with an error naming the first differing file and pointing to `--init-from`. Combining `--init-from` with `--resume auto` resumes if `out_dir/checkpoints/last_valid.pth` already exists and initializes from `--init-from` otherwise; combining `--init-from` with an explicit `--resume` path is refused.
3. **Cross-workspace rebinding (`rebind_codec_workspace` and `--rebind-workspace`):**
   - `rebind_codec_workspace(codec, workspace_min_m, workspace_max_m)` in `baseline/codec.py` updates `codec.cfg`, `vae.bounds_min_world`, `vae.bounds_max_world`, `vae.spacing_fine`, `vae.encoder.{bounds_min,bounds_max,voxel_sizes}`, and `vae.voxel_grid.{bounds_min,bounds_max,spacing,centers,centers_flat}` in place after weight loading while preserving parent `pos_mean` and `pos_std`.
   - `load_object_codec_checkpoint(..., workspace_min_m=..., workspace_max_m=...)` applies `rebind_codec_workspace` immediately after `load_state_dict`.
   - `export_latents.py` refuses episodes whose workspace differs from the loaded codec by default (`EpisodeAccessError`), and accepts them only when explicitly requested via `--rebind-workspace` (Python `rebind_workspace=True`, optionally with `--workspace-min`/`--workspace-max`), recording `workspace_rebound=True` and the parent workspace bounds in HDF5 attributes while keeping parent `pos_mean`/`pos_std`.
   - `train_codec.py --init-from` likewise refuses a workspace mismatch unless `--rebind-workspace` is explicitly passed.

## 8. Missing/Partial Object Mask Support (`baseline/view_support.py`) and Object Visibility Monitoring

To prevent thin objects with missing or partial per-camera masks from collapsing to transparent Gaussians during rendering supervision while keeping `models/gsplat_render_loss.py` and `baseline/episode.py` untouched:

- **Per-frame, per-camera support (computed at reading time from same-frame data only):**
  - `object_inside`: fraction of the same-frame fused in-bounds point cloud projecting inside the camera crop (`z > 0.02` m; all points project regardless of self-occlusion depth).
  - `mask_coverage`: fraction of unoccluded projected cloud points lying on `object_mask` dilated by `--support-coverage-dilate-px` (default `5` px). When `ignore_mask` is present (e.g. lab robot occlusion), occluded points are excluded from the denominator so robot occlusion does not falsely penalize valid object masks.
  - `unknown` pixel mask: `close(dilate(project(xyz_model))) & ~object_mask | (~view.valid_mask)` using `--support-unknown-dilate-px` (default `4` px) and `--support-unknown-close-px` (default `4` px). Morphological closing fills surface pinholes between projected points while preserving true background interiors of loops/coils.
- **Named adopted remedy (`--supervision-recipe remedy_g`) and options (`--view-support-rule`, `--support-mode`, `--render-area-balance`):**
  - Default (`--supervision-recipe default`, `--view-support-rule none`, `--support-mode legacy`, `--render-obj-band-px 10`, `--render-obj-alpha 9.0`, area balance off): bit-identical to `main`.
  - **`--supervision-recipe remedy_g`** (committee Variant G, Dec 16, 2026): sets `--support-mode carbon`, `--view-support-rule both`, `--render-obj-band-px 0` (rim weight `1`), `--render-obj-alpha 9.0` (object pixel weight `10`), area-balanced weighting off, and fixed-frame visibility monitoring active by default (`--monitor-every-updates 250`). Passing contradictory explicit flags alongside `--supervision-recipe remedy_g` is refused.
  - `--support-mode carbon` uses 5 mm 3D cell binning (keeping cells with `>= 5` points in their 15 mm 3×3×3 neighborhood, `z > 0.05` m), `>= 16` hit pixels / `5%` coverage on `5×5`-dilated object mask for usable views, `7×7`-dilated projection minus object mask plus file exclusion mask for unknown pixels, and coupled permutation view draws. Works identically on both legacy stored-point episodes and compact `reconstruct_v1` / `tight_crop_v1` episodes across slow and fast loaders (including deeper memory-bounded prefetch).
  - `--render-area-balance` remains an opt-in diagnostic option (off by default, disallowed under `remedy_g`).
  - `views` (Rule A): excludes views with object projection but insufficient mask coverage without repeating views; truly empty views stay usable; zero-usable frames train geometric terms only and record `n_usable_views=0`, `render_skipped_no_usable_views=True`.
  - `pixels` (Rule B): excludes `unknown` pixels from every image loss term via `render_round_loss_with_support` (wrapping unmodified `models/gsplat_render_loss.py`) and `pool_valid_depth`:
    - Color L1 uses `band_outside_valid=False` so excluded pixels have zero weight even inside any dilated foreground band.
    - Windowed terms (11×11 SSIM and VGG16 LPIPS) replace excluded pixels in each image with its own detached smooth pull-push continuation (`inpaint_unknown_detached(rendered, valid)` for `rendered`, `inpaint_unknown_detached(target, valid)` for `target`), avoiding artificial boundary edges on either image even when render and target disagree near a mask cut while guaranteeing **identically zero gradient** on opacity and RGB from any excluded pixel.
    - Background pixels outside both the projected cloud and exclusions remain supervised as black.
  - `both`: applies Rule A and Rule B together.
- **Corrupted-cloud quarantine (`baseline/quarantine.py`):**
  - `python -m baseline.quarantine --manifest <inputs.tsv> --out <quarantined.tsv> [--clean-manifest-out <clean_inputs.tsv>]` (and Python helpers `evaluate_recording_quarantine`, `scan_manifest_quarantine`, `write_quarantined_tsv`, `write_clean_manifest_tsv`) evaluates 5 evenly spaced admitted frames per recording on both stored-point and `reconstruct_v1` / `tight_crop_v1` files.
  - Flags recordings with `median(proj_outside_mask_ign) > 0.60` (outside `dilate_{5×5}(O_v | I_v)`) AND `median(in_bounds_frac) < 0.70`. Only `development_train` recordings are quarantined/excluded (`status=quarantined`); benchmark/evaluation roles are never excluded (`status=flagged_non_train`).
- **Fixed-frame object visibility monitoring (`ObjectVisibilityMonitor`):**
  - On by default with `remedy_g` (and every run with `--monitor-every-updates >= 0`, default `250`, `0` = validation only) on fixed per-recording/per-object frames under `torch.no_grad()` and `torch.random.fork_rng()` (never disturbing training mode or RNG).
  - Logs per-object and per-recording `raw_particles`, `kept_particles`, `visible_fraction`, `median_opacity`, `max_opacity`, `voxel_iou`, `supported_overlap`, and `supported_coverage` to `out_dir/visibility_monitor.jsonl`, and prints a `WARNING` line whenever an object with intact geometry (`voxel_iou >= 0.20`) has fewer than 10% of its particles visible or rendered `supported_overlap` / `supported_coverage` below 10% during rendering phases.
  - `--check-only` forwards the active `ViewSupportConfig` and `render_area_balance` (including `--supervision-recipe remedy_g`) to `run_frozen_gradient_check` so diagnostic gradient checks exercise view filtering and unknown-pixel masking identically to training.
