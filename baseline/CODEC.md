# Object-Only Autoencoder and Latent Export

This document describes the object-only hybrid particle-voxel autoencoder,
training objective, and latent exporter in `baseline/`. It explicitly
distinguishes the released executable code (`e17a08a20`), the unpublished
Deform360 description in the paper (Table 3 and Appendix B of
`iclr2027_conference.tex`), and our object-only adaptation.

## 1. Builder and Spatial Hierarchy

The released repository does not include a Deform360 autoencoder builder or
checkpoint. Our adaptation uses the released executable builder (`models/build.py`
and `models/particle_vae.py`) as the primary two-level model and supports a
separate three-level diagnostic decoder to test finer spatial resolution on the
same `32 x 32 x 32` latent bottleneck. Neither claims to reproduce the
unpublished paper Table 3 widths or two-stage refinement head.

| Component | Released executable (`make_vae` / `train_vae.py`) | Paper Deform360 description (Table 3) | Object-only adaptation (`baseline/codec.py`) |
|---|---|---|---|
| Bottleneck latent grid `(X, Y, Z)` | Task-dependent (e.g., `64x32x64` cloth) | `32 x 32 x 32` | `32 x 32 x 32` (default) |
| Workspace extent `(X, Y, Z)` | Task-dependent (`tasks.py`) | `0.515 x 0.525 x 0.380` m | Supplied by episode/settings; Deform360 `BOUNDS`: `[-0.025, 0.490] x [-0.415, 0.110] x [-0.100, 0.280]` m |
| Input features | 6 (`xyz` normalized + signed RGB) | 6 (`xyz` + RGB) | 6 (`xyz` normalized + signed RGB; zero RGB channels when geometry-only) |
| Sparse encoder channels | `(16, 32, 64)`, residual + feat skip + RGB branch | `(8, 16, 32, 64)` | `(16, 32, 64)` (exact `make_vae` encoder) |
| Latent channels and normalization | `8`, four-plus-four L2 normalization (`latent_split=4`) | `8`, no KL regularization | `8`, four-plus-four L2 normalization (`normalize_latent`) |
| Decoder channels | `(128, 64)` (2 levels, `up_scales=[1, 2]`, `finest=1`) | `(320, 160, 80)` (3 levels) | Primary: `(128, 64)` (`64^3`, `finest=1`); Diagnostic: `(128, 64, 64)` (`128^3`, `finest=2`) |
| Deform360 finest cell edges `(X, Y, Z)` | N/A | `4.02 x 4.10 x 2.97` mm (`128^3`) | Two-level (`64^3`): `8.05 x 8.20 x 5.94` mm; Three-level (`128^3`): `4.02 x 4.10 x 2.97` mm |
| Gaussian head | `BigHeadRoundShim(64, K=16, hidden=1024, shape="aniso")` | Hidden `64`, 2 refinement stages, degree-1 spherical harmonics | `BigHeadRoundShim(64, K=16, hidden=1024, shape="aniso")`, direct RGB only (`sh1=False`), single refinement |

### Important upstream aliasing note

`_ParticleDecoder` in `models/particle_vae.py` defines `FINEST_ALIAS = 2` and
copies level-1 keys (`scene_occ_1`, `rgb_1`, ...) to `*_2` when `finest == 1`.
Presence of `scene_occ_2` in the two-level model does **not** establish a third
decoder level. `ObjectCodec` verifies true spatial hierarchy through
`vae.grid_shapes` and `vae.decoder.finest` (`1` for two-level `64^3`, `2` for
three-level `128^3`).

`BigHeadRoundShim.forward` returns `(r, r)` (the same dictionary twice). Our
trainer and decoder treat this as a single refinement stage and evaluate
particle and rendering losses once.

## 2. Coordinates, Input Sampling, and Normalization

- **Single frame transform:** `baseline/episode.py` reads `wsim_episode_v1`
  files using `h5py` directly and maps native world points and cameras into
  simulator coordinates once using `model_T_world` (`xyz_model = xyz_world @ R^T + t`,
  `camera_T_model = camera_T_world @ inv(model_T_world)`). Spatial tensors use
  `(z, y, x)` indexing; metric vectors use `(x, y, z)`.
- **Out-of-bounds accounting:** Points outside `[workspace_min_m, workspace_max_m]`
  are counted per frame before voxelization and filtered before sampling so they
  do not clamp onto boundary voxels. Complete clouds remain accessible on
  `FramePointCloud`.
- **Point sampling:** Training and export sample at most `50,000` in-bounds
  points without replacement (preserving all points when fewer than `50,000`
  exist). Consistency regularization draws a fresh permutation of half that
  sampled count (at most `25,000` points), matching `scripts/train_vae.py`.
  Sampling seeds are recorded.
- **Position normalization:** `xyz_norm = (xyz_model - pos_mean) / pos_std`
  using training-only simulator-frame statistics (`pos_std = std + 1e-6`).
  `model.encode(xyz_norm, rgb_signed, pos_mean=pos_mean, pos_std=pos_std)`
  recovers metric positions inside the encoder so voxelization occurs at true
  metric coordinates.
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

## 3. Supervision Targets and Loss Terms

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
   - Mean squared error between the normalized latent means of the primary
     sample (`<= 50,000` points) and the half-sized consistency sample
     (`<= 25,000` points) restricted to occupied bottleneck cells from
     `encoder._compute_bottleneck_occ_mask`, with whole-grid `F.mse_loss`
     fallback when the bottleneck mask is empty.
3. **Local particle Chamfer (`local_chamfer_loss`, single refinement):**
   - Evaluated once on valid `3 x 3 x 3` finest-voxel neighborhoods with the
     released forward and backward unsquared Euclidean distances (`bwd_weight=1.0`)
     and nearest-assignment color L1 error at weight `0.1` (`0.0` when
     geometry-only). This training objective is distinct from the benchmark
     one-way L1 coordinate distance.
   - Weighted by `1.0` in Phase B (frozen autoencoder) and `0.3` in Phase C
     (joint training).
4. **Antialiased rendering and depth (`render_round_loss`, `render_depth_loss`):**
   - Uses all valid calibrated views for each frame with fixed workspace crops
     `images/crop_xyxy` and shifted intrinsics (`K_crop[0,2] = K[0,2] - x0`,
     `K_crop[1,2] = K[1,2] - y0`), black object-only background (`bg=None`),
     and `gsplat` `rasterize_mode="antialiased"` with `0.05 m` / `10.0 m`
     near/far planes.
   - Qualified full-resolution exclusion masks (`images/ignore_png`) are sliced
     to the crop; the object mask takes precedence over exclusions so visible
     object pixels and visible empty space remain supervised while occluded
     non-object pixels are masked out.
   - Signed head colors `r["rgb"]` in `[-1, 1]` are passed directly to
     `render_round_loss` and `render_depth_loss`, which convert to `[0, 1]`
     internally once.
   - Rendering objective:
     `4.0 * (L_RGB + 0.5 * L_SSIM + 1.0 * L_LPIPS) + 2.0 * L_depth`
     where `L_RGB` is masked L1 error, `L_SSIM = (1 - SSIM) / 2`, `L_depth`
     uses `gt_minpool=1` and `min_alpha=0.05` on valid positive depth inside
     visible pixels (decoded from 16-bit millimeter `images/depth_png` with
     `depth_unit_m=0.001` per Contract Update 1, or legacy float32
     `images/depth_m`), and `L_LPIPS` uses VGG perceptual similarity (distinct from
     the AlexNet benchmark metric). Note that the paper prints depth weight `1`;
     we follow the executable weight `2` from `scripts/train_vae.py`.
   - **Perceptual weights policy:** `load_local_vgg_lpips` requires verified
     local `vgg16-397923af.pth` weights and never performs an implicit download.
     When local VGG16 weights are unavailable (as during preparation on
     `labcomputer`), tests and diagnostic wiring checks use the explicitly
     labeled `SyntheticPerceptualLoss` (`synthetic_perceptual_wiring_only`),
     leaving numerical VGG LPIPS verification open until weights are staged.

### Explicitly omitted upstream terms

The object-only adaptation omits every robot-scene and full-room component from
`scripts/train_vae.py` and `models/world_model.py`:
- Tactile heads (`extend_occ_heads`, `TactileParticleHead`, `tactile_loss`).
- Robot-class voxel labels (`tac_occ`, `signal`, `masked_robot_bce`, `class_masks`).
- Scanned room / background Gaussian bank (`BackgroundGaussians`, `ScanBackground`).
- Wrist camera holdout schedule (`--wrist-start`).
- Object-class (`obj_alpha=9`) and gripper (`19x` / `20x` / gripper crop LPIPS)
  extra loss weightings.
- Full-scene depth free-space carving (`free_space_violators`).
- Display-only post-processing (`gripper_hue_shift`, table height/edge/feather
  cuts, white display compositing, exposure gamma).
- Detached-blob `_isolated` display filtering is **not** applied in normal
  inference; it is available only as a labeled development diagnostic
  (`include_isolated_diag=True`).

## 4. Color Variants, Noise, and Training Schedule

- **Color variants (`M >= 1`):** `ColorTransform` applies a deterministic,
  zero-preserving per-channel gain, saturation, and gamma perturbation (so
  black empty space stays `(0, 0, 0)`). When enabled during training, the exact
  same transform instance is applied to both consistency point subsamples and
  to all color targets (voxel RGB, Chamfer RGB, and render RGB). In latent
  export, variant `0` is always unaugmented (`ColorTransform.identity()`) and
  variants `1 .. M-1` are temporally consistent across all frames of an episode
  so `SegmentDataset` draws coherent sequences.
- **Latent noise:** During training only, Gaussian noise with standard
  deviation sampled uniformly from `[0.0, 0.03]` (executable `train_vae.py`
  value, versus `0.1` in paper Table 3) is added to the normalized latent mean.
  Validation and latent export apply zero noise.
- **Three-phase schedule and optimization:**
  - Epochs `0..9` (`phase_a=10`): Voxel autoencoder only (`seed_active=False`,
    `vae_frozen=False`, `particle_weight=0.0`).
  - Epochs `10..19` (`phase_b=10`): Autoencoder frozen (`vae.requires_grad_(False)`
    and `vae.eval()`), Gaussian head and render losses active
    (`seed_active=True`, `particle_weight=1.0`).
  - Epochs `>= 20` (`phase_c_joint`): Joint training (`vae_frozen=False`,
    `seed_active=True`, `particle_weight=0.3`).
  - Optimizer: batch size `1`, AdamW (`lr=2e-4`, `min_lr=1e-5`,
    `weight_decay=1e-4`, 2-epoch warmup + cosine schedule, gradient clip `10.0`).
  - Reference budget: `500` epochs x `500` updates (`250,000` updates, from
    `scripts/train_vae.py`; actual Deform360 budget is unpublished).
  - **Resumable checkpoints and timing:** `train_codec.py` saves atomic
    `weights_only=True`-compatible checkpoints (`latest.pth`, `best.pth`,
    `model_<epoch>.pth`, plus mid-epoch checkpoints every
    `--checkpoint-every-updates`) storing model, head, optimizer, scheduler,
    epoch/step counters, and RNG states, and logs wall-clock seconds per update
    to `updates.jsonl` and `metrics.jsonl` for preemptible cluster queues.

## 5. Inference Decode, Role Gates, and Latent Format

- **Inference decode (`decode_object`):** Converts `r["rgb"]` once via
  `(r["rgb"].clamp(-1, 1) + 1) * 0.5` for both direct rasterization and
  prediction storage (`gaussians/rgb`). Before filtering, checks that all raw
  tensors are finite and scales are strictly positive. Applies the common
  `WorldModel.decode` cutoffs once: `scale.max(dim=1) <= 0.02` m (inclusive)
  and `opacity > 0.003` (strict). Records `raw_count` and `kept_count`.
  `decode_raw` remains available for raw inspection.
- **Role and boundary gates:** `EpisodeReader` checks `role`, `observation_stop`,
  and `split_frame` from root attributes before reading any frame, point, or
  image dataset. `development_reference` is rejected in `train_codec.py`,
  normalization fitting, and ordinary `export_latents.py`. Only
  `export_latents.py --true-history` may encode `development_reference` using
  existing frozen training statistics into an isolated `true_history_diagnostic/`
  folder, and `--true-history` refuses evaluation files.
- **Exported latent HDF5 schema (Section 4.7):** `z` (`float16 [T, M, 8, 32, 32, 32]`),
  `obj_occ` (`uint8 [T, 32, 32, 32]`), `raw_frame` (`int64 [T]`), `gripper`
  (`float32 [T, A, 5, 3]` at `raw_frame`), optional `full_gripper`, plus
  `uuid`, `pose_kind`, `role`, `source`, workspace bounds, frozen normalization
  statistics, and out-of-bounds point counts.
