"""Object-only autoencoder trainer, resumable checkpointing, and frozen diagnostic checks.

Follows the executable recipe in ``scripts/train_vae.py`` adapted to object-only
``wsim_episode_v1`` files:
- Scene occupancy alone (no robot-class, tactile, scan background, wrist holdout,
  gripper weighting, or full-scene free-space carving).
- Three-phase schedule: 10 voxel epochs, 10 frozen-VAE epochs with particle
  weight 1.0, then joint training with particle weight 0.3.
- Render objective: ``4 * (L_RGB + 0.5 * L_SSIM + L_LPIPS) + 2 * L_depth``.
- Local-only perceptual weights (never implicitly downloads weights).
- Atomic resumable checkpoints and per-update wall-clock timing for preemptible
  cluster queues.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import lpips
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from baseline.codec import (
    DEFAULT_GRID,
    DEFAULT_MAX_CONSISTENCY_POINTS,
    DEFAULT_MAX_POINTS,
    DEFAULT_MAX_SEEDS,
    CodecConfig,
    ColorTransform,
    ObjectCodec,
    build_object_codec,
    rgb_u8_to_signed,
    sample_consistency_indices,
    sample_point_indices,
)
from baseline.episode import (
    TRAINING_ROLES,
    EpisodeAccessError,
    EpisodeReader,
    FramePointCloud,
    RenderView,
    WorkspaceBounds,
)
from models.gsplat_render_loss import render_depth_loss, render_round_loss
from models.losses import (
    compute_occupancy_loss,
    compute_occupancy_targets,
    compute_rgb_target,
)
from models.seed_upsample import local_chamfer_loss

VGG16_CHECKPOINT_FILENAME = "vgg16-397923af.pth"

DEFAULT_PHASE_A = 10
DEFAULT_PHASE_B = 10
DEFAULT_N_EPOCHS = 500
DEFAULT_ITERS = 500
DEFAULT_LR = 2e-4
DEFAULT_MIN_LR = 1e-5
DEFAULT_WEIGHT_DECAY = 1e-4
DEFAULT_WARMUP = 2
DEFAULT_GRAD_CLIP = 10.0
DEFAULT_LATENT_NOISE_MAX = 0.03
DEFAULT_CONSISTENCY_WEIGHT = 100.0
DEFAULT_CHAMFER_RGB_WEIGHT = 0.1
DEFAULT_RENDER_RGB_WEIGHT = 4.0
DEFAULT_RENDER_SSIM_WEIGHT = 0.5
DEFAULT_RENDER_LPIPS_WEIGHT = 1.0
DEFAULT_RENDER_DEPTH_WEIGHT = 2.0


@dataclass(frozen=True)
class PhaseState:
    """Resolved schedule flags for a training epoch."""

    epoch: int
    name: str
    seed_active: bool
    vae_frozen: bool
    particle_weight: float


def phase_schedule(
    epoch: int,
    *,
    phase_a: int = DEFAULT_PHASE_A,
    phase_b: int = DEFAULT_PHASE_B,
) -> PhaseState:
    """Resolve the three-stage training schedule and freeze flags for ``epoch``."""
    ep = int(epoch)
    if ep < 0:
        raise ValueError(f"epoch must be >= 0, got {ep}")
    if ep < phase_a:
        return PhaseState(
            epoch=ep,
            name="phase_a_voxel",
            seed_active=False,
            vae_frozen=False,
            particle_weight=0.0,
        )
    if ep < phase_a + phase_b:
        return PhaseState(
            epoch=ep,
            name="phase_b_frozen_vae",
            seed_active=True,
            vae_frozen=True,
            particle_weight=1.0,
        )
    return PhaseState(
        epoch=ep,
        name="phase_c_joint",
        seed_active=True,
        vae_frozen=False,
        particle_weight=0.3,
    )


def apply_phase_freeze(codec: ObjectCodec, phase: PhaseState, *, train: bool = True) -> None:
    """Apply exact ``requires_grad`` and ``train/eval`` flags for ``phase``."""
    codec.vae.requires_grad_(not phase.vae_frozen)
    codec.head.requires_grad_(phase.seed_active)
    if phase.vae_frozen or not train:
        codec.vae.eval()
    else:
        codec.vae.train()
    if train and phase.seed_active:
        codec.head.train()
    else:
        codec.head.eval()


def lr_multiplier(
    epoch: int,
    *,
    lr: float = DEFAULT_LR,
    min_lr: float = DEFAULT_MIN_LR,
    warmup: int = DEFAULT_WARMUP,
    n_epochs: int = DEFAULT_N_EPOCHS,
) -> float:
    """Warmup + cosine decay multiplier matching ``scripts/train_vae.py``."""
    if epoch < warmup:
        return float(epoch + 1) / float(max(1, warmup))
    cos = 0.5 * (1.0 + np.cos(np.pi * min(1.0, float(epoch - warmup) / float(max(1, n_epochs - warmup)))))
    return float((min_lr + (lr - min_lr) * cos) / lr)


class SyntheticPerceptualLoss(nn.Module):
    """Labeled synthetic perceptual loss used ONLY when local VGG16 weights are unavailable.

    Matches the ``lpips.LPIPS`` input/output contract (inputs in ``[-1, 1]`` of
    shape ``[B, 3, H, W]``, output ``[B, 1, 1, 1]``) so render-loss wiring and
    gradient flow can be tested without any implicit weight download.
    """

    is_synthetic: bool = True
    label: str = "synthetic_perceptual_wiring_only"

    def forward(self, img0: torch.Tensor, img1: torch.Tensor) -> torch.Tensor:
        diff = (img0.float() - img1.float()).abs()
        return diff.mean(dim=(1, 2, 3), keepdim=True)


def find_local_vgg16_weights(explicit_path: str | Path | None = None) -> Path | None:
    """Locate a verified local torchvision VGG16 weights file without downloading."""
    candidates: list[Path] = []
    if explicit_path is not None:
        candidates.append(Path(explicit_path))
    torch_home = os.environ.get("TORCH_HOME")
    if torch_home:
        candidates.append(Path(torch_home) / "hub" / "checkpoints" / VGG16_CHECKPOINT_FILENAME)
    candidates.append(Path(torch.hub.get_dir()) / "checkpoints" / VGG16_CHECKPOINT_FILENAME)
    candidates.append(Path.home() / ".cache" / "torch" / "hub" / "checkpoints" / VGG16_CHECKPOINT_FILENAME)
    for p in candidates:
        if p.is_file():
            return p
    return None


def load_local_vgg_lpips(
    device: str | torch.device = "cuda",
    *,
    vgg_weights_path: str | Path | None = None,
) -> nn.Module:
    """Load VGG LPIPS strictly from verified local weights (never downloads)."""
    weights_file = find_local_vgg16_weights(vgg_weights_path)
    if weights_file is None:
        raise FileNotFoundError(
            f"Verified local VGG16 backbone weights ({VGG16_CHECKPOINT_FILENAME}) were not found; "
            "implicit downloads are forbidden. Supply --vgg-weights or use synthetic wiring check."
        )
    # pnet_rand=True prevents torchvision from calling download_url_to_file;
    # pretrained=True loads lpips's local bundled v0.1/vgg.pth linear calibration weights.
    fn = lpips.LPIPS(net="vgg", pretrained=True, pnet_rand=True, verbose=False)
    state = torch.load(weights_file, map_location="cpu", weights_only=True)
    # Map torchvision VGG16 features.* keys into lpips's slice1..slice5 modules.
    slice_ranges = [
        (fn.net.slice1, 0, 4),
        (fn.net.slice2, 4, 9),
        (fn.net.slice3, 9, 16),
        (fn.net.slice4, 16, 23),
        (fn.net.slice5, 23, 30),
    ]
    for sl, start, end in slice_ranges:
        for idx in range(start, end):
            mod = sl._modules.get(str(idx))
            if mod is None:
                continue
            w_key = f"features.{idx}.weight"
            b_key = f"features.{idx}.bias"
            if w_key in state:
                mod.weight.data.copy_(state[w_key])
            if b_key in state:
                mod.bias.data.copy_(state[b_key])
    fn = fn.to(device).eval()
    fn.requires_grad_(False)
    fn.to(memory_format=torch.channels_last)
    fn.is_synthetic = False
    fn.label = f"local_vgg_lpips:{weights_file}"
    return fn


def resolve_lpips(
    device: str | torch.device,
    *,
    vgg_weights_path: str | Path | None = None,
    allow_synthetic: bool = False,
) -> tuple[nn.Module, str]:
    """Return ``(lpips_module, label)`` using verified local VGG weights or explicit synthetic fallback."""
    try:
        fn = load_local_vgg_lpips(device, vgg_weights_path=vgg_weights_path)
        return fn, str(fn.label)
    except FileNotFoundError:
        if not allow_synthetic:
            raise
        fn = SyntheticPerceptualLoss().to(device).eval()
        fn.requires_grad_(False)
        return fn, fn.label


class ObjectEpisodeDataset:
    """Training/validation collection of ``wsim_episode_v1`` episodes.

    Rejects ``development_reference`` and ``forecast_seed`` before any array read.
    """

    def __init__(
        self,
        episode_paths: Sequence[str | Path],
        *,
        workspace: WorkspaceBounds | None = None,
        allowed_roles: Sequence[str] = tuple(sorted(TRAINING_ROLES)),
        context: str = "ObjectEpisodeDataset",
    ) -> None:
        if not episode_paths:
            raise ValueError(f"{context}: episode_paths must be non-empty.")
        self.paths = [Path(p) for p in episode_paths]
        self.readers: list[EpisodeReader] = []
        self.index: list[tuple[int, int]] = []
        try:
            for ei, p in enumerate(self.paths):
                r = EpisodeReader(
                    p,
                    allowed_roles=allowed_roles,
                    true_history=False,
                    workspace=workspace,
                    context=context,
                )
                if workspace is None:
                    workspace = r.workspace
                self.readers.append(r)
                for slot in range(len(r)):
                    self.index.append((ei, slot))
        except Exception:
            self.close()
            raise
        assert workspace is not None
        self.workspace = workspace

    def close(self) -> None:
        for r in self.readers:
            r.close()
        self.readers.clear()

    def __enter__(self) -> "ObjectEpisodeDataset":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def __len__(self) -> int:
        return len(self.index)

    def get_frame(self, i: int) -> tuple[FramePointCloud, list[RenderView], EpisodeReader]:
        ei, slot = self.index[int(i)]
        reader = self.readers[ei]
        pts = reader.read_frame_points(slot)
        views = reader.read_frame_render_views(slot)
        return pts, views, reader

    def compute_norm_params(
        self,
        *,
        n_sample: int = 200,
        max_pts_per_frame: int = 4000,
        seed: int = 0,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute simulator-frame ``(pos_mean, pos_std)`` from training observations only."""
        if len(self.index) == 0:
            raise ValueError("Cannot compute normalization statistics from an empty dataset.")
        rng = np.random.default_rng(int(seed))
        k = min(int(n_sample), len(self.index))
        chosen = rng.choice(len(self.index), size=k, replace=False)
        acc: list[np.ndarray] = []
        for idx in chosen:
            ei, slot = self.index[int(idx)]
            pts = self.readers[ei].read_frame_points(slot).xyz_model_in_bounds
            if len(pts) == 0:
                continue
            if len(pts) > max_pts_per_frame:
                sel = rng.choice(len(pts), size=max_pts_per_frame, replace=False)
                pts = pts[sel]
            acc.append(pts)
        if not acc:
            raise ValueError("No in-bounds points found across sampled training frames for normalization.")
        merged = np.concatenate(acc, axis=0)
        mean = merged.mean(axis=0).astype(np.float32)
        std = (merged.std(axis=0) + 1e-6).astype(np.float32)
        return mean, std


def compute_norm_params_from_paths(
    episode_paths: Sequence[str | Path],
    *,
    workspace: WorkspaceBounds | None = None,
    n_sample: int = 200,
    max_pts_per_frame: int = 4000,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Convenience entry point enforcing ``TRAINING_ROLES`` before computing normalization."""
    with ObjectEpisodeDataset(
        episode_paths,
        workspace=workspace,
        allowed_roles=tuple(sorted(TRAINING_ROLES)),
        context="compute_norm_params",
    ) as ds:
        return ds.compute_norm_params(n_sample=n_sample, max_pts_per_frame=max_pts_per_frame, seed=seed)


def compute_step_loss(
    codec: ObjectCodec,
    frame_points: FramePointCloud,
    render_views: Sequence[RenderView],
    pos_mean: np.ndarray | torch.Tensor,
    pos_std: np.ndarray | torch.Tensor,
    phase: PhaseState,
    *,
    train: bool = True,
    lpips_fn: nn.Module | None = None,
    lpips_label: str = "none",
    color_transform: ColorTransform | None = None,
    sample_seed: int | None = None,
    consistency_seed: int | None = None,
    noise_seed: int | None = None,
    gt_seed_prob: float = 0.5,
    use_gt_seeds_override: bool | None = None,
    override_seeds: torch.Tensor | None = None,
    max_points: int | None = None,
    max_consistency_points: int = DEFAULT_MAX_CONSISTENCY_POINTS,
    max_seeds: int | None = None,
    latent_noise_max: float = DEFAULT_LATENT_NOISE_MAX,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Compute one batch-size-1 object-only training or diagnostic loss step.

    Does NOT call ``backward()`` or ``optimizer.step()``.
    """
    device = next(codec.parameters()).device
    pm = np.asarray(pos_mean.detach().cpu().numpy() if torch.is_tensor(pos_mean) else pos_mean, dtype=np.float32)
    ps = np.asarray(pos_std.detach().cpu().numpy() if torch.is_tensor(pos_std) else pos_std, dtype=np.float32)
    bmin, bmax = codec.bounds_min, codec.bounds_max
    nx_b, ny_b, nz_b = codec.cfg.grid
    nx_f, ny_f, nz_f = codec.grid_shapes[-1]
    vsize = codec.spacing_fine

    geometry_only = frame_points.rgb_u8 is None
    pts_in = frame_points.xyz_model_in_bounds
    rgb_in = frame_points.rgb_u8_in_bounds
    n_in = int(len(pts_in))
    empty_support = n_in == 0

    ct = ColorTransform.identity() if (color_transform is None or geometry_only) else color_transform

    if empty_support:
        mean = torch.zeros((1, codec.cfg.latent_channels, nz_b, ny_b, nx_b), device=device, dtype=torch.float32)
        mean2 = torch.zeros_like(mean)
        occ_mask = torch.zeros((1, 1, nz_b, ny_b, nx_b), device=device, dtype=torch.bool)
        xyz1_model_t = torch.zeros((1, 0, 3), device=device, dtype=torch.float32)
        rgb1_signed_t = torch.zeros((1, 0, 3), device=device, dtype=torch.float32)
        n_sampled = 0
        n_consistency = 0
    else:
        limit = codec.cfg.max_points if max_points is None else int(max_points)
        sel1 = sample_point_indices(n_in, limit, seed=sample_seed)
        pts1 = pts_in[sel1]
        sel2 = sample_consistency_indices(
            len(pts1),
            max_half_points=max_consistency_points,
            seed=consistency_seed,
        )
        pts2 = pts1[sel2]
        n_sampled = int(len(pts1))
        n_consistency = int(len(pts2))

        if geometry_only:
            rgb1_signed = np.zeros((n_sampled, 3), dtype=np.float32)
            rgb2_signed = np.zeros((n_consistency, 3), dtype=np.float32)
        else:
            assert rgb_in is not None
            rgb1_signed = rgb_u8_to_signed(rgb_in[sel1])
            if not ct.is_identity:
                rgb1_signed = ct.apply_rgb_signed_np(rgb1_signed)
            rgb2_signed = rgb1_signed[sel2]

        xyz1_norm = ((pts1 - pm) / ps).astype(np.float32)
        xyz2_norm = ((pts2 - pm) / ps).astype(np.float32)

        xyz1_t = torch.from_numpy(xyz1_norm[None]).to(device)
        rgb1_signed_t = torch.from_numpy(rgb1_signed[None]).to(device)
        xyz2_t = torch.from_numpy(xyz2_norm[None]).to(device)
        rgb2_signed_t = torch.from_numpy(rgb2_signed[None]).to(device)
        xyz1_model_t = torch.from_numpy(pts1[None]).to(device)

        if phase.vae_frozen:
            with torch.no_grad():
                mean = codec.encode_normalized(xyz1_t, rgb1_signed_t, pos_mean=pm, pos_std=ps)
                mean2 = codec.encode_normalized(xyz2_t, rgb2_signed_t, pos_mean=pm, pos_std=ps)
                occ_mask = codec.vae.encoder._compute_bottleneck_occ_mask(xyz1_model_t.reshape(-1, 3), batch_size=1)
        else:
            mean = codec.encode_normalized(xyz1_t, rgb1_signed_t, pos_mean=pm, pos_std=ps)
            mean2 = codec.encode_normalized(xyz2_t, rgb2_signed_t, pos_mean=pm, pos_std=ps)
            with torch.no_grad():
                occ_mask = codec.vae.encoder._compute_bottleneck_occ_mask(xyz1_model_t.reshape(-1, 3), batch_size=1)

    if occ_mask.any():
        cons_loss = F.mse_loss(mean[occ_mask.expand_as(mean)], mean2[occ_mask.expand_as(mean2)])
        cons_fallback = False
    else:
        cons_loss = F.mse_loss(mean, mean2)
        cons_fallback = True

    if train and latent_noise_max > 0.0:
        gen = None
        if noise_seed is not None:
            gen = torch.Generator(device=device)
            gen.manual_seed(int(noise_seed))
        noise_std = float(torch.rand(1, device=device, generator=gen).item() * latent_noise_max)
        noise = torch.randn(mean.shape, device=device, dtype=mean.dtype, generator=gen)
        z = mean + noise * noise_std
    else:
        noise_std = 0.0
        z = mean

    if phase.vae_frozen:
        with torch.no_grad():
            out = codec.decode_cells(z, occ_mask_0=occ_mask, use_gt_mask=True)
    else:
        out = codec.decode_cells(z, occ_mask_0=occ_mask, use_gt_mask=True)
    levels = len(codec.grid_shapes)
    occ_logits = [out[f"scene_occ_{i}"] for i in range(levels)]
    rgb_pred = out[f"rgb_{codec.finest_level}"]

    if empty_support:
        occ_targets = [
            torch.zeros((1, 1, s[2], s[1], s[0]), device=device, dtype=torch.float32)
            for s in codec.grid_shapes
        ]
        rgb_target = torch.zeros((1, 3, nz_f, ny_f, nx_f), device=device, dtype=torch.float32)
    else:
        occ_targets = compute_occupancy_targets(xyz1_model_t, bmin, bmax, codec.grid_shapes)
        if geometry_only:
            rgb_target = torch.zeros((1, 3, nz_f, ny_f, nx_f), device=device, dtype=torch.float32)
        else:
            rgb_target = compute_rgb_target(xyz1_model_t, rgb1_signed_t, bmin, bmax, nx_f, ny_f, nz_f)

    occ_rgb_loss, occ_dict = compute_occupancy_loss(
        occ_logits,
        occ_targets,
        rgb_pred,
        rgb_target,
        occ_targets[-1],
        level_weights=(1.0,) * levels,
        rgb_weight=0.0 if geometry_only else 1.0,
    )

    zero = torch.zeros((), device=device, dtype=torch.float32)
    cd_total = cd_fwd = cd_bwd = cd_rgb = zero
    render_l1 = render_dssim = render_lpips = render_depth = zero
    n_seeds = 0
    n_gaussians = 0
    n_render_views = 0
    n_depth_views = 0

    if phase.seed_active:
        if override_seeds is not None:
            seeds = override_seeds.to(device=device, dtype=torch.long)
        else:
            if use_gt_seeds_override is not None:
                use_gt = bool(use_gt_seeds_override)
            else:
                use_gt = bool(train and (random.random() < gt_seed_prob))
            seed_mask = (occ_targets[-1] > 0.5) if use_gt else (occ_logits[-1].detach() > 0.0)
            seeds = seed_mask[:, 0].nonzero(as_tuple=False).long()
            seed_cap = codec.cfg.max_seeds if max_seeds is None else int(max_seeds)
            if seeds.shape[0] > seed_cap:
                seeds = seeds[torch.randperm(seeds.shape[0], device=device)[:seed_cap]]

        n_seeds = int(seeds.shape[0])
        if n_seeds > 0:
            # BigHeadRoundShim returns (r, r); evaluate this single emitted head ONCE.
            r, _ = codec.head(out["feat_finest"], seeds, bmin, vsize)
            n_gaussians = int(r["xyz"].shape[0] * r["xyz"].shape[1])

            if not empty_support:
                cd_total, cd_fwd, cd_bwd, cd_rgb = local_chamfer_loss(
                    seeds,
                    r["xyz"],
                    r["rgb"],
                    xyz1_model_t,
                    rgb1_signed_t,
                    bmin,
                    vsize,
                    fine_shape=(nz_f, ny_f, nx_f),
                    rgb_weight=0.0 if geometry_only else DEFAULT_CHAMFER_RGB_WEIGHT,
                    kernel=3,
                    seed_weights=None,
                    bwd_weight=1.0,
                    return_components=True,
                )

            # Signed r["rgb"] is passed directly because render_round_loss and render_depth_loss
            # convert (rgb.clamp(-1, 1) + 1) * 0.5 internally.
            fg = {
                "xyz": r["xyz"].reshape(-1, 3),
                "scale": r["scale"].reshape(-1, 3),
                "opacity": r["opacity"].reshape(-1),
                "rgb": r["rgb"].reshape(-1, 3),
                "quat": r["quat"].reshape(-1, 4),
            }

            rcams: list[dict[str, Any]] = []
            dcams: list[dict[str, Any]] = []
            for v in render_views:
                K_t = torch.from_numpy(v.K_crop).to(device)
                vm_t = torch.from_numpy(v.viewmat_model).to(device)
                valid_t = torch.from_numpy(v.valid_mask).to(device)
                if not geometry_only and v.rgb01 is not None:
                    rgb_v = torch.from_numpy(v.rgb01).to(device)
                    if not ct.is_identity:
                        rgb_v = ct.apply_rgb01_torch(rgb_v)
                    rcams.append(
                        dict(
                            K=K_t,
                            viewmat=vm_t,
                            rgb=rgb_v,
                            valid=valid_t,
                            obj=torch.from_numpy(v.object_mask).to(device) if v.object_mask is not None else None,
                            gripper=None,
                            H=v.height,
                            W=v.width,
                            cid=v.cam_index,
                        )
                    )
                if v.depth_m is not None:
                    gt_d = torch.from_numpy(v.depth_m).to(device)
                    gt_d = torch.where(torch.isfinite(gt_d) & (gt_d > 0.0) & valid_t, gt_d, torch.zeros_like(gt_d))
                    if bool((gt_d > 0.0).any()):
                        dcams.append(dict(K=K_t, viewmat=vm_t, gt=gt_d))

            n_render_views = len(rcams)
            n_depth_views = len(dcams)

            if rcams:
                render_l1, render_lpips, render_dssim, _, _ = render_round_loss(
                    fg,
                    rcams,
                    lpips_fn=lpips_fn,
                    obj_alpha=0.0,
                    obj_band_px=0,
                    band_outside_valid=False,
                    use_ssim=True,
                    bg=None,
                    gripper_weight=1.0,
                    gripper_lpips_weight=0.0,
                    keep_grad=False,
                )
            if dcams:
                render_depth, _ = render_depth_loss(
                    fg,
                    dcams,
                    bg=None,
                    gt_minpool=1,
                    min_alpha=0.05,
                )

    cons_weighted = DEFAULT_CONSISTENCY_WEIGHT * cons_loss
    chamfer_weighted = float(phase.particle_weight) * cd_total
    render_rgb_combined = (
        render_l1 + DEFAULT_RENDER_SSIM_WEIGHT * render_dssim + DEFAULT_RENDER_LPIPS_WEIGHT * render_lpips
    )
    render_rgb_weighted = DEFAULT_RENDER_RGB_WEIGHT * render_rgb_combined
    render_depth_weighted = DEFAULT_RENDER_DEPTH_WEIGHT * render_depth

    total_loss = occ_rgb_loss + cons_weighted + chamfer_weighted + render_rgb_weighted + render_depth_weighted

    components: dict[str, Any] = {
        "phase": phase.name,
        "epoch": phase.epoch,
        "seed_active": phase.seed_active,
        "vae_frozen": phase.vae_frozen,
        "particle_weight": phase.particle_weight,
        "geometry_only": geometry_only,
        "empty_support": empty_support,
        "n_points_total": frame_points.n_total,
        "n_points_in_bounds": frame_points.n_in_bounds,
        "n_points_out_of_bounds": frame_points.n_out_of_bounds,
        "n_points_sampled": n_sampled,
        "n_points_consistency": n_consistency,
        "n_seeds": n_seeds,
        "n_gaussians": n_gaussians,
        "n_render_views": n_render_views,
        "n_depth_views": n_depth_views,
        "noise_std": float(noise_std),
        "consistency_empty_fallback": cons_fallback,
        "lpips_label": lpips_label if (phase.seed_active and n_render_views > 0 and lpips_fn is not None) else "inactive",
        "sample_seed": sample_seed,
        "consistency_seed": consistency_seed,
        "occ_bce_levels": [float(occ_dict[f"occ_bce_{i}"]) for i in range(levels)],
        "occ_bce_sum": float(sum(occ_dict[f"occ_bce_{i}"] for i in range(levels))),
        "occ_rgb": 0.0 if geometry_only else float(occ_dict["rgb"]),
        "occ_rgb_empty": 0.0 if geometry_only else float(occ_dict["rgb_empty"]),
        "occ_rgb_total": float(occ_rgb_loss.detach().item()),
        "consistency_mse": float(cons_loss.detach().item()),
        "consistency_weighted": float(cons_weighted.detach().item()),
        "chamfer_total": float(cd_total.detach().item()),
        "chamfer_fwd": float(cd_fwd.detach().item()),
        "chamfer_bwd": float(cd_bwd.detach().item()),
        "chamfer_rgb": 0.0 if geometry_only else float(cd_rgb.detach().item()),
        "chamfer_weighted": float(chamfer_weighted.detach().item()),
        "render_l1": float(render_l1.detach().item()),
        "render_dssim": float(render_dssim.detach().item()),
        "render_lpips": float(render_lpips.detach().item()),
        "render_rgb_weighted": float(render_rgb_weighted.detach().item()),
        "render_depth": float(render_depth.detach().item()),
        "render_depth_weighted": float(render_depth_weighted.detach().item()),
        "total": float(total_loss.detach().item()),
    }
    return total_loss, components


@dataclass(frozen=True)
class TrainConfig:
    """Reference object-codec training hyperparameters (Section 6 Task 8)."""

    n_epochs: int = DEFAULT_N_EPOCHS
    iters: int = DEFAULT_ITERS
    val_iters: int = 20
    val_interval: int = 10
    save_interval: int = 10
    checkpoint_every_updates: int = 100
    phase_a: int = DEFAULT_PHASE_A
    phase_b: int = DEFAULT_PHASE_B
    lr: float = DEFAULT_LR
    min_lr: float = DEFAULT_MIN_LR
    weight_decay: float = DEFAULT_WEIGHT_DECAY
    warmup: int = DEFAULT_WARMUP
    grad_clip: float = DEFAULT_GRAD_CLIP
    latent_noise_max: float = DEFAULT_LATENT_NOISE_MAX
    color_aug: bool = False
    seed: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def capture_rng_state() -> dict[str, Any]:
    """Capture RNG states as primitive/tensor values compatible with ``weights_only=True``."""
    py_ver, py_inner, py_gauss = random.getstate()
    state: dict[str, Any] = {
        "python": [int(py_ver), list(py_inner), None if py_gauss is None else float(py_gauss)],
        "torch_cpu": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["torch_cuda"] = torch.cuda.get_rng_state()
    return state


def restore_rng_state(state: dict[str, Any] | None) -> None:
    if not state:
        return
    if "python" in state:
        py_ver, py_inner, py_gauss = state["python"]
        random.setstate((int(py_ver), tuple(py_inner), py_gauss))
    if "torch_cpu" in state:
        torch.set_rng_state(state["torch_cpu"].cpu())
    if "torch_cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state(state["torch_cuda"].cpu())


def save_checkpoint(
    path: str | Path,
    codec: ObjectCodec,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    *,
    epoch: int,
    epoch_step: int,
    global_step: int,
    best_val_loss: float,
    pos_mean: np.ndarray,
    pos_std: np.ndarray,
    train_cfg: TrainConfig,
    completed_epoch: bool = True,
) -> Path:
    """Atomically write a resumable, ``weights_only=True``-compatible checkpoint."""
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    payload = {
        "format": "wsim_object_codec_ckpt_v1",
        "codec_config": codec.cfg.to_dict(),
        "train_config": train_cfg.to_dict(),
        "model_state_dict": codec.vae.state_dict(),
        "seed_head_state_dict": codec.head.state_dict(),
        "new_head": codec.head.export_spec(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "epoch": int(epoch),
        "epoch_step": int(epoch_step),
        "global_step": int(global_step),
        "completed_epoch": bool(completed_epoch),
        "best_val_loss": float(best_val_loss),
        "pos_mean": [float(v) for v in np.asarray(pos_mean, dtype=np.float32).reshape(3)],
        "pos_std": [float(v) for v in np.asarray(pos_std, dtype=np.float32).reshape(3)],
        "rng_state": capture_rng_state(),
    }
    torch.save(payload, tmp)
    os.replace(tmp, dst)
    return dst


def load_training_checkpoint(
    path: str | Path,
    codec: ObjectCodec,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    *,
    device: str | torch.device = "cuda",
) -> dict[str, Any]:
    """Restore model, head, optimizer, scheduler, counters, and RNG state using ``weights_only=True``."""
    ck = torch.load(Path(path), map_location="cpu", weights_only=True)
    codec.vae.load_state_dict(ck["model_state_dict"])
    codec.head.load_state_dict(ck["seed_head_state_dict"])
    codec.to(device)
    optimizer.load_state_dict(ck["optimizer_state_dict"])
    for st in optimizer.state.values():
        for k, v in list(st.items()):
            if torch.is_tensor(v):
                st[k] = v.to(device)
    scheduler.load_state_dict(ck["scheduler_state_dict"])
    restore_rng_state(ck.get("rng_state"))
    return {
        "epoch": int(ck["epoch"]),
        "epoch_step": int(ck["epoch_step"]),
        "global_step": int(ck["global_step"]),
        "completed_epoch": bool(ck.get("completed_epoch", True)),
        "best_val_loss": float(ck["best_val_loss"]),
        "pos_mean": np.asarray(ck["pos_mean"], dtype=np.float32),
        "pos_std": np.asarray(ck["pos_std"], dtype=np.float32),
    }


def make_optimizer_and_scheduler(
    codec: ObjectCodec,
    cfg: TrainConfig,
) -> tuple[torch.optim.AdamW, torch.optim.lr_scheduler.LambdaLR]:
    params = list(codec.vae.parameters()) + list(codec.head.parameters())
    optimizer = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda ep: lr_multiplier(ep, lr=cfg.lr, min_lr=cfg.min_lr, warmup=cfg.warmup, n_epochs=cfg.n_epochs),
    )
    return optimizer, scheduler


def run_frozen_gradient_check(
    codec: ObjectCodec,
    frame_points: FramePointCloud,
    render_views: Sequence[RenderView],
    pos_mean: np.ndarray,
    pos_std: np.ndarray,
    *,
    epochs: Sequence[int] = (0, 10, 20),
    lpips_fn: nn.Module | None = None,
    lpips_label: str = "none",
    override_seeds: torch.Tensor | None = None,
    color_transform: ColorTransform | None = None,
    phase_a: int = DEFAULT_PHASE_A,
    phase_b: int = DEFAULT_PHASE_B,
) -> list[dict[str, Any]]:
    """Run forward + backward gradient checks across phases WITHOUT updating any weights."""
    before = {k: v.detach().clone() for k, v in codec.named_parameters()}
    results: list[dict[str, Any]] = []
    for ep in epochs:
        phase = phase_schedule(ep, phase_a=phase_a, phase_b=phase_b)
        apply_phase_freeze(codec, phase, train=True)
        codec.zero_grad(set_to_none=True)

        t0 = time.perf_counter()
        loss, comp = compute_step_loss(
            codec,
            frame_points,
            render_views,
            pos_mean,
            pos_std,
            phase,
            train=True,
            lpips_fn=lpips_fn,
            lpips_label=lpips_label,
            color_transform=color_transform,
            sample_seed=100 + ep,
            consistency_seed=200 + ep,
            noise_seed=300 + ep,
            use_gt_seeds_override=True,
            override_seeds=override_seeds,
        )
        vae_grad_norm = 0.0
        head_grad_norm = 0.0
        n_vae_grads = 0
        n_head_grads = 0
        if loss.requires_grad:
            loss.backward()
            vae_norms = [
                float(p.grad.detach().norm().item())
                for p in codec.vae.parameters()
                if p.grad is not None
            ]
            head_norms = [
                float(p.grad.detach().norm().item())
                for p in codec.head.parameters()
                if p.grad is not None
            ]
            n_vae_grads = len(vae_norms)
            n_head_grads = len(head_norms)
            vae_grad_norm = float(np.sqrt(sum(g * g for g in vae_norms))) if vae_norms else 0.0
            head_grad_norm = float(np.sqrt(sum(g * g for g in head_norms))) if head_norms else 0.0
        dt = time.perf_counter() - t0
        codec.zero_grad(set_to_none=True)

        # Verify zero weight update.
        max_param_diff = max(
            float((p.detach() - before[k]).abs().max().item()) for k, p in codec.named_parameters()
        )
        if max_param_diff != 0.0:
            raise RuntimeError(f"Frozen gradient check mutated parameters (max diff={max_param_diff}).")

        results.append(
            {
                **comp,
                "vae_any_requires_grad": any(p.requires_grad for p in codec.vae.parameters()),
                "head_any_requires_grad": any(p.requires_grad for p in codec.head.parameters()),
                "vae_grad_tensors": n_vae_grads,
                "head_grad_tensors": n_head_grads,
                "vae_grad_norm": vae_grad_norm,
                "head_grad_norm": head_grad_norm,
                "step_time_s": float(dt),
                "weights_unchanged": True,
            }
        )
    return results


def train_loop(
    train_paths: Sequence[str | Path],
    val_paths: Sequence[str | Path],
    out_dir: str | Path,
    *,
    codec_cfg: CodecConfig,
    train_cfg: TrainConfig,
    device: str | torch.device = "cuda",
    norm_params_path: str | Path | None = None,
    resume_path: str | Path | None = None,
    vgg_weights_path: str | Path | None = None,
    allow_synthetic_lpips: bool = False,
    on_update_hook: Callable[[dict[str, Any]], None] | None = None,
) -> Path:
    """Complete resumable training loop (invoked only after training authorization)."""
    random.seed(train_cfg.seed)
    np.random.seed(train_cfg.seed)
    torch.manual_seed(train_cfg.seed)

    out = Path(out_dir)
    ckpt_dir = out / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ws = WorkspaceBounds.from_ranges(codec_cfg.x_range, codec_cfg.y_range, codec_cfg.z_range)

    with ObjectEpisodeDataset(train_paths, workspace=ws, context="train_codec:train") as train_ds, ObjectEpisodeDataset(
        val_paths or train_paths, workspace=ws, context="train_codec:val"
    ) as val_ds:
        norm_file = Path(norm_params_path) if norm_params_path else out / "norm_params.npz"
        if norm_file.is_file():
            d = np.load(norm_file)
            pos_mean, pos_std = d["pos_mean"].astype(np.float32), d["pos_std"].astype(np.float32)
        else:
            pos_mean, pos_std = train_ds.compute_norm_params(seed=train_cfg.seed)
            np.savez(norm_file, pos_mean=pos_mean, pos_std=pos_std)

        codec = build_object_codec(codec_cfg, device=device)
        optimizer, scheduler = make_optimizer_and_scheduler(codec, train_cfg)
        lpips_fn, lpips_label = resolve_lpips(
            device, vgg_weights_path=vgg_weights_path, allow_synthetic=allow_synthetic_lpips
        )

        start_epoch = 0
        start_epoch_step = 0
        global_step = 0
        best_val = float("inf")

        if resume_path is not None:
            r_path = Path(resume_path)
            if str(resume_path) == "auto":
                r_path = ckpt_dir / "latest.pth"
            if r_path.is_file():
                restored = load_training_checkpoint(r_path, codec, optimizer, scheduler, device=device)
                pos_mean, pos_std = restored["pos_mean"], restored["pos_std"]
                global_step = restored["global_step"]
                best_val = restored["best_val_loss"]
                if restored["completed_epoch"]:
                    start_epoch = restored["epoch"] + 1
                    start_epoch_step = 0
                else:
                    start_epoch = restored["epoch"]
                    start_epoch_step = restored["epoch_step"] + 1

        step_rng = np.random.default_rng(train_cfg.seed + global_step)
        val_loss = float("inf")

        for epoch in range(start_epoch, train_cfg.n_epochs):
            phase = phase_schedule(epoch, phase_a=train_cfg.phase_a, phase_b=train_cfg.phase_b)
            apply_phase_freeze(codec, phase, train=True)
            ep_start_step = start_epoch_step if epoch == start_epoch else 0
            start_epoch_step = 0

            ep_t0 = time.perf_counter()
            update_times: list[float] = []
            train_losses: list[float] = []

            for ep_step in range(ep_start_step, train_cfg.iters):
                t0 = time.perf_counter()
                ds_idx = int(step_rng.integers(0, len(train_ds)))
                pts, views, _ = train_ds.get_frame(ds_idx)
                ct = ColorTransform.from_seed(train_cfg.seed + global_step + 1) if train_cfg.color_aug else None

                loss, comp = compute_step_loss(
                    codec,
                    pts,
                    views,
                    pos_mean,
                    pos_std,
                    phase,
                    train=True,
                    lpips_fn=lpips_fn,
                    lpips_label=lpips_label,
                    color_transform=ct,
                    sample_seed=int(step_rng.integers(0, 2**31 - 1)),
                    consistency_seed=int(step_rng.integers(0, 2**31 - 1)),
                    noise_seed=int(step_rng.integers(0, 2**31 - 1)),
                    latent_noise_max=train_cfg.latent_noise_max,
                )

                stepped = False
                if loss.requires_grad and bool(torch.isfinite(loss.detach())):
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    active_params = [
                        p for g in optimizer.param_groups for p in g["params"] if p.requires_grad and p.grad is not None
                    ]
                    grad_norm = (
                        torch.nn.utils.clip_grad_norm_(active_params, train_cfg.grad_clip)
                        if active_params
                        else torch.tensor(0.0, device=device)
                    )
                    if bool(torch.isfinite(grad_norm)):
                        optimizer.step()
                        stepped = True
                    else:
                        optimizer.zero_grad(set_to_none=True)

                if torch.cuda.is_available() and str(device).startswith("cuda"):
                    torch.cuda.synchronize()
                dt = time.perf_counter() - t0
                update_times.append(dt)
                train_losses.append(float(comp["total"]))
                global_step += 1

                step_record = {
                    "epoch": epoch,
                    "epoch_step": ep_step,
                    "global_step": global_step,
                    "phase": phase.name,
                    "loss": float(comp["total"]),
                    "stepped": stepped,
                    "update_time_s": float(dt),
                    "lr": float(optimizer.param_groups[0]["lr"]),
                }
                if on_update_hook is not None:
                    on_update_hook(step_record)
                with open(out / "updates.jsonl", "a", encoding="utf-8") as uf:
                    uf.write(json.dumps(step_record) + "\n")

                if train_cfg.checkpoint_every_updates > 0 and (global_step % train_cfg.checkpoint_every_updates == 0):
                    save_checkpoint(
                        ckpt_dir / "latest.pth",
                        codec,
                        optimizer,
                        scheduler,
                        epoch=epoch,
                        epoch_step=ep_step,
                        global_step=global_step,
                        best_val_loss=best_val,
                        pos_mean=pos_mean,
                        pos_std=pos_std,
                        train_cfg=train_cfg,
                        completed_epoch=False,
                    )

            scheduler.step()
            ep_time = time.perf_counter() - ep_t0

            if epoch == start_epoch or epoch % train_cfg.val_interval == 0 or epoch == train_cfg.n_epochs - 1:
                val_phase = PhaseState(
                    epoch=epoch,
                    name=phase.name,
                    seed_active=True,
                    vae_frozen=True,
                    particle_weight=phase.particle_weight if phase.seed_active else 1.0,
                )
                apply_phase_freeze(codec, val_phase, train=False)
                val_losses: list[float] = []
                with torch.no_grad():
                    n_val = min(train_cfg.val_iters, len(val_ds))
                    for vi in range(n_val):
                        vpts, vviews, _ = val_ds.get_frame(vi)
                        _, vcomp = compute_step_loss(
                            codec,
                            vpts,
                            vviews,
                            pos_mean,
                            pos_std,
                            val_phase,
                            train=False,
                            lpips_fn=lpips_fn,
                            lpips_label=lpips_label,
                            sample_seed=vi,
                            consistency_seed=10_000 + vi,
                        )
                        val_losses.append(float(vcomp["total"]))
                val_loss = float(np.mean(val_losses)) if val_losses else float("inf")

            mean_train = float(np.mean(train_losses)) if train_losses else float("nan")
            mean_dt = float(np.mean(update_times)) if update_times else float("nan")
            med_dt = float(np.median(update_times)) if update_times else float("nan")
            summary = {
                "epoch": epoch,
                "global_step": global_step,
                "phase": phase.name,
                "train": mean_train,
                "val": val_loss,
                "lr": float(optimizer.param_groups[0]["lr"]),
                "mean_update_time_s": mean_dt,
                "median_update_time_s": med_dt,
                "epoch_time_s": float(ep_time),
                "lpips_label": lpips_label,
            }
            print(
                f"[ep {epoch}] phase={phase.name} train={mean_train:.4f} val={val_loss:.4f} "
                f"lr={summary['lr']:.2e} dt={mean_dt:.3f}s/upd",
                flush=True,
            )
            with open(out / "metrics.jsonl", "a", encoding="utf-8") as mf:
                mf.write(json.dumps(summary) + "\n")

            save_checkpoint(
                ckpt_dir / "latest.pth",
                codec,
                optimizer,
                scheduler,
                epoch=epoch,
                epoch_step=train_cfg.iters - 1,
                global_step=global_step,
                best_val_loss=best_val,
                pos_mean=pos_mean,
                pos_std=pos_std,
                train_cfg=train_cfg,
                completed_epoch=True,
            )
            if val_loss < best_val:
                best_val = val_loss
                save_checkpoint(
                    ckpt_dir / "best.pth",
                    codec,
                    optimizer,
                    scheduler,
                    epoch=epoch,
                    epoch_step=train_cfg.iters - 1,
                    global_step=global_step,
                    best_val_loss=best_val,
                    pos_mean=pos_mean,
                    pos_std=pos_std,
                    train_cfg=train_cfg,
                    completed_epoch=True,
                )
            if (epoch + 1) % train_cfg.save_interval == 0:
                save_checkpoint(
                    ckpt_dir / f"model_{epoch}.pth",
                    codec,
                    optimizer,
                    scheduler,
                    epoch=epoch,
                    epoch_step=train_cfg.iters - 1,
                    global_step=global_step,
                    best_val_loss=best_val,
                    pos_mean=pos_mean,
                    pos_std=pos_std,
                    train_cfg=train_cfg,
                    completed_epoch=True,
                )

    return ckpt_dir / "latest.pth"


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Object-only autoencoder trainer and frozen gradient checker.")
    p.add_argument("--train-episodes", nargs="+", required=True, help="wsim_episode_v1 HDF5 training files")
    p.add_argument("--val-episodes", nargs="*", default=None, help="Optional validation wsim_episode_v1 HDF5 files")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--decoder-levels", type=int, choices=(2, 3), default=2)
    p.add_argument("--grid", type=int, nargs=3, default=list(DEFAULT_GRID))
    p.add_argument("--workspace-min", type=float, nargs=3, default=None)
    p.add_argument("--workspace-max", type=float, nargs=3, default=None)
    p.add_argument("--n-epochs", type=int, default=DEFAULT_N_EPOCHS)
    p.add_argument("--iters", type=int, default=DEFAULT_ITERS)
    p.add_argument("--val-iters", type=int, default=20)
    p.add_argument("--val-interval", type=int, default=10)
    p.add_argument("--save-interval", type=int, default=10)
    p.add_argument("--checkpoint-every-updates", type=int, default=100)
    p.add_argument("--phase-a", type=int, default=DEFAULT_PHASE_A)
    p.add_argument("--phase-b", type=int, default=DEFAULT_PHASE_B)
    p.add_argument("--lr", type=float, default=DEFAULT_LR)
    p.add_argument("--min-lr", type=float, default=DEFAULT_MIN_LR)
    p.add_argument("--weight-decay", type=float, default=DEFAULT_WEIGHT_DECAY)
    p.add_argument("--warmup", type=int, default=DEFAULT_WARMUP)
    p.add_argument("--color-aug", action="store_true")
    p.add_argument("--norm-params", default=None)
    p.add_argument("--resume", default=None)
    p.add_argument("--vgg-weights", default=None)
    p.add_argument("--allow-synthetic-lpips", action="store_true")
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--check-only",
        action="store_true",
        help="Run forward and backward gradient checks at epochs 0, 10, 20 WITHOUT updating any parameters.",
    )
    args = p.parse_args(argv)

    ws = None
    if args.workspace_min is not None and args.workspace_max is not None:
        ws = WorkspaceBounds(np.asarray(args.workspace_min, np.float32), np.asarray(args.workspace_max, np.float32))
    else:
        with EpisodeReader(args.train_episodes[0], allowed_roles=TRAINING_ROLES, context="train_codec:init") as r0:
            ws = r0.workspace

    codec_cfg = CodecConfig.from_workspace(
        ws.min_m,
        ws.max_m,
        decoder_levels=args.decoder_levels,
        grid=tuple(args.grid),
    )
    train_cfg = TrainConfig(
        n_epochs=args.n_epochs,
        iters=args.iters,
        val_iters=args.val_iters,
        val_interval=args.val_interval,
        save_interval=args.save_interval,
        checkpoint_every_updates=args.checkpoint_every_updates,
        phase_a=args.phase_a,
        phase_b=args.phase_b,
        lr=args.lr,
        min_lr=args.min_lr,
        weight_decay=args.weight_decay,
        warmup=args.warmup,
        color_aug=args.color_aug,
        seed=args.seed,
    )

    if args.check_only:
        out = Path(args.out_dir)
        out.mkdir(parents=True, exist_ok=True)
        with ObjectEpisodeDataset(args.train_episodes, workspace=ws, context="train_codec:check_only") as ds:
            pos_mean, pos_std = ds.compute_norm_params(seed=args.seed)
            pts, views, _ = ds.get_frame(0)
        codec = build_object_codec(codec_cfg, device=args.device)
        lpips_fn, lpips_label = resolve_lpips(
            args.device,
            vgg_weights_path=args.vgg_weights,
            allow_synthetic=args.allow_synthetic_lpips,
        )
        res = run_frozen_gradient_check(
            codec,
            pts,
            views,
            pos_mean,
            pos_std,
            epochs=(0, args.phase_a, args.phase_a + args.phase_b),
            lpips_fn=lpips_fn,
            lpips_label=lpips_label,
            phase_a=args.phase_a,
            phase_b=args.phase_b,
        )
        (out / "check_only.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(res, indent=2), flush=True)
        return 0

    train_loop(
        args.train_episodes,
        args.val_episodes or args.train_episodes,
        args.out_dir,
        codec_cfg=codec_cfg,
        train_cfg=train_cfg,
        device=args.device,
        norm_params_path=args.norm_params,
        resume_path=args.resume,
        vgg_weights_path=args.vgg_weights,
        allow_synthetic_lpips=args.allow_synthetic_lpips,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
