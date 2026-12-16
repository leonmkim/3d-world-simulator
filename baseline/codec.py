"""Object-only hybrid particle-voxel autoencoder and inference decode helpers.

Builds the released two-level ``make_vae`` autoencoder (finest 64^3 on a 32^3
bottleneck) or the optional three-level diagnostic decoder (channels (128, 64, 64),
finest 128^3 on the same 32^3 bottleneck) paired with a single-stage
``BigHeadRoundShim`` Gaussian head, using scene occupancy alone for objects.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn

from deform360.model import BOUNDS as DEFORM360_BOUNDS
from models.big_head import BigHeadRoundShim
from models.build import make_vae, normalize_latent
from models.particle_vae import ParticleVAE

DEFAULT_GRID = (32, 32, 32)
DEFAULT_MAX_POINTS = 50_000
DEFAULT_MAX_CONSISTENCY_POINTS = 25_000
DEFAULT_MAX_SEEDS = 100_000
DEFAULT_MAX_SCALE_M = 0.02
DEFAULT_MIN_OPACITY = 0.003


@dataclass(frozen=True)
class CodecConfig:
    """Frozen architectural and workspace settings for the object-only codec."""

    grid: tuple[int, int, int] = DEFAULT_GRID
    x_range: tuple[float, float] = (float(DEFORM360_BOUNDS[0][0]), float(DEFORM360_BOUNDS[1][0]))
    y_range: tuple[float, float] = (float(DEFORM360_BOUNDS[0][1]), float(DEFORM360_BOUNDS[1][1]))
    z_range: tuple[float, float] = (float(DEFORM360_BOUNDS[0][2]), float(DEFORM360_BOUNDS[1][2]))
    decoder_levels: int = 2
    in_channels: int = 6
    encoder_channels: tuple[int, int, int] = (16, 32, 64)
    latent_channels: int = 8
    latent_split: int = 4
    grid_feat_dim: int = 128
    conv_decoder_mid: int = 64
    head_feat_dim: int = 64
    head_children: int = 16
    head_hidden: int = 1024
    head_shape: str = "aniso"
    head_cap: float = 3.0
    max_points: int = DEFAULT_MAX_POINTS
    max_seeds: int = DEFAULT_MAX_SEEDS
    decoder_grad_ckpt: bool = False

    def __post_init__(self) -> None:
        if self.decoder_levels not in (2, 3):
            raise ValueError(f"decoder_levels must be 2 or 3, got {self.decoder_levels}.")
        if len(self.grid) != 3 or any(int(g) <= 0 for g in self.grid):
            raise ValueError(f"grid must be three positive ints, got {self.grid}.")
        for name, rng in (("x_range", self.x_range), ("y_range", self.y_range), ("z_range", self.z_range)):
            if len(rng) != 2 or float(rng[1]) <= float(rng[0]):
                raise ValueError(f"{name} must be (lo, hi) with hi > lo, got {rng}.")
        if self.latent_channels != 8 or self.latent_split != 4:
            raise ValueError(
                f"Expected 8 latent channels with 4+4 split, got latent_channels={self.latent_channels}, "
                f"latent_split={self.latent_split}."
            )

    @property
    def decoder_channels(self) -> tuple[int, ...]:
        return (128, 64) if self.decoder_levels == 2 else (128, 64, 64)

    @property
    def bounds_min_np(self) -> np.ndarray:
        return np.array([self.x_range[0], self.y_range[0], self.z_range[0]], dtype=np.float32)

    @property
    def bounds_max_np(self) -> np.ndarray:
        return np.array([self.x_range[1], self.y_range[1], self.z_range[1]], dtype=np.float32)

    @classmethod
    def from_workspace(
        cls,
        min_m: np.ndarray | tuple[float, float, float],
        max_m: np.ndarray | tuple[float, float, float],
        *,
        decoder_levels: int = 2,
        grid: tuple[int, int, int] = DEFAULT_GRID,
        **kwargs: Any,
    ) -> "CodecConfig":
        lo = [float(v) for v in min_m]
        hi = [float(v) for v in max_m]
        return cls(
            grid=tuple(int(g) for g in grid),
            x_range=(lo[0], hi[0]),
            y_range=(lo[1], hi[1]),
            z_range=(lo[2], hi[2]),
            decoder_levels=int(decoder_levels),
            **kwargs,
        )

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        for k in ("grid", "x_range", "y_range", "z_range", "encoder_channels"):
            d[k] = list(d[k])
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CodecConfig":
        d = dict(data)
        d["grid"] = tuple(int(v) for v in d["grid"])
        d["x_range"] = (float(d["x_range"][0]), float(d["x_range"][1]))
        d["y_range"] = (float(d["y_range"][0]), float(d["y_range"][1]))
        d["z_range"] = (float(d["z_range"][0]), float(d["z_range"][1]))
        if "encoder_channels" in d:
            d["encoder_channels"] = tuple(int(v) for v in d["encoder_channels"])
        return cls(**d)


@dataclass(frozen=True)
class ColorTransform:
    """Zero-preserving per-channel gain, saturation, and gamma perturbation.

    Shared across both consistency subsamples and all color supervision targets
    (voxel RGB, local Chamfer RGB, and cropped render RGB) so black empty space
    ``(0, 0, 0)`` remains strictly ``(0, 0, 0)`` while object appearance varies.
    """

    gain: tuple[float, float, float] = (1.0, 1.0, 1.0)
    gamma: float = 1.0
    saturation: float = 1.0
    is_identity: bool = True

    @classmethod
    def identity(cls) -> "ColorTransform":
        return cls((1.0, 1.0, 1.0), 1.0, 1.0, is_identity=True)

    @classmethod
    def from_seed(
        cls,
        seed: int,
        *,
        gain_range: tuple[float, float] = (0.85, 1.15),
        gamma_range: tuple[float, float] = (0.90, 1.10),
        saturation_range: tuple[float, float] = (0.85, 1.15),
    ) -> "ColorTransform":
        rng = np.random.default_rng(int(seed))
        gain = tuple(float(v) for v in rng.uniform(gain_range[0], gain_range[1], size=3))
        gamma = float(rng.uniform(gamma_range[0], gamma_range[1]))
        saturation = float(rng.uniform(saturation_range[0], saturation_range[1]))
        return cls(gain=gain, gamma=gamma, saturation=saturation, is_identity=False)

    def apply_rgb01_np(self, rgb01: np.ndarray) -> np.ndarray:
        arr = np.asarray(rgb01, dtype=np.float32)
        if self.is_identity or arr.size == 0:
            return np.clip(arr, 0.0, 1.0).astype(np.float32, copy=True)
        out = np.clip(arr, 0.0, 1.0)
        if self.gamma != 1.0:
            out = np.where(out > 0.0, np.power(np.maximum(out, 1e-8), self.gamma), 0.0)
        if self.saturation != 1.0:
            luma = (
                0.299 * out[..., 0:1] + 0.587 * out[..., 1:2] + 0.114 * out[..., 2:3]
            )
            out = luma + (out - luma) * float(self.saturation)
        g = np.asarray(self.gain, dtype=np.float32)
        out = out * g
        return np.clip(out, 0.0, 1.0).astype(np.float32)

    def apply_rgb01_torch(self, rgb01: torch.Tensor) -> torch.Tensor:
        if self.is_identity or rgb01.numel() == 0:
            return rgb01.clamp(0.0, 1.0)
        out = rgb01.float().clamp(0.0, 1.0)
        if self.gamma != 1.0:
            out = torch.where(out > 0.0, out.clamp(min=1e-8).pow(self.gamma), torch.zeros_like(out))
        if self.saturation != 1.0:
            luma = (
                0.299 * out[..., 0:1] + 0.587 * out[..., 1:2] + 0.114 * out[..., 2:3]
            )
            out = luma + (out - luma) * float(self.saturation)
        g = torch.tensor(self.gain, device=out.device, dtype=out.dtype)
        return (out * g).clamp(0.0, 1.0)

    def apply_rgb_signed_np(self, rgb_signed: np.ndarray) -> np.ndarray:
        if self.is_identity:
            return np.asarray(rgb_signed, dtype=np.float32)
        rgb01 = (np.clip(np.asarray(rgb_signed, dtype=np.float32), -1.0, 1.0) + 1.0) * 0.5
        return self.apply_rgb01_np(rgb01) * 2.0 - 1.0


def rgb_u8_to_signed(rgb_u8: np.ndarray) -> np.ndarray:
    """Convert uint8 RGB ``[0, 255]`` to float32 before computing ``2 * rgb / 255 - 1``."""
    rgb_f = np.asarray(rgb_u8, dtype=np.float32)
    return (2.0 * rgb_f / 255.0 - 1.0).astype(np.float32)


def rgb_signed_to_01(rgb_signed: torch.Tensor) -> torch.Tensor:
    """Convert signed head color ``[-1, 1]`` to ``[0, 1]`` exactly once."""
    return (rgb_signed.clamp(-1.0, 1.0) + 1.0) * 0.5


def rasterize_bottleneck_occ(
    xyz_model: np.ndarray,
    bounds_min: np.ndarray,
    bounds_max: np.ndarray,
    grid: tuple[int, int, int] = DEFAULT_GRID,
) -> np.ndarray:
    """Rasterize simulator-frame points to bottleneck occupancy ``uint8 [nz, ny, nx]``."""
    nx, ny, nz = (int(g) for g in grid)
    occ = np.zeros((nz, ny, nx), dtype=np.uint8)
    pts = np.asarray(xyz_model, dtype=np.float32)
    if len(pts) == 0:
        return occ
    bmin = np.asarray(bounds_min, dtype=np.float32).reshape(3)
    bmax = np.asarray(bounds_max, dtype=np.float32).reshape(3)
    bext = bmax - bmin
    inb = np.isfinite(pts).all(axis=1) & np.all((pts >= bmin) & (pts <= bmax), axis=1)
    pts = pts[inb]
    if len(pts) == 0:
        return occ
    idx = np.floor((pts - bmin) / bext * np.array([nx, ny, nz], dtype=np.float32)).astype(np.int64)
    idx = np.clip(idx, 0, np.array([nx - 1, ny - 1, nz - 1], dtype=np.int64))
    occ[idx[:, 2], idx[:, 1], idx[:, 0]] = 1
    return occ


def sample_point_indices(n_have: int, max_points: int, seed: int | None = None) -> np.ndarray:
    """Subsample at most ``max_points`` without replacement; preserve all if fewer."""
    if n_have <= 0:
        return np.zeros((0,), dtype=np.int64)
    if n_have <= max_points:
        return np.arange(n_have, dtype=np.int64)
    rng = np.random.default_rng(seed)
    return rng.choice(n_have, size=max_points, replace=False).astype(np.int64)


def sample_consistency_indices(
    n_have: int,
    *,
    max_half_points: int = DEFAULT_MAX_CONSISTENCY_POINTS,
    seed: int | None = None,
) -> np.ndarray:
    """Draw a fresh permutation for the half-sized consistency sample (at most 25,000)."""
    if n_have <= 0:
        return np.zeros((0,), dtype=np.int64)
    n_half = max(1, min(int(max_half_points), int(round(n_have * 0.5))))
    rng = np.random.default_rng(seed)
    return rng.permutation(n_have)[:n_half].astype(np.int64)


class ObjectCodec(nn.Module):
    """Object-only particle-voxel autoencoder and single-stage Gaussian head."""

    def __init__(self, cfg: CodecConfig) -> None:
        super().__init__()
        self.cfg = cfg
        if cfg.decoder_levels == 2 and not cfg.decoder_grad_ckpt:
            self.vae = make_vae(cfg.grid, cfg.x_range, cfg.y_range, cfg.z_range)
        else:
            self.vae = ParticleVAE(
                in_channels=cfg.in_channels,
                encoder_channels=cfg.encoder_channels,
                bottleneck_shape=tuple(cfg.grid),
                x_range=tuple(cfg.x_range),
                y_range=tuple(cfg.y_range),
                z_range=tuple(cfg.z_range),
                latent_channels=cfg.latent_channels,
                grid_feat_dim=cfg.grid_feat_dim,
                decoder_channels=cfg.decoder_channels,
                final_z_kernel=3,
                conv_decoder_mid=cfg.conv_decoder_mid,
                decoder_level0_blocks=2,
                decoder_n_refine=2,
                decoder_iso_levels=(),
                decoder_up1_scale=2,
                decoder_grad_ckpt=cfg.decoder_grad_ckpt,
                encoder_feat_skip=True,
                encoder_residual=True,
                latent_split=cfg.latent_split,
                color_branch_channels=None,
                color_branch_rgb_only=True,
                decoder_residual=True,
            )

        # Verify true spatial hierarchy via grid_shapes and decoder.finest (ignoring FINEST_ALIAS).
        expected_finest = cfg.decoder_levels - 1
        if self.vae.decoder.finest != expected_finest:
            raise RuntimeError(
                f"Expected decoder.finest={expected_finest} for decoder_levels={cfg.decoder_levels}, "
                f"got {self.vae.decoder.finest}."
            )
        bx, by, bz = cfg.grid
        expected_shapes = [(bx, by, bz), (2 * bx, 2 * by, 2 * bz)]
        if cfg.decoder_levels == 3:
            expected_shapes.append((4 * bx, 4 * by, 4 * bz))
        if list(self.vae.grid_shapes) != expected_shapes:
            raise RuntimeError(
                f"Expected grid_shapes={expected_shapes}, got {self.vae.grid_shapes}."
            )

        self.head = BigHeadRoundShim(
            feat_dim=cfg.head_feat_dim,
            K=cfg.head_children,
            hidden=cfg.head_hidden,
            shape=cfg.head_shape,
            cap=cfg.head_cap,
        )
        self._features: dict[str, torch.Tensor] = {}
        self.vae.decoder.up_finest.register_forward_hook(
            lambda _m, _inp, out: self._features.__setitem__("feat_finest", out)
        )

    @property
    def grid_shapes(self) -> list[tuple[int, int, int]]:
        return list(self.vae.grid_shapes)

    @property
    def finest_level(self) -> int:
        return int(self.vae.decoder.finest)

    @property
    def bounds_min(self) -> torch.Tensor:
        return self.vae.bounds_min_world

    @property
    def bounds_max(self) -> torch.Tensor:
        return self.vae.bounds_max_world

    @property
    def spacing_fine(self) -> torch.Tensor:
        return self.vae.spacing_fine

    def cell_sizes_mm(self) -> tuple[float, float, float]:
        s = (self.spacing_fine.detach().cpu().numpy() * 1000.0).tolist()
        return (float(s[0]), float(s[1]), float(s[2]))

    def encode_normalized(
        self,
        xyz_norm: torch.Tensor,
        rgb_signed: torch.Tensor,
        pos_mean: torch.Tensor | np.ndarray,
        pos_std: torch.Tensor | np.ndarray,
    ) -> torch.Tensor:
        """Encode normalized positions + signed RGB into 4+4 normalized latent mean."""
        mean, _ = self.vae.encode(xyz_norm, rgb_signed, pos_mean=pos_mean, pos_std=pos_std)
        return normalize_latent(mean, self.vae.latent_split)

    def decode_cells(
        self,
        z: torch.Tensor,
        *,
        occ_mask_0: torch.Tensor | None = None,
        use_gt_mask: bool = False,
    ) -> dict[str, torch.Tensor]:
        """Decode latent ``[B, 8, nz, ny, nx]`` into scene occupancy, fine RGB, and finest features."""
        self._features.pop("feat_finest", None)
        if z.ndim == 4:
            z = z.unsqueeze(0)
        coarse = self.vae.conv_decoder(z)
        out = self.vae.decoder(coarse, occ_mask_0=occ_mask_0, use_gt_mask=use_gt_mask)
        out["feat_finest"] = self._features["feat_finest"]
        out["coarse"] = coarse
        return out

    def select_object_seeds(
        self,
        occ_logits_finest: torch.Tensor,
        *,
        threshold: float = 0.0,
        max_seeds: int | None = None,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Select occupied finest cells from scene occupancy alone: shape ``[S, 4]`` ``(b, z, y, x)``."""
        seeds = (occ_logits_finest[:, 0] > threshold).nonzero(as_tuple=False).long()
        if max_seeds is not None and seeds.shape[0] > max_seeds:
            perm = torch.randperm(seeds.shape[0], device=seeds.device, generator=generator)[:max_seeds]
            seeds = seeds[perm]
        return seeds

    def seed_centers_m(self, seeds: torch.Tensor) -> torch.Tensor:
        """Finest voxel centers in simulator meters for ``seeds`` of shape ``[S, 4]`` ``(b, z, y, x)``."""
        if seeds.shape[0] == 0:
            return torch.zeros((0, 3), device=self.bounds_min.device, dtype=torch.float32)
        return self.bounds_min + (seeds[:, [3, 2, 1]].float() + 0.5) * self.spacing_fine

    def decode_raw(
        self,
        z: torch.Tensor,
        *,
        occ_threshold: float = 0.0,
        max_seeds: int | None = None,
        seed_indices: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        """Run decoder + single-stage Gaussian head, returning pre-filter raw Gaussians."""
        if z.ndim == 4:
            z = z.unsqueeze(0)
        out = self.decode_cells(z.float(), occ_mask_0=None, use_gt_mask=False)
        occ_finest = out[f"scene_occ_{self.finest_level}"].float()
        if seed_indices is not None:
            seeds = seed_indices.to(device=z.device, dtype=torch.long)
        else:
            # Uncapped by default at inference, matching WorldModel.decode (m3).
            seeds = self.select_object_seeds(
                occ_finest,
                threshold=occ_threshold,
                max_seeds=max_seeds,
            )
        occ_xyz = self.seed_centers_m(seeds)
        if seeds.shape[0] == 0:
            dev = z.device
            return dict(
                xyz=torch.zeros((0, 3), device=dev, dtype=torch.float32),
                scale=torch.zeros((0, 3), device=dev, dtype=torch.float32),
                quaternion_wxyz=torch.zeros((0, 4), device=dev, dtype=torch.float32),
                opacity=torch.zeros((0,), device=dev, dtype=torch.float32),
                rgb_signed=torch.zeros((0, 3), device=dev, dtype=torch.float32),
                rgb=torch.zeros((0, 3), device=dev, dtype=torch.float32),
                seed_indices=seeds,
                occupied_xyz=occ_xyz,
                raw_count=0,
                occ_logits_finest=occ_finest,
            )
        # BigHeadRoundShim returns (r, r); treat as one single refinement.
        r, _ = self.head(out["feat_finest"].float(), seeds, self.bounds_min, self.spacing_fine)
        rgb_signed = r["rgb"].reshape(-1, 3)
        rgb01 = rgb_signed_to_01(rgb_signed)
        xyz = r["xyz"].reshape(-1, 3)
        return dict(
            xyz=xyz,
            scale=r["scale"].reshape(-1, 3),
            quaternion_wxyz=r["quat"].reshape(-1, 4),
            opacity=r["opacity"].reshape(-1),
            rgb_signed=rgb_signed,
            rgb=rgb01,
            seed_indices=seeds,
            occupied_xyz=occ_xyz,
            raw_count=int(xyz.shape[0]),
            occ_logits_finest=occ_finest,
        )

    def isolated_component_mask(
        self,
        xyz: torch.Tensor,
        *,
        cell: float = 0.02,
        frac: float = 0.03,
        iters: int = 40,
    ) -> torch.Tensor:
        """Development-only diagnostic matching ``WorldModel._isolated`` (2 cm cells, 3% threshold)."""
        n_pts = xyz.shape[0]
        if n_pts == 0:
            return torch.zeros((0,), device=xyz.device, dtype=torch.bool)
        bmin = self.bounds_min.to(xyz.device, xyz.dtype)
        bmax = self.bounds_max.to(xyz.device, xyz.dtype)
        lo = bmin - cell
        dims = [int(np.ceil(float(h - l) / cell)) + 3 for l, h in zip(bmin.tolist(), bmax.tolist())]
        n_cells = dims[0] * dims[1] * dims[2]
        ijk = torch.minimum(
            ((xyz - lo) / cell).long().clamp_min(0),
            torch.tensor(dims, device=xyz.device, dtype=torch.long) - 1,
        )
        flat = (ijk[:, 0] * dims[1] + ijk[:, 1]) * dims[2] + ijk[:, 2]
        m = torch.ones((n_pts,), device=xyz.device, dtype=torch.bool)
        cnt = torch.zeros(n_cells, device=xyz.device).index_add_(0, flat, m.float())
        occ = (cnt > 0).float()
        lab = (torch.arange(1, n_cells + 1, device=xyz.device, dtype=torch.float32) * occ).view(1, 1, *dims)
        occ = occ.view(1, 1, *dims)
        for _ in range(iters):
            lab = torch.nn.functional.max_pool3d(lab, 3, 1, 1) * occ
        lab = lab.view(-1).long()
        size = torch.zeros(n_cells + 1, device=xyz.device).index_add_(0, lab, cnt)
        size[0] = 0
        return size[lab[flat]] < frac * size.max()


def filter_decoded_gaussians(
    raw: dict[str, Any],
    *,
    max_scale_m: float = DEFAULT_MAX_SCALE_M,
    min_opacity: float = DEFAULT_MIN_OPACITY,
) -> dict[str, Any]:
    """Validate raw finiteness/positivity, then apply the common ``WorldModel.decode`` cutoffs once.

    Retains Gaussians with ``scale.max(dim=1) <= max_scale_m`` (inclusive, 0.02 m)
    and ``opacity > min_opacity`` (strict, 0.003).
    """
    xyz = raw["xyz"]
    scale = raw["scale"]
    quat = raw["quaternion_wxyz"]
    opacity = raw["opacity"]
    rgb = raw["rgb"]
    raw_count = int(xyz.shape[0])

    for name, tensor in (
        ("xyz", xyz),
        ("scale", scale),
        ("quaternion_wxyz", quat),
        ("opacity", opacity),
        ("rgb", rgb),
    ):
        if tensor.numel() > 0 and not bool(torch.isfinite(tensor).all()):
            raise ValueError(f"Non-finite values in raw decoded Gaussian field {name!r} before filtering.")
    if scale.numel() > 0 and not bool((scale > 0.0).all()):
        raise ValueError("Non-positive raw Gaussian scale encountered before filtering.")

    if raw_count == 0:
        keep = torch.zeros((0,), device=xyz.device, dtype=torch.bool)
    else:
        keep = (scale.max(dim=1).values <= float(max_scale_m)) & (opacity > float(min_opacity))

    kept_idx = torch.nonzero(keep, as_tuple=False).squeeze(1)
    kept_count = int(kept_idx.shape[0])
    kept_opacity = opacity.index_select(0, kept_idx) if kept_count else opacity[:0]
    active_count = int((kept_opacity >= (1.0 / 255.0)).sum().item()) if kept_count else 0
    return dict(
        xyz=xyz.index_select(0, kept_idx) if kept_count else xyz[:0],
        scale=scale.index_select(0, kept_idx) if kept_count else scale[:0],
        quaternion_wxyz=quat.index_select(0, kept_idx) if kept_count else quat[:0],
        opacity=kept_opacity,
        rgb=rgb.index_select(0, kept_idx) if kept_count else rgb[:0],
        raw_count=raw_count,
        kept_count=kept_count,
        active_count=active_count,
        keep_mask=keep,
        occupied_xyz=raw["occupied_xyz"],
        empty=(kept_count == 0),
    )


def build_object_codec(cfg: CodecConfig | None = None, *, device: str | torch.device = "cpu") -> ObjectCodec:
    """Construct the object-only autoencoder and Gaussian head on ``device``."""
    return ObjectCodec(cfg or CodecConfig()).to(device)


@torch.no_grad()
def encode_object(
    codec: ObjectCodec,
    xyz_model: np.ndarray | torch.Tensor,
    rgb_u8: np.ndarray | torch.Tensor | None,
    pos_mean: np.ndarray | torch.Tensor,
    pos_std: np.ndarray | torch.Tensor,
    *,
    max_points: int | None = None,
    seed: int | None = None,
    rgb_is_signed: bool = False,
    color_transform: ColorTransform | None = None,
    device: str | torch.device | None = None,
) -> dict[str, Any]:
    """Encode a single object point cloud in simulator meters into a normalized latent ``[1, 8, nz, ny, nx]``.

    Counts out-of-bounds points before voxelization, preserves empty-support frames
    without crashing, and handles geometry-only frames (``rgb_u8 is None``) without
    fabricating RGB supervision targets.
    """
    dev = torch.device(device) if device is not None else next(codec.parameters()).device
    pts = (
        xyz_model.detach().cpu().numpy().astype(np.float32)
        if torch.is_tensor(xyz_model)
        else np.asarray(xyz_model, dtype=np.float32)
    )
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError(f"Expected xyz_model of shape (N, 3), got {pts.shape}.")

    bmin = codec.cfg.bounds_min_np
    bmax = codec.cfg.bounds_max_np
    n_total = int(len(pts))
    if n_total > 0:
        inb = np.isfinite(pts).all(axis=1) & np.all((pts >= bmin) & (pts <= bmax), axis=1)
    else:
        inb = np.zeros((0,), dtype=bool)
    n_in = int(inb.sum())
    n_oob = n_total - n_in

    pts_in = pts[inb]
    geometry_only = rgb_u8 is None
    if not geometry_only:
        rgb_arr = rgb_u8.detach().cpu().numpy() if torch.is_tensor(rgb_u8) else np.asarray(rgb_u8)
        if rgb_arr.shape != (n_total, 3):
            raise ValueError(f"Expected rgb shape ({n_total}, 3), got {rgb_arr.shape}.")
        rgb_in = rgb_arr[inb]
    else:
        rgb_in = None

    obj_occ = rasterize_bottleneck_occ(pts_in, bmin, bmax, codec.cfg.grid)
    nx, ny, nz = codec.cfg.grid
    if n_in == 0:
        z_empty = torch.zeros((1, codec.cfg.latent_channels, nz, ny, nx), device=dev, dtype=torch.float32)
        return dict(
            z=z_empty,
            obj_occ=obj_occ,
            n_total=n_total,
            n_in_bounds=0,
            n_out_of_bounds=n_oob,
            n_sampled=0,
            empty_support=True,
            geometry_only=geometry_only,
            sample_seed=seed,
        )

    limit = codec.cfg.max_points if max_points is None else int(max_points)
    sel = sample_point_indices(n_in, limit, seed=seed)
    pts_sub = pts_in[sel]
    if geometry_only:
        # Neutral zero color input for the 6-channel encoder when no color exists.
        rgb_signed = np.zeros((len(pts_sub), 3), dtype=np.float32)
    else:
        rgb_sub = rgb_in[sel]
        rgb_signed = rgb_sub.astype(np.float32) if rgb_is_signed else rgb_u8_to_signed(rgb_sub)
        if color_transform is not None and not color_transform.is_identity:
            rgb_signed = color_transform.apply_rgb_signed_np(rgb_signed)

    pm = np.asarray(pos_mean.detach().cpu().numpy() if torch.is_tensor(pos_mean) else pos_mean, dtype=np.float32)
    ps = np.asarray(pos_std.detach().cpu().numpy() if torch.is_tensor(pos_std) else pos_std, dtype=np.float32)
    xyz_norm = ((pts_sub - pm) / ps).astype(np.float32)

    xyz_t = torch.from_numpy(xyz_norm[None]).to(dev)
    rgb_t = torch.from_numpy(rgb_signed[None]).to(dev)
    z = codec.encode_normalized(xyz_t, rgb_t, pos_mean=pm, pos_std=ps)
    return dict(
        z=z,
        obj_occ=obj_occ,
        n_total=n_total,
        n_in_bounds=n_in,
        n_out_of_bounds=n_oob,
        n_sampled=int(len(pts_sub)),
        empty_support=False,
        geometry_only=geometry_only,
        sample_seed=seed,
    )


@torch.no_grad()
def decode_object(
    codec: ObjectCodec,
    z: np.ndarray | torch.Tensor,
    *,
    occ_threshold: float = 0.0,
    max_seeds: int | None = None,
    seed_indices: torch.Tensor | None = None,
    apply_filter: bool = True,
    max_scale_m: float = DEFAULT_MAX_SCALE_M,
    min_opacity: float = DEFAULT_MIN_OPACITY,
    include_isolated_diag: bool = False,
    device: str | torch.device | None = None,
) -> dict[str, Any]:
    """Decode one latent ``[8, nz, ny, nx]`` or ``[1, 8, nz, ny, nx]`` to filtered Gaussians in model meters."""
    dev = torch.device(device) if device is not None else next(codec.parameters()).device
    z_t = torch.as_tensor(z, device=dev, dtype=torch.float32)
    raw = codec.decode_raw(
        z_t,
        occ_threshold=occ_threshold,
        max_seeds=max_seeds,
        seed_indices=seed_indices,
    )
    if apply_filter:
        out = filter_decoded_gaussians(raw, max_scale_m=max_scale_m, min_opacity=min_opacity)
    else:
        raw_count = raw["raw_count"]
        active_count = int((raw["opacity"] >= (1.0 / 255.0)).sum().item()) if raw_count else 0
        out = dict(
            xyz=raw["xyz"],
            scale=raw["scale"],
            quaternion_wxyz=raw["quaternion_wxyz"],
            opacity=raw["opacity"],
            rgb=raw["rgb"],
            raw_count=raw_count,
            kept_count=raw_count,
            active_count=active_count,
            keep_mask=torch.ones((raw_count,), device=dev, dtype=torch.bool),
            occupied_xyz=raw["occupied_xyz"],
            empty=(raw_count == 0),
        )
    if include_isolated_diag:
        iso = codec.isolated_component_mask(out["xyz"])
        removed = int(iso.sum().item())
        out["isolated_diag"] = dict(
            cell_m=0.02,
            frac=0.03,
            before_count=out["kept_count"],
            isolated_removed_count=removed,
            isolated_kept_count=out["kept_count"] - removed,
        )
    return out


def rebind_codec_workspace(
    codec: ObjectCodec,
    workspace_min_m: Sequence[float],
    workspace_max_m: Sequence[float],
) -> ObjectCodec:
    """Rebind ``ObjectCodec`` encoder, decoder, and config buffers to a new workspace box.

    Updates origin, extent, finest decoder spacing, sparse encoder voxel sizes, and
    bottleneck voxel-grid buffers in place while preserving all learned weights and
    parent position normalization statistics.
    """
    lo = np.asarray(workspace_min_m, dtype=np.float32).reshape(3)
    hi = np.asarray(workspace_max_m, dtype=np.float32).reshape(3)
    if not (np.isfinite(lo).all() and np.isfinite(hi).all()):
        raise ValueError(f"Workspace bounds must be finite 3-vectors, got lo={lo}, hi={hi}.")
    if not bool(np.all(hi > lo)):
        raise ValueError(f"Workspace max_m must strictly exceed min_m on all axes: lo={lo}, hi={hi}.")

    codec.cfg = replace(
        codec.cfg,
        x_range=(float(lo[0]), float(hi[0])),
        y_range=(float(lo[1]), float(hi[1])),
        z_range=(float(lo[2]), float(hi[2])),
    )

    vae = codec.vae
    dev = vae.bounds_min_world.device
    dt = vae.bounds_min_world.dtype
    lo_t = torch.tensor(lo, device=dev, dtype=dt)
    hi_t = torch.tensor(hi, device=dev, dtype=dt)
    ext_t = hi_t - lo_t

    with torch.no_grad():
        vae.bounds_min_world.copy_(lo_t)
        vae.bounds_max_world.copy_(hi_t)
        finest = torch.tensor(vae.grid_shapes[-1], device=dev, dtype=dt)
        vae.spacing_fine.copy_(ext_t / finest)

        enc = vae.encoder
        enc_lo = lo_t.to(device=enc.bounds_min.device, dtype=enc.bounds_min.dtype)
        enc_hi = hi_t.to(device=enc.bounds_max.device, dtype=enc.bounds_max.dtype)
        enc.bounds_min.copy_(enc_lo)
        enc.bounds_max.copy_(enc_hi)
        # enc.spatial_shape is [D, H, W] == [bz*factor, by*factor, bx*factor]
        d_in, h_in, w_in = (int(v) for v in enc.spatial_shape)
        in_shape_xyz = torch.tensor([w_in, h_in, d_in], device=enc.voxel_sizes.device, dtype=enc.voxel_sizes.dtype)
        enc.voxel_sizes.copy_(
            (enc_hi - enc_lo).to(device=enc.voxel_sizes.device, dtype=enc.voxel_sizes.dtype) / in_shape_xyz
        )

        vg = vae.voxel_grid
        vg_dev = vg.bounds_min.device
        vg_dt = vg.bounds_min.dtype
        vg_lo = lo_t.to(device=vg_dev, dtype=vg_dt)
        vg_hi = hi_t.to(device=vg_dev, dtype=vg_dt)
        vg.bounds_min.copy_(vg_lo)
        vg.bounds_max.copy_(vg_hi)
        vg_dims = torch.tensor([vg.nx, vg.ny, vg.nz], device=vg_dev, dtype=vg_dt)
        vg_spacing = (vg_hi - vg_lo) / vg_dims
        vg.spacing.copy_(vg_spacing)
        dx, dy, dz = (float(v) for v in vg_spacing.detach().cpu().tolist())
        cx = torch.linspace(float(lo[0]) + dx / 2.0, float(hi[0]) - dx / 2.0, vg.nx, device=vg_dev, dtype=vg_dt)
        cy = torch.linspace(float(lo[1]) + dy / 2.0, float(hi[1]) - dy / 2.0, vg.ny, device=vg_dev, dtype=vg_dt)
        cz = torch.linspace(float(lo[2]) + dz / 2.0, float(hi[2]) - dz / 2.0, vg.nz, device=vg_dev, dtype=vg_dt)
        centers = torch.stack(torch.meshgrid(cx, cy, cz, indexing="ij"), dim=-1)
        vg.centers.copy_(centers)
        vg.centers_flat.copy_(centers.reshape(-1, 3))

    return codec


def load_object_codec_checkpoint(
    path: str | Path,
    *,
    device: str | torch.device = "cuda",
    workspace_min_m: Sequence[float] | None = None,
    workspace_max_m: Sequence[float] | None = None,
) -> tuple[ObjectCodec, np.ndarray, np.ndarray, dict[str, Any]]:
    """Load an object-codec checkpoint using restricted ``weights_only=True`` loading.

    When both ``workspace_min_m`` and ``workspace_max_m`` are explicitly supplied,
    rebinds the encoder and decoder workspace buffers after loading weights while
    keeping the parent checkpoint's ``pos_mean`` and ``pos_std`` unchanged.
    """
    if (workspace_min_m is None) != (workspace_max_m is None):
        raise ValueError("Both workspace_min_m and workspace_max_m must be provided together.")
    ck = torch.load(Path(path), map_location="cpu", weights_only=True)
    cfg = CodecConfig.from_dict(ck["codec_config"])
    codec = build_object_codec(cfg, device=device)
    codec.vae.load_state_dict(ck["model_state_dict"])
    codec.head.load_state_dict(ck["seed_head_state_dict"])
    if workspace_min_m is not None and workspace_max_m is not None:
        rebind_codec_workspace(codec, workspace_min_m, workspace_max_m)
    codec.eval()
    pos_mean = np.asarray(ck["pos_mean"], dtype=np.float32)
    pos_std = np.asarray(ck["pos_std"], dtype=np.float32)
    return codec, pos_mean, pos_std, ck
