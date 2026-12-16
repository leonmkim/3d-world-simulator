"""View-support filtering, pixel-level unknown masking, and object visibility monitoring.

Implements both candidate rules for missing and partial object masks during autoencoder
rendering supervision without modifying any released upstream file (``models/gsplat_render_loss.py``)
or ``baseline/episode.py``:

- **Per-frame, per-camera support (computed at reading time strictly from same-frame data):**
  - ``object_inside``: share of the same-frame fused in-bounds cloud projecting into the camera crop.
  - ``mask_coverage``: share of those (unoccluded) projected points lying on the object mask
    dilated by ``coverage_dilate_px`` pixels (default ``5``).
  - ``unknown`` pixel mask: the cloud's projection (all points with ``z > near_plane``, regardless
    of occlusion depth), dilated by ``unknown_dilate_px`` and morphologically closed by
    ``unknown_close_px`` to fill surface pinholes without filling true background loops, minus the
    object mask, plus the existing exclusion mask (``~view.valid_mask``).

- **Rule A (``views``):** views with ``object_inside > inside_min`` and
  ``mask_coverage < coverage_min`` are excluded from the rendering loss. Views into which the
  object does not project (``object_inside <= inside_min``) remain usable as truly empty views.
  If fewer than ``render_views_per_step`` usable views remain, all remaining usable views are used
  without repetition; if zero usable views remain, the frame trains only the geometric terms and
  records ``render_skipped_no_usable_views=True``.

- **Rule B (``pixels``):** ``unknown`` pixels are excluded from every image loss term (color L1,
  dilated foreground band via ``band_outside_valid=False``, structural SSIM, perceptual VGG16
  LPIPS, and depth). For windowed terms (SSIM and LPIPS), excluded pixels in each image are
  replaced with a detached smooth pull-push continuation of THAT image's own valid pixels
  (``rendered`` filled from ``rendered``, ``target`` filled from ``target`` via
  ``torch.where(valid, img, fill_detached)``), preventing artificial boundary edges while
  guaranteeing **exact zero gradient** on opacity and color from any excluded pixel.

- **``both``:** applies Rule A and Rule B together.
- **``none``:** bypasses view-support filtering and masking completely (bit-identical to ``main``).

- **``ObjectVisibilityMonitor``:** evaluates fixed per-recording/per-object frames at every
  validation and every ``monitor_every_updates`` (default ``250``) updates, recording kept
  particles, median and maximum opacity, voxel IoU, and silhouette overlap and coverage on
  supported views, and emitting a clear ``WARNING`` when an object with intact geometry has fewer
  than 10% of its particles visible or rendered overlap/coverage below 10%.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any, Sequence

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from baseline.codec import (
    DEFAULT_MAX_SCALE_M,
    DEFAULT_MIN_OPACITY,
    ObjectCodec,
)
from baseline.episode import EpisodeReader, RenderView, _decode_png_mask
from baseline.points_reconstruct import decode_tight_crop_arrays
from models.gsplat_render_loss import (
    LPIPS_BATCHED,
    _dilate,
    concat_gaussians,
    depth_composite,
    gripper_crop_items,
    gripper_crop_lpips,
    gripper_weight_map,
    lpips_batched,
    lpips_masked_loss,
    render_gaussians,
    render_l1_loss,
    ssim_masked_loss,
)
from models.losses import compute_occupancy_targets

if TYPE_CHECKING:
    from baseline.train_codec import FastEpisodeLoader, ObjectEpisodeDataset

VALID_VIEW_SUPPORT_RULES = frozenset({"none", "views", "pixels", "both"})
VALID_SUPPORT_MODES = frozenset({"legacy", "carbon"})

SUPERVISION_RECIPE_DEFAULT = "default"
SUPERVISION_RECIPE_REMEDY_G = "remedy_g"
VALID_SUPERVISION_RECIPES = frozenset({SUPERVISION_RECIPE_DEFAULT, SUPERVISION_RECIPE_REMEDY_G})

REMEDY_G_SUPPORT_MODE = "carbon"
REMEDY_G_VIEW_SUPPORT_RULE = "both"
REMEDY_G_OBJ_BAND_PX = 0
REMEDY_G_OBJ_ALPHA = 9.0  # object pixel weight = 1 + 9 = 10, rim weight = 1 (band 0)

DEFAULT_SUPPORT_MODE = "legacy"
DEFAULT_SUPPORT_INSIDE_MIN = 0.02
DEFAULT_SUPPORT_COVERAGE_MIN = 0.02
DEFAULT_SUPPORT_COVERAGE_DILATE_PX = 5
DEFAULT_SUPPORT_UNKNOWN_DILATE_PX = 4
DEFAULT_SUPPORT_UNKNOWN_CLOSE_PX = 4
DEFAULT_SUPPORT_NEAR_PLANE = 0.02
DEFAULT_SUPPORT_STATS_MAX_POINTS = 25_000
DEFAULT_SUPPORT_UNKNOWN_MAX_POINTS = 100_000

# Carbon section 1 exact parameters (vote_r1.final.md):
CARBON_VOXEL_CELL_M = 0.005
CARBON_MIN_NBR_POINTS = 5
CARBON_MIN_HIT_PIXELS = 16
CARBON_NEAR_PLANE_M = 0.05
CARBON_COVERAGE_MIN = 0.05
CARBON_COVERAGE_DILATE_K = 5
CARBON_UNKNOWN_DILATE_K = 7

DEFAULT_MONITOR_EVERY_UPDATES = 250
DEFAULT_MONITOR_MAX_RECORDINGS = 64
DEFAULT_MONITOR_MAX_VIEWS_PER_FRAME = 4
DEFAULT_MONITOR_GEOM_IOU_MIN = 0.20
DEFAULT_MONITOR_VISIBLE_FRAC_WARN = 0.10
DEFAULT_MONITOR_OVERLAP_WARN = 0.10
DEFAULT_MONITOR_COVERAGE_WARN = 0.10


def resolve_supervision_recipe_args(
    *,
    supervision_recipe: str = SUPERVISION_RECIPE_DEFAULT,
    view_support_rule: str | None = None,
    support_mode: str | None = None,
    render_obj_band_px: int | None = None,
    render_obj_alpha: float | None = None,
    render_area_balance: bool = False,
    monitor_every_updates: int | None = None,
    default_obj_band_px: int = 10,
    default_obj_alpha: float = 9.0,
) -> dict[str, Any]:
    """Resolve CLI/caller supervision options against a named supervision recipe.

    - ``default`` preserves legacy behavior (``view_support_rule="none"``, ``support_mode="legacy"``,
      ``render_obj_band_px=10``, ``render_obj_alpha=9.0``, ``render_area_balance=False``).
    - ``remedy_g`` sets Variant G exactly (``support_mode="carbon"``, ``view_support_rule="both"``,
      ``render_obj_band_px=0``, ``render_obj_alpha=9.0`` [object weight 10, rim weight 1],
      ``render_area_balance=False``, visibility monitor active by default at 250 updates) and
      refuses contradictory explicit flags.
    """
    if supervision_recipe not in VALID_SUPERVISION_RECIPES:
        raise ValueError(
            f"Unsupported supervision_recipe={supervision_recipe!r}; expected one of {sorted(VALID_SUPERVISION_RECIPES)}."
        )
    if supervision_recipe == SUPERVISION_RECIPE_REMEDY_G:
        if render_area_balance:
            raise ValueError(
                "Supervision recipe 'remedy_g' keeps area-balanced weighting off; do not pass --render-area-balance."
            )
        if view_support_rule is not None and view_support_rule != REMEDY_G_VIEW_SUPPORT_RULE:
            raise ValueError(
                f"Supervision recipe 'remedy_g' requires view_support_rule={REMEDY_G_VIEW_SUPPORT_RULE!r}, "
                f"got {view_support_rule!r}."
            )
        if support_mode is not None and support_mode != REMEDY_G_SUPPORT_MODE:
            raise ValueError(
                f"Supervision recipe 'remedy_g' requires support_mode={REMEDY_G_SUPPORT_MODE!r}, got {support_mode!r}."
            )
        if render_obj_band_px is not None and int(render_obj_band_px) != REMEDY_G_OBJ_BAND_PX:
            raise ValueError(
                f"Supervision recipe 'remedy_g' requires render_obj_band_px={REMEDY_G_OBJ_BAND_PX}, "
                f"got {render_obj_band_px}."
            )
        if render_obj_alpha is not None and abs(float(render_obj_alpha) - REMEDY_G_OBJ_ALPHA) > 1e-6:
            raise ValueError(
                f"Supervision recipe 'remedy_g' requires render_obj_alpha={REMEDY_G_OBJ_ALPHA} (object weight 10), "
                f"got {render_obj_alpha}."
            )
        if monitor_every_updates is not None and int(monitor_every_updates) < 0:
            raise ValueError(
                f"Supervision recipe 'remedy_g' requires the visibility monitor to stay enabled "
                f"(monitor_every_updates >= 0), got {monitor_every_updates}."
            )
        return {
            "supervision_recipe": SUPERVISION_RECIPE_REMEDY_G,
            "view_support_rule": REMEDY_G_VIEW_SUPPORT_RULE,
            "support_mode": REMEDY_G_SUPPORT_MODE,
            "render_obj_band_px": REMEDY_G_OBJ_BAND_PX,
            "render_obj_alpha": REMEDY_G_OBJ_ALPHA,
            "render_area_balance": False,
            "monitor_every_updates": (
                DEFAULT_MONITOR_EVERY_UPDATES if monitor_every_updates is None else int(monitor_every_updates)
            ),
        }

    return {
        "supervision_recipe": SUPERVISION_RECIPE_DEFAULT,
        "view_support_rule": "none" if view_support_rule is None else str(view_support_rule),
        "support_mode": DEFAULT_SUPPORT_MODE if support_mode is None else str(support_mode),
        "render_obj_band_px": int(default_obj_band_px) if render_obj_band_px is None else int(render_obj_band_px),
        "render_obj_alpha": float(default_obj_alpha) if render_obj_alpha is None else float(render_obj_alpha),
        "render_area_balance": bool(render_area_balance),
        "monitor_every_updates": (
            DEFAULT_MONITOR_EVERY_UPDATES if monitor_every_updates is None else int(monitor_every_updates)
        ),
    }


@dataclass(frozen=True)
class ViewSupportConfig:
    """Configuration for view-support filtering (Rule A) and unknown-pixel masking (Rule B)."""

    rule: str = "none"
    mode: str = DEFAULT_SUPPORT_MODE
    inside_min: float = DEFAULT_SUPPORT_INSIDE_MIN
    coverage_min: float = DEFAULT_SUPPORT_COVERAGE_MIN
    coverage_dilate_px: int = DEFAULT_SUPPORT_COVERAGE_DILATE_PX
    unknown_dilate_px: int = DEFAULT_SUPPORT_UNKNOWN_DILATE_PX
    unknown_close_px: int = DEFAULT_SUPPORT_UNKNOWN_CLOSE_PX
    near_plane: float = DEFAULT_SUPPORT_NEAR_PLANE
    voxel_cell_m: float = CARBON_VOXEL_CELL_M
    min_nbr_points: int = CARBON_MIN_NBR_POINTS
    min_hit_pixels: int = CARBON_MIN_HIT_PIXELS
    carbon_near_plane: float = CARBON_NEAR_PLANE_M
    carbon_coverage_min: float = CARBON_COVERAGE_MIN
    carbon_coverage_dilate_k: int = CARBON_COVERAGE_DILATE_K
    carbon_unknown_dilate_k: int = CARBON_UNKNOWN_DILATE_K

    def __post_init__(self) -> None:
        if self.rule not in VALID_VIEW_SUPPORT_RULES:
            raise ValueError(
                f"Invalid view_support_rule={self.rule!r}; expected one of {sorted(VALID_VIEW_SUPPORT_RULES)}."
            )
        if self.mode not in VALID_SUPPORT_MODES:
            raise ValueError(
                f"Invalid support_mode={self.mode!r}; expected one of {sorted(VALID_SUPPORT_MODES)}."
            )
        if not (0.0 <= float(self.inside_min) <= 1.0):
            raise ValueError(f"support_inside_min must be in [0, 1], got {self.inside_min}.")
        if not (0.0 <= float(self.coverage_min) <= 1.0):
            raise ValueError(f"support_coverage_min must be in [0, 1], got {self.coverage_min}.")
        if int(self.coverage_dilate_px) < 0:
            raise ValueError(f"support_coverage_dilate_px must be >= 0, got {self.coverage_dilate_px}.")
        if int(self.unknown_dilate_px) < 0:
            raise ValueError(f"support_unknown_dilate_px must be >= 0, got {self.unknown_dilate_px}.")
        if int(self.unknown_close_px) < 0:
            raise ValueError(f"support_unknown_close_px must be >= 0, got {self.unknown_close_px}.")
        if float(self.near_plane) <= 0.0:
            raise ValueError(f"support_near_plane must be > 0, got {self.near_plane}.")

    @property
    def active(self) -> bool:
        return self.rule != "none"

    @property
    def filter_views(self) -> bool:
        return self.rule in ("views", "both")

    @property
    def mask_pixels(self) -> bool:
        return self.rule in ("pixels", "both")

    def cache_key(self) -> tuple[Any, ...]:
        if self.mode == "carbon":
            return (
                "carbon",
                round(float(self.voxel_cell_m), 6),
                int(self.min_nbr_points),
                int(self.min_hit_pixels),
                round(float(self.carbon_near_plane), 6),
                round(float(self.carbon_coverage_min), 6),
                int(self.carbon_coverage_dilate_k),
            )
        return (
            "legacy",
            round(float(self.inside_min), 6),
            round(float(self.coverage_min), 6),
            int(self.coverage_dilate_px),
            round(float(self.near_plane), 6),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule": self.rule,
            "mode": self.mode,
            "inside_min": float(self.inside_min),
            "coverage_min": float(self.coverage_min),
            "coverage_dilate_px": int(self.coverage_dilate_px),
            "unknown_dilate_px": int(self.unknown_dilate_px),
            "unknown_close_px": int(self.unknown_close_px),
            "near_plane": float(self.near_plane),
            "voxel_cell_m": float(self.voxel_cell_m),
            "min_nbr_points": int(self.min_nbr_points),
            "min_hit_pixels": int(self.min_hit_pixels),
            "carbon_near_plane": float(self.carbon_near_plane),
            "carbon_coverage_min": float(self.carbon_coverage_min),
            "carbon_coverage_dilate_k": int(self.carbon_coverage_dilate_k),
            "carbon_unknown_dilate_k": int(self.carbon_unknown_dilate_k),
        }


@dataclass(frozen=True)
class ViewSupportStats:
    """Per-frame, per-camera object visibility and mask-coverage statistics."""

    cam_index: int
    object_inside: float
    mask_coverage: float
    usable: bool
    n_points_total: int
    n_points_inside: int
    n_points_unoccluded_inside: int


_KERNEL_CACHE: dict[int, np.ndarray] = {}
_SQ_KERNEL_CACHE: dict[int, np.ndarray] = {}


def _ellipse_kernel(radius_px: int) -> np.ndarray:
    r = int(radius_px)
    k = _KERNEL_CACHE.get(r)
    if k is None:
        sz = 2 * r + 1
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (sz, sz))
        _KERNEL_CACHE[r] = k
    return k


def _square_kernel(size_px: int) -> np.ndarray:
    s = int(size_px)
    k = _SQ_KERNEL_CACHE.get(s)
    if k is None:
        k = np.ones((s, s), dtype=np.uint8)
        _SQ_KERNEL_CACHE[s] = k
    return k


def filter_cloud_cells_3d(
    xyz_model: np.ndarray,
    *,
    cell_m: float = CARBON_VOXEL_CELL_M,
    min_nbr_points: int = CARBON_MIN_NBR_POINTS,
) -> np.ndarray:
    """Carbon section 1 3D support filter: bin into ``cell_m`` (5 mm) cells and keep occupied
    cells whose 3x3x3 (15 mm) neighborhood contains at least ``min_nbr_points`` (5) points.

    Returns ``(M, 3)`` float32 centers of kept cells in simulator meters.
    """
    xyz = np.asarray(xyz_model, dtype=np.float32)
    if xyz.ndim != 2 or xyz.shape[0] == 0:
        return np.zeros((0, 3), dtype=np.float32)
    finite = np.all(np.isfinite(xyz), axis=1)
    if not np.all(finite):
        xyz = xyz[finite]
    if xyz.shape[0] == 0:
        return np.zeros((0, 3), dtype=np.float32)

    inv_cell = np.float32(1.0 / float(cell_m))
    ijk = np.floor(xyz * inv_cell).astype(np.int32)
    mins = ijk.min(axis=0)
    rel = ijk - mins
    spans = rel.max(axis=0) + 1
    nx, ny, nz = int(spans[0]), int(spans[1]), int(spans[2])

    # Guard against pathological out-of-workspace clouds (should not happen for in-bounds clouds).
    if nx * ny * nz <= 64_000_000:
        lin = (rel[:, 0] * ny + rel[:, 1]) * nz + rel[:, 2]
        counts = np.bincount(lin, minlength=nx * ny * nz).reshape(nx, ny, nz)
        pad = np.pad(counts, ((1, 1), (1, 1), (1, 1)), mode="constant")
        s0 = pad[:-2, :, :] + pad[1:-1, :, :] + pad[2:, :, :]
        s1 = s0[:, :-2, :] + s0[:, 1:-1, :] + s0[:, 2:, :]
        nbr = s1[:, :, :-2] + s1[:, :, 1:-1] + s1[:, :, 2:]
        keep = (counts > 0) & (nbr >= int(min_nbr_points))
        ki, kj, kk = np.nonzero(keep)
        if ki.size == 0:
            return np.zeros((0, 3), dtype=np.float32)
        kept_ijk = np.stack([ki, kj, kk], axis=1).astype(np.float32) + mins.astype(np.float32)
        return (kept_ijk + np.float32(0.5)) * np.float32(cell_m)

    # Sparse fallback for huge unbounded spans
    uniq, cnts = np.unique(ijk, axis=0, return_counts=True)
    cmap = {(int(r[0]), int(r[1]), int(r[2])): int(c) for r, c in zip(uniq, cnts)}
    kept = []
    for (cx, cy, cz) in cmap:
        total = 0
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    total += cmap.get((cx + dx, cy + dy, cz + dz), 0)
        if total >= int(min_nbr_points):
            kept.append((cx, cy, cz))
    if not kept:
        return np.zeros((0, 3), dtype=np.float32)
    return (np.asarray(kept, dtype=np.float32) + np.float32(0.5)) * np.float32(cell_m)


def project_cloud_to_view(
    xyz_model: np.ndarray,
    viewmat_model: np.ndarray,
    K_crop: np.ndarray,
    height: int,
    width: int,
    *,
    near_plane: float = DEFAULT_SUPPORT_NEAR_PLANE,
    max_points: int | None = None,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Project simulator-frame points into a camera crop (pure element-wise float32, thread-safe).

    All points in front of ``near_plane`` project regardless of self-occlusion depth (a silhouette
    does not depend on depth). When ``max_points`` is set and ``len(xyz_model) > max_points``,
    a deterministic uniform stride ``xyz[::step]`` is used so 600k+ point clouds stay within
    milliseconds per frame identically across slow and fast loaders.
    Returns ``(u_inside, v_inside, n_total)`` as int32 pixel indices.
    """
    xyz_arr = np.asarray(xyz_model, dtype=np.float32)
    if xyz_arr.ndim != 2 or xyz_arr.shape[0] == 0:
        empty = np.zeros((0,), dtype=np.int32)
        return empty, empty, 0
    if max_points is not None and int(max_points) > 0 and xyz_arr.shape[0] > int(max_points):
        step = max(1, xyz_arr.shape[0] // int(max_points))
        xyz = xyz_arr[::step]
    else:
        xyz = xyz_arr
    vm = np.asarray(viewmat_model, dtype=np.float32)
    K = np.asarray(K_crop, dtype=np.float32)

    x, y, z = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    xc = vm[0, 0] * x + vm[0, 1] * y + vm[0, 2] * z + vm[0, 3]
    yc = vm[1, 0] * x + vm[1, 1] * y + vm[1, 2] * z + vm[1, 3]
    zc = vm[2, 0] * x + vm[2, 1] * y + vm[2, 2] * z + vm[2, 3]

    front = zc > np.float32(near_plane)
    n_total = int(xyz.shape[0])
    if not np.any(front):
        empty = np.zeros((0,), dtype=np.int32)
        return empty, empty, n_total

    xf, yf, zf = xc[front], yc[front], zc[front]
    inv_z = np.float32(1.0) / zf
    u = np.round(K[0, 0] * xf * inv_z + K[0, 2]).astype(np.int32)
    v = np.round(K[1, 1] * yf * inv_z + K[1, 2]).astype(np.int32)
    ins = (u >= 0) & (u < int(width)) & (v >= 0) & (v < int(height))
    return u[ins], v[ins], n_total


def compute_view_support_stats(
    *,
    cam_index: int,
    xyz_model: np.ndarray,
    viewmat_model: np.ndarray,
    K_crop: np.ndarray,
    height: int,
    width: int,
    object_mask: np.ndarray | None,
    ignore_mask: np.ndarray | None,
    cfg: ViewSupportConfig,
    precomputed_cell_centers: np.ndarray | None = None,
) -> ViewSupportStats:
    """Compute ``object_inside``, ``mask_coverage``, and Rule A usability for one camera."""
    if cfg.mode == "carbon":
        centers = (
            precomputed_cell_centers
            if precomputed_cell_centers is not None
            else filter_cloud_cells_3d(
                xyz_model,
                cell_m=cfg.voxel_cell_m,
                min_nbr_points=cfg.min_nbr_points,
            )
        )
        u_in, v_in, n_total = project_cloud_to_view(
            centers,
            viewmat_model,
            K_crop,
            height,
            width,
            near_plane=cfg.carbon_near_plane,
            max_points=None,
        )
        H, W = int(height), int(width)
        P_v = np.zeros((H, W), dtype=bool)
        if len(u_in) > 0:
            P_v[v_in, u_in] = True
        n_hit = int(P_v.sum())
        object_inside = (float(n_hit) / float(max(H * W, 1)))

        if n_hit < int(cfg.min_hit_pixels):
            # Truly empty view (< 16 hit pixels): stays usable.
            return ViewSupportStats(
                cam_index=int(cam_index),
                object_inside=object_inside,
                mask_coverage=1.0,
                usable=True,
                n_points_total=n_total,
                n_points_inside=n_hit,
                n_points_unoccluded_inside=n_hit,
            )

        if object_mask is None:
            mask_coverage = 1.0
            usable = True
        elif not bool(object_mask.any()):
            mask_coverage = 0.0
            usable = False
        else:
            obj_u8 = object_mask.astype(np.uint8)
            if int(cfg.carbon_coverage_dilate_k) > 1:
                obj_dil = cv2.dilate(obj_u8, _square_kernel(cfg.carbon_coverage_dilate_k)) > 0
            else:
                obj_dil = object_mask.astype(bool)
            covered = int((P_v & obj_dil).sum())
            mask_coverage = float(covered) / float(n_hit)
            usable = mask_coverage >= float(cfg.carbon_coverage_min)

        return ViewSupportStats(
            cam_index=int(cam_index),
            object_inside=object_inside,
            mask_coverage=mask_coverage,
            usable=usable,
            n_points_total=n_total,
            n_points_inside=n_hit,
            n_points_unoccluded_inside=n_hit,
        )

    u_in, v_in, n_total = project_cloud_to_view(
        xyz_model,
        viewmat_model,
        K_crop,
        height,
        width,
        near_plane=cfg.near_plane,
        max_points=DEFAULT_SUPPORT_STATS_MAX_POINTS,
    )
    n_inside = int(len(u_in))
    object_inside = (float(n_inside) / float(n_total)) if n_total > 0 else 0.0

    if n_inside == 0:
        # Object does not project into this crop: stays usable as a truly empty view.
        return ViewSupportStats(
            cam_index=int(cam_index),
            object_inside=0.0,
            mask_coverage=1.0,
            usable=True,
            n_points_total=n_total,
            n_points_inside=0,
            n_points_unoccluded_inside=0,
        )

    if ignore_mask is not None and bool(ignore_mask.any()):
        # Robot-occluded points are already explained by ignore_mask; evaluate mask coverage
        # over unoccluded projected points (taking object_mask precedence over ignore_mask).
        if object_mask is not None:
            eff_ign = ignore_mask & (~object_mask)
        else:
            eff_ign = ignore_mask
        keep = ~eff_ign[v_in, u_in]
        u_eval, v_eval = u_in[keep], v_in[keep]
    else:
        u_eval, v_eval = u_in, v_in

    n_unocc = int(len(u_eval))
    if n_unocc == 0 or object_mask is None:
        mask_coverage = 1.0
    elif not bool(object_mask.any()):
        mask_coverage = 0.0
    else:
        obj_u8 = object_mask.astype(np.uint8)
        if cfg.coverage_dilate_px > 0:
            obj_dil = cv2.dilate(obj_u8, _ellipse_kernel(cfg.coverage_dilate_px))
        else:
            obj_dil = obj_u8
        mask_coverage = float((obj_dil[v_eval, u_eval] > 0).mean())

    # Rule A: unusable iff object projects into the crop (> inside_min) AND mask coverage < coverage_min.
    usable = not (object_inside > float(cfg.inside_min) and mask_coverage < float(cfg.coverage_min))
    return ViewSupportStats(
        cam_index=int(cam_index),
        object_inside=object_inside,
        mask_coverage=mask_coverage,
        usable=usable,
        n_points_total=n_total,
        n_points_inside=n_inside,
        n_points_unoccluded_inside=n_unocc,
    )


def compute_frame_view_support_from_views(
    render_views: Sequence[RenderView],
    xyz_model: np.ndarray,
    cfg: ViewSupportConfig,
) -> list[ViewSupportStats]:
    """Compute per-camera support statistics from already-decoded ``RenderView`` objects."""
    centers = (
        filter_cloud_cells_3d(xyz_model, cell_m=cfg.voxel_cell_m, min_nbr_points=cfg.min_nbr_points)
        if cfg.mode == "carbon"
        else None
    )
    return [
        compute_view_support_stats(
            cam_index=v.cam_index,
            xyz_model=xyz_model,
            viewmat_model=v.viewmat_model,
            K_crop=v.K_crop,
            height=v.height,
            width=v.width,
            object_mask=v.object_mask,
            ignore_mask=v.ignore_mask,
            cfg=cfg,
            precomputed_cell_centers=centers,
        )
        for v in render_views
    ]


def compute_frame_view_support_from_reader(
    reader: EpisodeReader,
    slot: int,
    xyz_model: np.ndarray,
    avail_cams: Sequence[int],
    cfg: ViewSupportConfig,
    *,
    decode_pool: ThreadPoolExecutor | None = None,
) -> list[ViewSupportStats]:
    """Fast-path per-camera support from ``EpisodeReader`` reading ONLY tiny mask PNGs (no RGB/depth)."""
    if not avail_cams or not reader.has_images:
        return []
    assert reader.crop_xyxy is not None and reader._k_crops is not None

    centers = (
        filter_cloud_cells_3d(xyz_model, cell_m=cfg.voxel_cell_m, min_nbr_points=cfg.min_nbr_points)
        if cfg.mode == "carbon"
        else None
    )

    raw_masks: list[tuple[int, np.ndarray | None, np.ndarray | None, np.ndarray | None]] = []
    with reader._io_lock:
        obj_ds = reader._file["images/object_png"] if reader._has_obj_png else None
        ign_ds = reader._file["images/ignore_png"] if reader._has_ignore_png else None
        tight_ds = reader._file["images/tight_crop_xyxy"] if getattr(reader, "_has_tight_crop", False) else None
        for v in avail_cams:
            vi = int(v)
            tight_xyxy = np.asarray(tight_ds[slot, vi], dtype=np.int32) if tight_ds is not None else None
            obj_raw = np.asarray(obj_ds[slot, vi], dtype=np.uint8) if obj_ds is not None else None
            ign_raw = np.asarray(ign_ds[slot, vi], dtype=np.uint8) if ign_ds is not None else None
            raw_masks.append((vi, obj_raw, ign_raw, tight_xyxy))

    def _eval_one(item: tuple[int, np.ndarray | None, np.ndarray | None, np.ndarray | None]) -> ViewSupportStats:
        vi, obj_raw, ign_raw, tight_xyxy = item
        crop = reader.crop_xyxy[vi]
        x0, y0, x1, y1 = (int(c) for c in crop)
        full_h, full_w = int(reader.image_size_hw[vi, 0]), int(reader.image_size_hw[vi, 1])
        K_crop, wc, hc = reader._k_crops[vi]

        obj_mask: np.ndarray | None = None
        if obj_raw is not None:
            if tight_xyxy is not None:
                _, _, obj_mask = decode_tight_crop_arrays(
                    crop_hw=(hc, wc),
                    tight_xyxy=tight_xyxy,
                    depth_png=None,
                    obj_png=obj_raw,
                    rgb_png=None,
                )
            else:
                obj_mask = _decode_png_mask(obj_raw, (hc, wc))

        ignore_crop: np.ndarray | None = None
        if ign_raw is not None:
            if ign_raw.size > 0:
                ign_full = _decode_png_mask(ign_raw, (full_h, full_w))
                ignore_crop = np.ascontiguousarray(ign_full[y0:y1, x0:x1])
            else:
                ignore_crop = np.zeros((hc, wc), dtype=bool)

        return compute_view_support_stats(
            cam_index=vi,
            xyz_model=xyz_model,
            viewmat_model=reader.camera_T_model[vi],
            K_crop=K_crop,
            height=hc,
            width=wc,
            object_mask=obj_mask,
            ignore_mask=ignore_crop,
            cfg=cfg,
            precomputed_cell_centers=centers,
        )

    if decode_pool is not None and len(raw_masks) > 1:
        return list(decode_pool.map(_eval_one, raw_masks))
    return [_eval_one(item) for item in raw_masks]


def select_usable_view_positions(
    supports: Sequence[ViewSupportStats],
    *,
    render_views_per_step: int | None,
    view_draw_seed: int | None,
    coupled_permutation: bool = False,
) -> tuple[list[int], int, bool]:
    """Draw up to ``render_views_per_step`` usable view positions under Rule A without repetition.

    Returns ``(chosen_positions, n_usable_views, adapted)`` where positions index ``supports``.
    When ``coupled_permutation=True``, draws a single permutation over all ``len(supports)`` views
    and takes the first ``render_views_per_step`` usable positions in that permutation order, so
    filtered and unfiltered arms share identical view draws wherever the rule allows.
    """
    usable_set = {i for i, s in enumerate(supports) if s.usable}
    usable_pos = sorted(usable_set)
    n_usable = len(usable_pos)
    if n_usable == 0:
        return [], 0, False
    if render_views_per_step is None or int(render_views_per_step) <= 0 or int(render_views_per_step) >= n_usable:
        return list(usable_pos), n_usable, False
    rng = np.random.default_rng(view_draw_seed)
    if coupled_permutation:
        perm = rng.permutation(len(supports))
        pick = [int(i) for i in perm if int(i) in usable_set][: int(render_views_per_step)]
        return sorted(pick), n_usable, True
    pick = sorted(int(j) for j in rng.choice(n_usable, size=int(render_views_per_step), replace=False))
    return [usable_pos[j] for j in pick], n_usable, True


def compute_unknown_pixel_mask(
    view: RenderView,
    xyz_model: np.ndarray,
    cfg: ViewSupportConfig,
    *,
    precomputed_cell_centers: np.ndarray | None = None,
) -> np.ndarray:
    """Compute the Rule B ``unknown`` pixel mask ``bool (H, W)`` for one camera crop."""
    H, W = int(view.height), int(view.width)
    if cfg.mode == "carbon":
        centers = (
            precomputed_cell_centers
            if precomputed_cell_centers is not None
            else filter_cloud_cells_3d(
                xyz_model,
                cell_m=cfg.voxel_cell_m,
                min_nbr_points=cfg.min_nbr_points,
            )
        )
        u_in, v_in, _ = project_cloud_to_view(
            centers,
            view.viewmat_model,
            view.K_crop,
            H,
            W,
            near_plane=cfg.carbon_near_plane,
            max_points=None,
        )
        proj = np.zeros((H, W), dtype=np.uint8)
        if len(u_in) > 0:
            proj[v_in, u_in] = 1
            if int(cfg.carbon_unknown_dilate_k) > 1:
                proj = cv2.dilate(proj, _square_kernel(cfg.carbon_unknown_dilate_k))
        proj_bool = proj > 0
        existing_excl = ~view.valid_mask
        if view.object_mask is not None:
            om = view.object_mask.astype(bool)
            unknown = (proj_bool | existing_excl) & (~om)
        else:
            unknown = proj_bool | existing_excl
        return np.ascontiguousarray(unknown)

    u_in, v_in, _ = project_cloud_to_view(
        xyz_model,
        view.viewmat_model,
        view.K_crop,
        H,
        W,
        near_plane=cfg.near_plane,
        max_points=DEFAULT_SUPPORT_UNKNOWN_MAX_POINTS,
    )
    proj = np.zeros((H, W), dtype=np.uint8)
    if len(u_in) > 0:
        proj[v_in, u_in] = 1
        if cfg.unknown_dilate_px > 0:
            proj = cv2.dilate(proj, _ellipse_kernel(cfg.unknown_dilate_px))
        if cfg.unknown_close_px > 0:
            proj = cv2.morphologyEx(proj, cv2.MORPH_CLOSE, _ellipse_kernel(cfg.unknown_close_px))

    proj_bool = proj > 0
    if view.object_mask is not None:
        unmasked_proj = proj_bool & (~view.object_mask)
    else:
        unmasked_proj = proj_bool
    existing_excl = ~view.valid_mask
    return np.ascontiguousarray(unmasked_proj | existing_excl)


@torch.no_grad()
def inpaint_unknown_detached(
    img: torch.Tensor,
    valid_mask: torch.Tensor,
    *,
    levels: int = 5,
) -> torch.Tensor:
    """Smooth detached pull-push continuation of valid pixels in ``img`` into ``~valid_mask``.

    Applied independently to ``rendered`` and ``target`` before windowed rendering terms (SSIM and
    VGG16 LPIPS) so replacing excluded pixels in each image with its own detached continuation:
    1. Prevents artificial boundary jumps in either image when render and target disagree near a mask cut;
    2. Preserves continuity on each image's valid side; and
    3. Guarantees identically zero gradient from excluded pixels into rendered opacity/RGB.
    """
    valid = valid_mask.bool()
    if bool(valid.all()):
        return img.detach()
    if not bool(valid.any()):
        return torch.zeros_like(img).detach()

    x0 = img.detach().float().permute(0, 3, 1, 2)  # (B, C, H, W)
    m0 = valid.float().unsqueeze(1)  # (B, 1, H, W)
    num_pyr = [x0 * m0]
    den_pyr = [m0]
    for _ in range(int(levels)):
        h, w = num_pyr[-1].shape[-2:]
        if min(h, w) <= 2:
            break
        ph, pw = h & 1, w & 1
        n_in = F.pad(num_pyr[-1], (0, pw, 0, ph)) if (ph or pw) else num_pyr[-1]
        d_in = F.pad(den_pyr[-1], (0, pw, 0, ph)) if (ph or pw) else den_pyr[-1]
        num_pyr.append(F.avg_pool2d(n_in, kernel_size=2, stride=2))
        den_pyr.append(F.avg_pool2d(d_in, kernel_size=2, stride=2))

    global_mean = (x0 * m0).sum(dim=(2, 3), keepdim=True) / m0.sum(dim=(2, 3), keepdim=True).clamp(min=1.0)
    d_top = den_pyr[-1]
    cur = torch.where(d_top > 1e-6, num_pyr[-1] / d_top.clamp(min=1e-6), global_mean.expand_as(num_pyr[-1]))

    for lv in range(len(num_pyr) - 2, -1, -1):
        h, w = num_pyr[lv].shape[-2:]
        up = F.interpolate(cur, size=(h, w), mode="bilinear", align_corners=False)
        d_lv = den_pyr[lv]
        n_lv = num_pyr[lv]
        cur = torch.where(d_lv > 1e-6, n_lv / d_lv.clamp(min=1e-6), up)

    out = torch.where(m0 > 0.5, x0, cur)
    for _ in range(4):
        smooth = F.avg_pool2d(F.pad(out, (1, 1, 1, 1), mode="replicate"), kernel_size=3, stride=1)
        out = torch.where(m0 > 0.5, x0, smooth)
    return out.permute(0, 2, 3, 1).to(dtype=img.dtype)


def _area_balanced_weight_map(
    valid_hw: torch.Tensor,
    obj_hw: torch.Tensor | None,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Return ``(1, H, W)`` weight map giving object and valid background equal total weight."""
    valid_f = valid_hw.to(dtype)
    if obj_hw is None:
        return valid_f.unsqueeze(0)
    om = obj_hw.bool() & valid_hw
    n_fg = float(om.sum().item())
    n_bg = float((valid_hw & (~om)).sum().item())
    if n_fg > 0.0 and n_bg > 0.0:
        w_fg = n_bg / n_fg
        wmap = torch.where(om, valid_f * w_fg, valid_f)
        return wmap.unsqueeze(0)
    return valid_f.unsqueeze(0)


def render_round_loss_area_balanced(
    gaussians: dict[str, torch.Tensor],
    cams: list[dict[str, Any]],
    *,
    lpips_fn=None,
    use_ssim: bool = True,
    bg: dict[str, torch.Tensor] | None = None,
    gripper_weight: float = 1.0,
    gripper_lpips_weight: float = 0.0,
    keep_grad: bool = False,
):
    """Area-balanced (no rim) wrapper around released ``models/gsplat_render_loss.py`` primitives.

    Gives masked foreground and valid background identical total weight in each view (50/50),
    without modifying ``models/gsplat_render_loss.py``.
    """
    g = concat_gaussians(gaussians, bg) if bg is not None else gaussians
    rgb01 = (g["rgb"].clamp(-1, 1) + 1) * 0.5
    rl1 = g["xyz"].new_zeros(())
    lp = g["xyz"].new_zeros(())
    dss = g["xyz"].new_zeros(())
    rends: list[torch.Tensor] = []
    alphas: list[torch.Tensor] = []
    _lp_full: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
    n_active = 0

    for cam in cams:
        valid_hw = cam["valid"].bool()
        if not bool(valid_hw.any()):
            continue
        n_active += 1
        _dt = cam.get("bg_img") is not None and cam.get("bg_depth") is not None
        _r = render_gaussians(
            g["xyz"],
            g["scale"],
            g["opacity"],
            rgb01,
            cam["viewmat"].unsqueeze(0),
            cam["K"].unsqueeze(0),
            cam["W"],
            cam["H"],
            quats=g.get("quat"),
            sh1=g.get("sh1"),
            with_depth=_dt,
        )
        rendered, alpha = (_r[0], _r[1])
        if _dt:
            rendered = depth_composite(rendered, alpha, _r[2], cam["bg_img"], cam["bg_depth"], cam["bg_alpha"])
        elif cam.get("bg_img") is not None:
            rendered = rendered + (1.0 - alpha) * cam["bg_img"].unsqueeze(0)

        target = cam["rgb"].unsqueeze(0)
        valid = valid_hw.unsqueeze(0)
        wmap = _area_balanced_weight_map(valid_hw, cam.get("obj"), rendered.dtype)
        wmap = gripper_weight_map(wmap, cam.get("gripper"), valid_hw, gripper_weight)

        rl1 = rl1 + render_l1_loss(rendered, target, valid_mask=wmap)
        if lpips_fn is not None and LPIPS_BATCHED:
            _lp_full.append((rendered, target, valid))
        elif lpips_fn is not None:
            lp = lp + lpips_masked_loss(rendered, target, valid, lpips_fn)
        if use_ssim:
            dss = dss + ssim_masked_loss(rendered, target, weight_map=wmap)

        rends.append(rendered[0] if keep_grad else rendered[0].detach())
        alphas.append(alpha[0].detach())

    if _lp_full:
        if len({(a.shape[1], a.shape[2]) for (a, _, _) in _lp_full}) == 1:
            lp = lp + lpips_batched(_lp_full, lpips_fn).sum()
        else:
            for a, b, m in _lp_full:
                lp = lp + lpips_masked_loss(a, b, m, lpips_fn)

    denom = max(n_active, 1)
    return (rl1 / denom, lp / denom, dss / denom, rends, alphas)


def render_round_loss_with_support(
    gaussians: dict[str, torch.Tensor],
    cams: list[dict[str, Any]],
    *,
    lpips_fn=None,
    obj_alpha: float = 0.0,
    obj_band_px: int = 0,
    area_balance: bool = False,
    use_ssim: bool = False,
    bg: dict[str, torch.Tensor] | None = None,
    gripper_weight: float = 1.0,
    gripper_lpips_weight: float = 0.0,
    keep_grad: bool = False,
):
    """Rule B wrapper around released ``models/gsplat_render_loss.py`` primitives.

    Guarantees that pixels with ``cam["valid"] == False`` (i.e. ``unknown == True``) contribute
    **identically zero gradient** to every image term:
    - Color L1: ``band_outside_valid=False``, so even the dilated foreground band has weight 0 on
      excluded pixels.
    - Structural SSIM (11x11 window): excluded pixels in ``rendered`` and ``target`` are each
      replaced by their own detached continuation (``inpaint_unknown_detached(rendered, valid)``
      and ``inpaint_unknown_detached(target, valid)``) before ``ssim_masked_loss(..., wmap)``.
    - Perceptual LPIPS (VGG16 receptive field): excluded pixels in ``rendered`` and ``target`` are
      each replaced by their own detached continuation and passed to
      ``lpips_masked_loss(..., ones, lpips_fn)``, avoiding artificial boundary edges on either
      image while severing all gradient flow from excluded pixels.
    """
    g = concat_gaussians(gaussians, bg) if bg is not None else gaussians
    rgb01 = (g["rgb"].clamp(-1, 1) + 1) * 0.5
    rl1 = g["xyz"].new_zeros(())
    lp = g["xyz"].new_zeros(())
    dss = g["xyz"].new_zeros(())
    rends: list[torch.Tensor] = []
    alphas: list[torch.Tensor] = []
    _lp_full: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
    _lp_grip: list[list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]] = []
    n_active = 0

    for cam in cams:
        valid_hw = cam["valid"].bool()
        if not bool(valid_hw.any()):
            continue
        n_active += 1
        _dt = cam.get("bg_img") is not None and cam.get("bg_depth") is not None
        _r = render_gaussians(
            g["xyz"],
            g["scale"],
            g["opacity"],
            rgb01,
            cam["viewmat"].unsqueeze(0),
            cam["K"].unsqueeze(0),
            cam["W"],
            cam["H"],
            quats=g.get("quat"),
            sh1=g.get("sh1"),
            with_depth=_dt,
        )
        rendered, alpha = (_r[0], _r[1])
        if _dt:
            rendered = depth_composite(rendered, alpha, _r[2], cam["bg_img"], cam["bg_depth"], cam["bg_alpha"])
        elif cam.get("bg_img") is not None:
            rendered = rendered + (1.0 - alpha) * cam["bg_img"].unsqueeze(0)

        target = cam["rgb"].unsqueeze(0)
        valid = valid_hw.unsqueeze(0)
        # Rule B: band_outside_valid is strictly False so excluded pixels never re-enter via dilation.
        if area_balance:
            wmap = _area_balanced_weight_map(valid_hw, cam.get("obj"), rendered.dtype)
        elif obj_alpha > 0 and cam.get("obj") is not None:
            objd = _dilate(cam["obj"], obj_band_px) if obj_band_px > 0 else cam["obj"]
            wmap = (valid_hw.to(rendered.dtype) * (1.0 + obj_alpha * objd.to(rendered.dtype))).unsqueeze(0)
        else:
            wmap = valid.to(rendered.dtype)
        wmap = gripper_weight_map(wmap, cam.get("gripper"), valid_hw, gripper_weight)

        # Sever all gradient flow from excluded pixels and fill each image from its own valid side
        # (detached) so neither rendered nor target receives an artificial jump at the mask cut.
        fill_rendered = inpaint_unknown_detached(rendered, valid)
        fill_target = inpaint_unknown_detached(target, valid)
        valid_3 = valid.unsqueeze(-1)
        rendered_win = torch.where(valid_3, rendered, fill_rendered)
        target_win = torch.where(valid_3, target, fill_target)

        rl1 = rl1 + render_l1_loss(rendered_win, target_win, valid_mask=wmap)

        ones_mask = torch.ones_like(valid, dtype=torch.bool)
        if lpips_fn is not None and LPIPS_BATCHED:
            _lp_full.append((rendered_win, target_win, ones_mask))
            if gripper_lpips_weight > 0:
                _gi = gripper_crop_items(rendered_win, target_win, cam.get("gripper"), valid_hw)
                _lp_grip.append(_gi)
        elif lpips_fn is not None:
            lp = lp + lpips_masked_loss(rendered_win, target_win, ones_mask, lpips_fn)
            if gripper_lpips_weight > 0:
                lp = lp + gripper_lpips_weight * gripper_crop_lpips(
                    rendered_win, target_win, cam.get("gripper"), valid_hw, lpips_fn
                )

        if use_ssim:
            dss = dss + ssim_masked_loss(rendered_win, target_win, weight_map=wmap)

        rends.append(rendered[0] if keep_grad else rendered[0].detach())
        alphas.append(alpha[0].detach())

    if _lp_full:
        if len({(a.shape[1], a.shape[2]) for (a, _, _) in _lp_full}) == 1:
            lp = lp + lpips_batched(_lp_full, lpips_fn).sum()
        else:
            for a, b, m in _lp_full:
                lp = lp + lpips_masked_loss(a, b, m, lpips_fn)
        _flat = [it for g_items in _lp_grip for it in g_items]
        if _flat:
            v = lpips_batched(_flat, lpips_fn)
            k = 0
            for g_items in _lp_grip:
                if g_items:
                    lp = lp + gripper_lpips_weight * v[k : k + len(g_items)].mean()
                    k += len(g_items)

    denom = max(n_active, 1)
    return (rl1 / denom, lp / denom, dss / denom, rends, alphas)


def object_id_from_recording(recording_id: str, uuid: str | None = None) -> str:
    """Derive canonical object identifier from a recording identifier or UUID."""
    if "/" in recording_id:
        return recording_id.split("/", 1)[0]
    if uuid and "/" in uuid:
        return uuid.split("/", 1)[0]
    return recording_id


@dataclass(frozen=True)
class _MonitorProbe:
    ds_idx: int
    episode_index: int
    slot: int
    recording_id: str
    object_id: str
    frame_index: int


class ObjectVisibilityMonitor:
    """Per-object and per-recording fixed-frame visibility monitor for autoencoder training.

    Runs in ``torch.no_grad()`` under ``torch.random.fork_rng()`` and restores exact module
    train/eval modes so monitoring never alters training trajectories or RNG streams.
    """

    def __init__(
        self,
        dataset: "ObjectEpisodeDataset",
        *,
        pos_mean: np.ndarray,
        pos_std: np.ndarray,
        support_cfg: ViewSupportConfig,
        out_dir: str | Path,
        val_loader: "FastEpisodeLoader | None" = None,
        max_recordings: int = DEFAULT_MONITOR_MAX_RECORDINGS,
        max_views_per_frame: int = DEFAULT_MONITOR_MAX_VIEWS_PER_FRAME,
        geom_iou_min: float = DEFAULT_MONITOR_GEOM_IOU_MIN,
        visible_frac_warn: float = DEFAULT_MONITOR_VISIBLE_FRAC_WARN,
        overlap_warn: float = DEFAULT_MONITOR_OVERLAP_WARN,
        coverage_warn: float = DEFAULT_MONITOR_COVERAGE_WARN,
    ) -> None:
        self.dataset = dataset
        self.val_loader = val_loader
        self.pos_mean = np.asarray(pos_mean, dtype=np.float32)
        self.pos_std = np.asarray(pos_std, dtype=np.float32)
        # Always evaluate supported-view overlap using active coverage thresholds even when rule == "none".
        self.overlap_support_cfg = ViewSupportConfig(
            rule="views",
            mode=support_cfg.mode,
            inside_min=support_cfg.inside_min,
            coverage_min=support_cfg.coverage_min,
            coverage_dilate_px=support_cfg.coverage_dilate_px,
            unknown_dilate_px=support_cfg.unknown_dilate_px,
            unknown_close_px=support_cfg.unknown_close_px,
            near_plane=support_cfg.near_plane,
            voxel_cell_m=support_cfg.voxel_cell_m,
            min_nbr_points=support_cfg.min_nbr_points,
            min_hit_pixels=support_cfg.min_hit_pixels,
            carbon_near_plane=support_cfg.carbon_near_plane,
            carbon_coverage_min=support_cfg.carbon_coverage_min,
            carbon_coverage_dilate_k=support_cfg.carbon_coverage_dilate_k,
            carbon_unknown_dilate_k=support_cfg.carbon_unknown_dilate_k,
        )
        self.out_path = Path(out_dir) / "visibility_monitor.jsonl"
        self.max_views_per_frame = max(1, int(max_views_per_frame))
        self.geom_iou_min = float(geom_iou_min)
        self.visible_frac_warn = float(visible_frac_warn)
        self.overlap_warn = float(overlap_warn)
        self.coverage_warn = float(coverage_warn)
        self.probes: list[_MonitorProbe] = self._select_probes(max_recordings=int(max_recordings))
        self._supported_view_positions_cache: dict[int, list[int]] = {}

    def _select_probes(self, *, max_recordings: int) -> list[_MonitorProbe]:
        # Group admitted ds_idx entries by episode index, choosing each recording's middle admitted frame.
        ep_to_ds_indices: dict[int, list[int]] = {}
        for ds_idx, (ei, _slot) in enumerate(self.dataset.index):
            ep_to_ds_indices.setdefault(int(ei), []).append(ds_idx)

        all_probes: list[_MonitorProbe] = []
        for ei in sorted(ep_to_ds_indices.keys()):
            ds_list = ep_to_ds_indices[ei]
            chosen_ds_idx = ds_list[len(ds_list) // 2]
            _, slot = self.dataset.index[chosen_ds_idx]
            rec_id = self.dataset._recording_ids[ei]
            uuid = self.dataset._uuids[ei]
            frame_idx = int(self.dataset._frame_indices[ei][slot])
            all_probes.append(
                _MonitorProbe(
                    ds_idx=chosen_ds_idx,
                    episode_index=ei,
                    slot=int(slot),
                    recording_id=rec_id,
                    object_id=object_id_from_recording(rec_id, uuid),
                    frame_index=frame_idx,
                )
            )

        if max_recordings <= 0 or len(all_probes) <= max_recordings:
            return all_probes

        # Always cover every unique object first, then fill up to max_recordings deterministically.
        selected: list[_MonitorProbe] = []
        seen_objects: set[str] = set()
        seen_ds: set[int] = set()
        for pr in all_probes:
            if pr.object_id not in seen_objects:
                seen_objects.add(pr.object_id)
                seen_ds.add(pr.ds_idx)
                selected.append(pr)
        for pr in all_probes:
            if len(selected) >= max_recordings:
                break
            if pr.ds_idx not in seen_ds:
                seen_ds.add(pr.ds_idx)
                selected.append(pr)
        return selected

    def _load_probe_points_and_supported_views(
        self, probe: _MonitorProbe
    ) -> tuple[np.ndarray, np.ndarray | None, list[RenderView]]:
        if self.val_loader is not None:
            pts, _ = self.val_loader.get_frame_points(probe.ds_idx)
        else:
            with self.dataset.acquire_reader(probe.episode_index) as reader:
                pts = reader.read_frame_points(probe.slot, include_aux=False, compact_in_bounds=True)

        xyz_in = pts.xyz_model_in_bounds
        rgb_in = pts.rgb_u8_in_bounds

        with self.dataset.acquire_reader(probe.episode_index) as reader:
            avail_cams = reader.available_camera_indices(probe.slot)
            if not avail_cams:
                return xyz_in, rgb_in, []

            chosen_cams = self._supported_view_positions_cache.get(probe.ds_idx)
            if chosen_cams is None:
                decode_pool = self.val_loader._decode_pool if self.val_loader is not None else None
                supports = compute_frame_view_support_from_reader(
                    reader,
                    probe.slot,
                    xyz_in,
                    avail_cams,
                    self.overlap_support_cfg,
                    decode_pool=decode_pool,
                )
                # Supported views with actual object presence for silhouette overlap evaluation.
                if self.overlap_support_cfg.mode == "carbon":
                    supp_cams = [
                        s.cam_index
                        for s in supports
                        if s.usable
                        and s.n_points_inside >= int(self.overlap_support_cfg.min_hit_pixels)
                        and s.mask_coverage >= float(self.overlap_support_cfg.carbon_coverage_min)
                    ]
                else:
                    supp_cams = [
                        s.cam_index
                        for s in supports
                        if s.usable
                        and s.object_inside > float(self.overlap_support_cfg.inside_min)
                        and s.mask_coverage >= float(self.overlap_support_cfg.coverage_min)
                    ]
                if len(supp_cams) > self.max_views_per_frame:
                    idx = np.linspace(0, len(supp_cams) - 1, self.max_views_per_frame).round().astype(int)
                    supp_cams = [supp_cams[int(i)] for i in sorted(set(idx.tolist()))]
                chosen_cams = supp_cams
                self._supported_view_positions_cache[probe.ds_idx] = chosen_cams

            views: list[RenderView] = []
            for cam_idx in chosen_cams:
                raw = None
                if self.val_loader is not None:
                    key = (self.val_loader.cache_namespace, "view_raw", probe.episode_index, probe.slot, cam_idx)
                    raw = self.val_loader.cache.get(key)
                    if raw is None:
                        raw = reader.read_raw_render_view(probe.slot, cam_idx)
                        self.val_loader.cache.put(key, raw, raw.nbytes)
                else:
                    raw = reader.read_raw_render_view(probe.slot, cam_idx)
                views.append(reader.decode_raw_render_view(raw))

        return xyz_in, rgb_in, views

    def evaluate(
        self,
        codec: ObjectCodec,
        *,
        global_step: int,
        epoch: int,
        phase_name: str,
        trigger: str,
        seed_active: bool,
        device: str | torch.device,
    ) -> dict[str, Any]:
        """Evaluate all fixed probe frames and append one JSONL summary record."""
        from baseline.train_codec import rgb_u8_to_signed, sample_point_indices

        dev = torch.device(device)
        fork_devices = [dev] if dev.type == "cuda" and torch.cuda.is_available() else []

        # Preserve exact train/eval flags of every submodule.
        prev_modes = [(m, m.training) for m in codec.modules()]
        codec.eval()

        per_recording: list[dict[str, Any]] = []
        bmin, bmax = codec.bounds_min, codec.bounds_max
        vsize = codec.spacing_fine

        try:
            with torch.no_grad(), torch.random.fork_rng(devices=fork_devices):
                for probe in self.probes:
                    xyz_in, rgb_in, supp_views = self._load_probe_points_and_supported_views(probe)
                    n_in = int(len(xyz_in))
                    if n_in == 0:
                        per_recording.append(
                            {
                                "object_id": probe.object_id,
                                "recording_id": probe.recording_id,
                                "frame_index": probe.frame_index,
                                "raw_particles": 0,
                                "kept_particles": 0,
                                "visible_fraction": 0.0,
                                "median_opacity": 0.0,
                                "max_opacity": 0.0,
                                "voxel_iou": 0.0,
                                "supported_overlap": None,
                                "supported_coverage": None,
                                "n_supported_views": len(supp_views),
                            }
                        )
                        continue

                    sel = sample_point_indices(n_in, codec.cfg.max_points, seed=0)
                    pts1 = xyz_in[sel]
                    xyz_norm = ((pts1 - self.pos_mean) / self.pos_std).astype(np.float32)
                    if rgb_in is None:
                        rgb_signed = np.zeros((len(pts1), 3), dtype=np.float32)
                    else:
                        rgb_signed = rgb_u8_to_signed(rgb_in[sel])

                    xyz_t = torch.from_numpy(xyz_norm[None]).to(dev)
                    rgb_t = torch.from_numpy(rgb_signed[None]).to(dev)
                    pts_model_t = torch.from_numpy(pts1[None]).to(dev)

                    mean = codec.encode_normalized(xyz_t, rgb_t, pos_mean=self.pos_mean, pos_std=self.pos_std)
                    occ_mask = codec.vae.encoder._compute_bottleneck_occ_mask(pts_model_t.reshape(-1, 3), batch_size=1)
                    out = codec.decode_cells(mean, occ_mask_0=occ_mask, use_gt_mask=False)
                    occ_logits_finest = out[f"scene_occ_{codec.finest_level}"]
                    pred_mask = occ_logits_finest > 0.0
                    obs_targets = compute_occupancy_targets(pts_model_t, bmin, bmax, codec.grid_shapes)
                    obs_mask = obs_targets[-1] > 0.5
                    inter = int((pred_mask & obs_mask).sum().item())
                    union = int((pred_mask | obs_mask).sum().item())
                    voxel_iou = float(inter) / float(union) if union > 0 else 0.0

                    seeds = pred_mask[:, 0].nonzero(as_tuple=False).long()
                    if seeds.shape[0] > codec.cfg.max_seeds:
                        seeds = seeds[: codec.cfg.max_seeds]

                    if seeds.shape[0] == 0:
                        raw_particles = 0
                        kept_particles = 0
                        median_opacity = 0.0
                        max_opacity = 0.0
                        supp_overlap: float | None = 0.0 if supp_views else None
                        supp_coverage: float | None = 0.0 if supp_views else None
                    else:
                        r, _ = codec.head(out["feat_finest"], seeds, bmin, vsize)
                        xyz_g = r["xyz"].reshape(-1, 3)
                        scale_g = r["scale"].reshape(-1, 3)
                        opac_g = r["opacity"].reshape(-1)
                        rgb_g = r["rgb"].reshape(-1, 3)
                        quat_g = r["quat"].reshape(-1, 4)

                        raw_particles = int(opac_g.shape[0])
                        finite_ok = (
                            torch.isfinite(xyz_g).all(dim=-1)
                            & torch.isfinite(scale_g).all(dim=-1)
                            & (scale_g > 0.0).all(dim=-1)
                            & torch.isfinite(opac_g)
                            & torch.isfinite(rgb_g).all(dim=-1)
                            & torch.isfinite(quat_g).all(dim=-1)
                        )
                        kept_mask = (
                            finite_ok
                            & (scale_g.max(dim=-1).values <= DEFAULT_MAX_SCALE_M)
                            & (opac_g > DEFAULT_MIN_OPACITY)
                        )
                        kept_particles = int(kept_mask.sum().item())
                        median_opacity = float(opac_g.median().item()) if raw_particles > 0 else 0.0
                        max_opacity = float(opac_g.max().item()) if raw_particles > 0 else 0.0

                        if not supp_views:
                            supp_overlap = None
                            supp_coverage = None
                        elif kept_particles == 0:
                            supp_overlap = 0.0
                            supp_coverage = 0.0
                        else:
                            k_xyz = xyz_g[kept_mask]
                            k_scale = scale_g[kept_mask]
                            k_opac = opac_g[kept_mask]
                            k_rgb01 = (rgb_g[kept_mask].clamp(-1.0, 1.0) + 1.0) * 0.5
                            k_quat = quat_g[kept_mask]
                            ious: list[float] = []
                            covs: list[float] = []
                            for v in supp_views:
                                if v.object_mask is None or not bool(v.object_mask.any()):
                                    continue
                                vm_t = torch.from_numpy(v.viewmat_model).to(dev)
                                K_t = torch.from_numpy(v.K_crop).to(dev)
                                _, alpha = render_gaussians(
                                    k_xyz,
                                    k_scale,
                                    k_opac,
                                    k_rgb01,
                                    vm_t.unsqueeze(0),
                                    K_t.unsqueeze(0),
                                    v.width,
                                    v.height,
                                    quats=k_quat,
                                )
                                pred_sil = (alpha[0, ..., 0] > 0.5).detach().cpu().numpy()
                                gt_sil = v.object_mask
                                valid_m = v.valid_mask
                                p_v = pred_sil & valid_m
                                g_v = gt_sil & valid_m
                                inter_px = int((p_v & g_v).sum())
                                u_px = int((p_v | g_v).sum())
                                g_px = int(g_v.sum())
                                if u_px > 0:
                                    ious.append(float(inter_px) / float(u_px))
                                if g_px > 0:
                                    covs.append(float(inter_px) / float(g_px))
                            supp_overlap = float(np.mean(ious)) if ious else None
                            supp_coverage = float(np.mean(covs)) if covs else None

                    per_recording.append(
                        {
                            "object_id": probe.object_id,
                            "recording_id": probe.recording_id,
                            "frame_index": probe.frame_index,
                            "raw_particles": int(raw_particles),
                            "kept_particles": int(kept_particles),
                            "visible_fraction": float(kept_particles) / float(max(raw_particles, 1)),
                            "median_opacity": float(median_opacity),
                            "max_opacity": float(max_opacity),
                            "voxel_iou": float(voxel_iou),
                            "supported_overlap": supp_overlap,
                            "supported_coverage": supp_coverage,
                            "n_supported_views": len(supp_views),
                        }
                    )
        finally:
            for mod, was_training in prev_modes:
                mod.train(was_training)

        # Aggregate per object
        by_obj: dict[str, list[dict[str, Any]]] = {}
        for row in per_recording:
            by_obj.setdefault(row["object_id"], []).append(row)

        per_object: dict[str, dict[str, Any]] = {}
        warnings: list[str] = []
        for obj_id in sorted(by_obj.keys()):
            rows = by_obj[obj_id]
            mean_raw = float(np.mean([r["raw_particles"] for r in rows]))
            mean_kept = float(np.mean([r["kept_particles"] for r in rows]))
            vis_frac = float(mean_kept / max(mean_raw, 1.0)) if mean_raw > 0.0 else 0.0
            med_opac = float(np.median([r["median_opacity"] for r in rows]))
            max_opac = float(np.max([r["max_opacity"] for r in rows]))
            mean_viou = float(np.mean([r["voxel_iou"] for r in rows]))
            ov_vals = [r["supported_overlap"] for r in rows if r["supported_overlap"] is not None]
            mean_ov = float(np.mean(ov_vals)) if ov_vals else None
            cov_vals = [r["supported_coverage"] for r in rows if r["supported_coverage"] is not None]
            mean_cov = float(np.mean(cov_vals)) if cov_vals else None

            warn_reasons: list[str] = []
            if seed_active and mean_raw > 0.0 and mean_viou >= self.geom_iou_min:
                if vis_frac < self.visible_frac_warn:
                    warn_reasons.append("visible_fraction")
                if mean_ov is not None and mean_ov < self.overlap_warn:
                    warn_reasons.append("supported_overlap")
                if mean_cov is not None and mean_cov < self.coverage_warn:
                    warn_reasons.append("supported_coverage")
            low_vis_warning = bool(warn_reasons)
            per_object[obj_id] = {
                "num_recordings": len(rows),
                "mean_raw_particles": round(mean_raw, 2),
                "mean_kept_particles": round(mean_kept, 2),
                "visible_fraction": round(vis_frac, 6),
                "median_opacity": round(med_opac, 6),
                "max_opacity": round(max_opac, 6),
                "mean_voxel_iou": round(mean_viou, 4),
                "supported_overlap": round(mean_ov, 4) if mean_ov is not None else None,
                "supported_coverage": round(mean_cov, 4) if mean_cov is not None else None,
                "low_visibility_warning": low_vis_warning,
                "low_visibility_reasons": warn_reasons,
            }
            if low_vis_warning:
                ov_str = f"{mean_ov:.4f}" if mean_ov is not None else "n/a"
                cov_str = f"{mean_cov:.4f}" if mean_cov is not None else "n/a"
                msg = (
                    f"WARNING [visibility_monitor] step={global_step} epoch={epoch} trigger={trigger} "
                    f"object={obj_id} reasons={','.join(warn_reasons)}: intact geometry "
                    f"(voxel_iou={mean_viou:.3f}, raw_particles={mean_raw:.0f}) "
                    f"visible={100.0 * vis_frac:.2f}% (kept_particles={mean_kept:.1f}, "
                    f"median_opacity={med_opac:.5f}, max_opacity={max_opac:.5f}, "
                    f"supported_overlap={ov_str}, supported_coverage={cov_str})"
                )
                warnings.append(msg)
                print(msg, flush=True)

        record = {
            "global_step": int(global_step),
            "epoch": int(epoch),
            "phase": str(phase_name),
            "trigger": str(trigger),
            "seed_active": bool(seed_active),
            "per_object": per_object,
            "per_recording": per_recording,
            "warnings": warnings,
        }
        self.out_path.parent.mkdir(parents=True, exist_ok=True)
        with self.out_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record) + "\n")
        return record
