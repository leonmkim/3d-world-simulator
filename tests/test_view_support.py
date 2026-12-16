"""Tests for missing/partial object mask support rules (Rule A, Rule B, both, none) and visibility monitoring."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import h5py
import numpy as np
import pytest
import torch
import torch.nn as nn

from baseline.codec import CodecConfig, build_object_codec
from baseline.episode import EpisodeReader, RenderView, WorkspaceBounds
from baseline.train_codec import (
    FastEpisodeLoader,
    ObjectEpisodeDataset,
    PhaseState,
    TrainConfig,
    _choose_view_positions,
    compute_step_loss,
    load_local_vgg_lpips,
    pool_valid_depth,
    train_loop,
)
from baseline.view_support import (
    ObjectVisibilityMonitor,
    ViewSupportConfig,
    compute_frame_view_support_from_reader,
    compute_frame_view_support_from_views,
    compute_unknown_pixel_mask,
    inpaint_unknown_detached,
    project_cloud_to_view,
    render_round_loss_with_support,
    select_usable_view_positions,
)
from models.gsplat_render_loss import (
    _dilate,
    render_depth_loss,
    render_l1_loss,
    render_round_loss,
    ssim_masked_loss,
)

DEFORM_LO = np.array([-0.025, -0.415, -0.10], dtype=np.float32)
DEFORM_HI = np.array([0.490, 0.110, 0.28], dtype=np.float32)


def _encode_png(arr: np.ndarray) -> np.ndarray:
    if arr.ndim == 3 and arr.shape[2] == 3:
        arr = arr[..., ::-1]
    ok, buf = cv2.imencode(".png", arr)
    assert ok
    return buf.reshape(-1).astype(np.uint8)


def _look_at_viewmat(cam_pos: np.ndarray, target: np.ndarray) -> np.ndarray:
    z = target - cam_pos
    z = z / np.linalg.norm(z)
    up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    if abs(float(np.dot(z, up))) > 0.95:
        up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    x = np.cross(up, z)
    x = x / np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.stack([x, y, z], axis=0)
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    T[:3, 3] = -R @ cam_pos
    return T


def _write_thin_object_episode(
    path: Path,
    *,
    recording_id: str = "999-thin-ribbon/episode_0",
    num_frames: int = 2,
    num_cameras: int = 12,
    empty_mask_cams: set[int] | None = None,
    partial_mask_cams: set[int] | None = None,
    ignore_occluded_cams: set[int] | None = None,
    away_cams: set[int] | None = None,
    hw: tuple[int, int] = (64, 64),
) -> Path:
    """Create a synthetic thin bright ribbon episode with controlled missing/partial/occluded masks."""
    empty_mask_cams = set(empty_mask_cams or ())
    partial_mask_cams = set(partial_mask_cams or ())
    ignore_occluded_cams = set(ignore_occluded_cams or ())
    away_cams = set(away_cams or ())

    H, W = hw
    center = (DEFORM_LO.astype(np.float64) + DEFORM_HI.astype(np.float64)) * 0.5
    # Thin horizontal ribbon along X with slight thickness in Y/Z (~1600 points)
    xs = np.linspace(center[0] - 0.12, center[0] + 0.12, 80, dtype=np.float32)
    ys = np.linspace(center[1] - 0.015, center[1] + 0.015, 5, dtype=np.float32)
    zs = np.linspace(center[2] - 0.006, center[2] + 0.006, 4, dtype=np.float32)
    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
    pts_one = np.stack([gx.reshape(-1), gy.reshape(-1), gz.reshape(-1)], axis=-1).astype(np.float32)
    rgb_one = np.tile(np.array([[220, 70, 50]], dtype=np.uint8), (len(pts_one), 1))

    pts_list = [pts_one for _ in range(num_frames)]
    rgb_list = [rgb_one for _ in range(num_frames)]
    offsets = np.arange(0, (num_frames + 1) * len(pts_one), len(pts_one), dtype=np.int64)

    K = np.zeros((num_cameras, 3, 3), dtype=np.float64)
    cam_T_w = np.zeros((num_cameras, 4, 4), dtype=np.float64)
    crops = np.repeat(np.array([[0, 0, W, H]], dtype=np.int32), num_cameras, axis=0)
    img_hw = np.repeat(np.array([[H, W]], dtype=np.int32), num_cameras, axis=0)
    for v in range(num_cameras):
        K[v] = np.array([[90.0, 0.0, W * 0.5], [0.0, 90.0, H * 0.5], [0.0, 0.0, 1.0]], dtype=np.float64)
        ang = 2.0 * np.pi * v / float(num_cameras)
        cam_pos = center + np.array([0.45 * np.cos(ang), 0.45 * np.sin(ang), 0.25], dtype=np.float64)
        if v in away_cams:
            # Point camera completely away from the object so object_inside == 0.0
            cam_T_w[v] = _look_at_viewmat(cam_pos, cam_pos + np.array([0.0, 0.0, 1.0], dtype=np.float64))
        else:
            cam_T_w[v] = _look_at_viewmat(cam_pos, center)

    vlen_u8 = h5py.vlen_dtype(np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as f:
        f.attrs["format_version"] = "wsim_episode_v1"
        f.attrs["source"] = "deform360"
        f.attrs["recording_id"] = recording_id
        f.attrs["case_id"] = ""
        f.attrs["role"] = "development_train"
        f.attrs["first_frame"] = 0
        f.attrs["split_frame"] = num_frames
        f.attrs["end_frame"] = num_frames
        f.attrs["source_start"] = 0
        f.attrs["observation_stop"] = num_frames
        f.attrs["fps"] = 30.0
        f.attrs["color_available"] = True
        f.attrs["mask_status"] = "qualified"
        f.attrs["exporter_commit"] = "test"
        f.attrs["object_id"] = recording_id.split("/")[0]
        f.attrs["workspace_min_m"] = DEFORM_LO
        f.attrs["workspace_max_m"] = DEFORM_HI
        f.create_dataset("model_T_world", data=np.eye(4, dtype=np.float64))
        f.create_dataset("frames/index", data=np.arange(num_frames, dtype=np.int64))
        f.create_dataset("points/offsets", data=offsets)
        f.create_dataset("points/xyz", data=np.concatenate(pts_list, axis=0))
        f.create_dataset("points/rgb", data=np.concatenate(rgb_list, axis=0))
        f.create_dataset("cameras/name", data=np.array([f"cam_{v:02d}".encode() for v in range(num_cameras)]))
        f.create_dataset("cameras/K", data=K)
        f.create_dataset("cameras/camera_T_world", data=cam_T_w)
        f.create_dataset("cameras/image_size_hw", data=img_hw)
        f.create_dataset("exposures/available", data=np.ones((num_frames, num_cameras), dtype=np.uint8))
        f.create_dataset("images/crop_xyxy", data=crops)
        f.attrs["depth_unit_m"] = 0.001

        rgb_ds = f.create_dataset("images/rgb_png", shape=(num_frames, num_cameras), dtype=vlen_u8)
        obj_ds = f.create_dataset("images/object_png", shape=(num_frames, num_cameras), dtype=vlen_u8)
        depth_ds = f.create_dataset("images/depth_png", shape=(num_frames, num_cameras), dtype=vlen_u8)
        ign_ds = f.create_dataset("images/ignore_png", shape=(num_frames, num_cameras), dtype=vlen_u8)

        k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        for t in range(num_frames):
            for v in range(num_cameras):
                u_in, v_in, _ = project_cloud_to_view(pts_one, cam_T_w[v], K[v], H, W)
                full_mask = np.zeros((H, W), dtype=np.uint8)
                depth_mm = np.zeros((H, W), dtype=np.uint16)
                if len(u_in) > 0:
                    full_mask[v_in, u_in] = 255
                    full_mask = cv2.dilate(full_mask, k3)
                    # Approximate metric depth
                    pc = (cam_T_w[v][:3, :3] @ pts_one.T + cam_T_w[v][:3, 3:]).T
                    mean_z_mm = int(round(float(np.mean(pc[:, 2])) * 1000.0))
                    depth_mm[full_mask > 0] = mean_z_mm

                ign = np.zeros((H, W), dtype=np.uint8)
                if v in empty_mask_cams:
                    obj_mask = np.zeros((H, W), dtype=np.uint8)
                    rgb_img = np.zeros((H, W, 3), dtype=np.uint8)
                    depth_img = np.zeros((H, W), dtype=np.uint16)
                elif v in partial_mask_cams:
                    obj_mask = full_mask.copy()
                    obj_mask[:, W // 2 :] = 0
                    rgb_img = np.zeros((H, W, 3), dtype=np.uint8)
                    rgb_img[obj_mask > 0] = np.array([220, 70, 50], dtype=np.uint8)
                    depth_img = np.where(obj_mask > 0, depth_mm, 0).astype(np.uint16)
                elif v in ignore_occluded_cams:
                    # Robot occludes right half of object: ignore_mask covers right half, object_mask covers left half
                    ign[:, W // 2 :] = 255
                    obj_mask = full_mask.copy()
                    obj_mask[:, W // 2 :] = 0
                    rgb_img = np.zeros((H, W, 3), dtype=np.uint8)
                    rgb_img[obj_mask > 0] = np.array([220, 70, 50], dtype=np.uint8)
                    depth_img = np.where(obj_mask > 0, depth_mm, 0).astype(np.uint16)
                else:
                    obj_mask = full_mask
                    rgb_img = np.zeros((H, W, 3), dtype=np.uint8)
                    rgb_img[obj_mask > 0] = np.array([220, 70, 50], dtype=np.uint8)
                    depth_img = depth_mm

                rgb_ds[t, v] = _encode_png(rgb_img)
                obj_ds[t, v] = _encode_png(obj_mask)
                depth_ds[t, v] = _encode_png(depth_img)
                ign_ds[t, v] = _encode_png(ign)
    return path


def test_view_support_projection_coverage_unknown_and_robot_occlusion(tmp_path: Path) -> None:
    ep = _write_thin_object_episode(
        tmp_path / "thin.h5",
        num_frames=1,
        num_cameras=6,
        empty_mask_cams={0, 1},
        partial_mask_cams={2},
        ignore_occluded_cams={3},
        away_cams={4},
        # cam 5 is fully masked
    )
    cfg = ViewSupportConfig(rule="both", inside_min=0.02, coverage_min=0.05, coverage_dilate_px=5)
    with EpisodeReader(ep) as r:
        pts = r.read_frame_points(0)
        views = r.read_frame_render_views(0)
        sup_from_views = compute_frame_view_support_from_views(views, pts.xyz_model_in_bounds, cfg)
        sup_from_reader = compute_frame_view_support_from_reader(
            r, 0, pts.xyz_model_in_bounds, r.available_camera_indices(0), cfg
        )
        assert sup_from_views == sup_from_reader

        # Empty-mask cams (0, 1): object projects inside (>0.5), coverage == 0 -> NOT usable
        for c in (0, 1):
            assert sup_from_views[c].object_inside > 0.5
            assert sup_from_views[c].mask_coverage == 0.0
            assert sup_from_views[c].usable is False

        # Partial-mask cam (2): object projects inside, ~half covered -> usable under 0.05 threshold
        assert sup_from_views[2].object_inside > 0.5
        assert 0.25 < sup_from_views[2].mask_coverage < 0.85
        assert sup_from_views[2].usable is True

        # Robot-occluded cam (3): unoccluded left half is 100% covered -> high coverage (~1.0), usable!
        assert sup_from_views[3].object_inside > 0.5
        assert sup_from_views[3].mask_coverage > 0.90
        assert sup_from_views[3].usable is True

        # Away cam (4): object does not project inside -> stays USABLE (truly empty view)
        assert sup_from_views[4].object_inside == 0.0
        assert sup_from_views[4].usable is True

        # Fully masked cam (5): coverage == 1.0 -> usable
        assert sup_from_views[5].object_inside > 0.5
        assert sup_from_views[5].mask_coverage > 0.99
        assert sup_from_views[5].usable is True

        # Unknown mask checks:
        # On empty-mask cam 0: projected silhouette is unknown; corners (true background) remain NOT unknown
        unk0 = compute_unknown_pixel_mask(views[0], pts.xyz_model_in_bounds, cfg)
        assert unk0.any()
        assert not unk0[0, 0] and not unk0[-1, -1]

        # On partial-mask cam 2: masked left half is NOT unknown (known object), unmasked right half IS unknown
        unk2 = compute_unknown_pixel_mask(views[2], pts.xyz_model_in_bounds, cfg)
        assert not bool((unk2 & views[2].object_mask).any())
        assert bool(unk2[:, views[2].width // 2 :].any())

        # On robot-occluded cam 3: existing ignore_mask pixels are included in unknown
        unk3 = compute_unknown_pixel_mask(views[3], pts.xyz_model_in_bounds, cfg)
        assert bool((~views[3].valid_mask).any())
        assert bool(np.all(unk3[~views[3].valid_mask]))

        # On away cam 4: no points project, no ignore mask -> unknown is all False (all black background supervised)
        unk4 = compute_unknown_pixel_mask(views[4], pts.xyz_model_in_bounds, cfg)
        assert not bool(unk4.any())


def test_rule_a_view_selection_fewer_than_four_zero_usable_and_reproducible(tmp_path: Path) -> None:
    ep_few = _write_thin_object_episode(
        tmp_path / "few.h5", num_frames=1, num_cameras=6, empty_mask_cams={0, 1, 2, 3}
    )
    cfg = ViewSupportConfig(rule="views", inside_min=0.02, coverage_min=0.05)
    with EpisodeReader(ep_few) as r:
        pts = r.read_frame_points(0)
        views = r.read_frame_render_views(0)
        supports = compute_frame_view_support_from_views(views, pts.xyz_model_in_bounds, cfg)
        # Only cams 4 and 5 are usable (< 4): must return exact 2 without repetition!
        chosen, n_usable, adapted = select_usable_view_positions(
            supports, render_views_per_step=4, view_draw_seed=123
        )
        assert n_usable == 2
        assert chosen == [4, 5]
        assert len(set(chosen)) == len(chosen)
        assert adapted is False

    # Zero usable views
    ep_none = _write_thin_object_episode(
        tmp_path / "none_usable.h5", num_frames=1, num_cameras=4, empty_mask_cams={0, 1, 2, 3}
    )
    with EpisodeReader(ep_none) as r:
        pts = r.read_frame_points(0)
        views = r.read_frame_render_views(0)
        supports = compute_frame_view_support_from_views(views, pts.xyz_model_in_bounds, cfg)
        chosen0, n_usable0, adapted0 = select_usable_view_positions(
            supports, render_views_per_step=4, view_draw_seed=123
        )
        assert n_usable0 == 0
        assert chosen0 == []
        assert adapted0 is False

    # Reproducibility when n_usable > 4
    ep_many = _write_thin_object_episode(
        tmp_path / "many.h5", num_frames=1, num_cameras=12, empty_mask_cams={0, 1, 2}
    )
    with EpisodeReader(ep_many) as r:
        pts = r.read_frame_points(0)
        views = r.read_frame_render_views(0)
        supports = compute_frame_view_support_from_views(views, pts.xyz_model_in_bounds, cfg)
        c1, nu1, ad1 = select_usable_view_positions(supports, render_views_per_step=4, view_draw_seed=42)
        c2, nu2, ad2 = select_usable_view_positions(supports, render_views_per_step=4, view_draw_seed=42)
        assert nu1 == nu2 == 9
        assert c1 == c2 and len(c1) == 4 and len(set(c1)) == 4
        assert all(i not in {0, 1, 2} for i in c1)
        assert ad1 is True and ad2 is True


def test_slow_and_fast_loader_bit_identical_draws_under_all_rules(tmp_path: Path) -> None:
    ep = _write_thin_object_episode(
        tmp_path / "loader_parity.h5",
        num_frames=2,
        num_cameras=10,
        empty_mask_cams={0, 1, 2, 3},
        partial_mask_cams={4},
        ignore_occluded_cams={5},
        away_cams={6},
    )
    with ObjectEpisodeDataset([ep]) as ds, FastEpisodeLoader(ds, cache_mb=64.0, decode_workers=2) as fast:
        for rule in ("none", "views", "pixels", "both"):
            cfg = ViewSupportConfig(rule=rule)
            for ds_idx in range(len(ds)):
                pts_s, views_s, _ = ds.get_frame(ds_idx)
                for seed in (7, 99, 1234):
                    views_f, tot_f, idx_f, adapt_f, n_usable_f = fast.get_selected_render_views_with_support(
                        ds_idx,
                        need_views=True,
                        render_views_per_step=4,
                        view_draw_seed=seed,
                        view_support=cfg,
                    )
                    if cfg.filter_views:
                        sup_s = compute_frame_view_support_from_views(views_s, pts_s.xyz_model_in_bounds, cfg)
                        idx_s, n_usable_s, adapt_s = select_usable_view_positions(
                            sup_s, render_views_per_step=4, view_draw_seed=seed
                        )
                    else:
                        idx_s, adapt_s = _choose_view_positions(
                            len(views_s), render_views_per_step=4, view_draw_seed=seed
                        )
                        n_usable_s = len(views_s)
                    assert tot_f == len(views_s)
                    assert idx_f == idx_s
                    assert adapt_f == adapt_s
                    assert n_usable_f == n_usable_s
                    for vf, pos in zip(views_f, idx_s):
                        vs = views_s[pos]
                        assert vf.cam_index == vs.cam_index
                        assert np.array_equal(vf.rgb01, vs.rgb01)
                        assert np.array_equal(vf.object_mask, vs.object_mask)
                        if cfg.mask_pixels:
                            u_f = compute_unknown_pixel_mask(vf, pts_s.xyz_model_in_bounds, cfg)
                            u_s = compute_unknown_pixel_mask(vs, pts_s.xyz_model_in_bounds, cfg)
                            assert np.array_equal(u_f, u_s)


def test_rule_b_inpaint_boundary_continuity_and_zero_gradient_cpu() -> None:
    """Verify detached pull-push fill avoids boundary edges and gives EXACT 0.0 gradient on excluded pixels."""
    H, W = 32, 32
    # Bright uniform region (0.8) on the left half; excluded hole inside the bright region.
    target = torch.zeros((1, H, W, 3), dtype=torch.float32)
    target[:, :, :20, :] = 0.8
    valid = torch.ones((1, H, W), dtype=torch.bool)
    valid[:, 8:24, 8:16] = False  # Excluded region strictly inside the 0.8 bright area

    fill = inpaint_unknown_detached(target, valid)
    # Must smoothly continue 0.8 across the boundary with no artificial black edge
    assert float(fill[:, 8:24, 8:16, :].min().item()) > 0.60
    assert float(fill[:, 8, 8:16, :].min().item()) > 0.74
    assert float(fill[:, 8:24, 8:16, :].max().item()) <= 0.8001

    # Now test exact zero gradient from excluded pixels across L1 (with dilated obj band), SSIM, and conv perceptual net
    rendered = torch.full((1, H, W, 3), 0.3, dtype=torch.float32, requires_grad=True)
    obj_mask = torch.zeros((H, W), dtype=torch.bool)
    obj_mask[8:24, 4:8] = True  # Right next to the excluded region (within 10px dilated foreground band!)
    objd = _dilate(obj_mask, 10)
    assert bool((objd & (~valid[0])).any())  # Confirm dilated band overlaps excluded region

    wmap = (valid[0].float() * (1.0 + 9.0 * objd.float())).unsqueeze(0)
    valid_3 = valid.unsqueeze(-1)
    rendered_win = torch.where(valid_3, rendered, fill)
    target_win = torch.where(valid_3, target, fill)

    l1 = render_l1_loss(rendered_win, target_win, valid_mask=wmap)
    dss = ssim_masked_loss(rendered_win, target_win, weight_map=wmap)
    conv = nn.Conv2d(3, 4, kernel_size=5, padding=2)
    percep = (conv(rendered_win.permute(0, 3, 1, 2)) - conv(target_win.permute(0, 3, 1, 2))).pow(2).mean()
    (4.0 * (l1 + 0.5 * dss + percep)).backward()

    assert rendered.grad is not None
    excluded_grad = rendered.grad[0][~valid[0]]
    valid_grad = rendered.grad[0][valid[0]]
    assert float(excluded_grad.abs().max().item()) == 0.0
    assert float(valid_grad.abs().max().item()) > 0.0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for gsplat + VGG16 LPIPS test")
def test_rule_b_exact_zero_opacity_gradient_from_excluded_pixel_gpu() -> None:
    """Prove exact 0.0 opacity/RGB/scale gradient on a Gaussian inside unknown pixels with real gsplat + VGG16 + depth."""
    device = torch.device("cuda")
    lpips_fn, _ = load_local_vgg_lpips(device)

    H, W = 64, 64
    K = torch.tensor([[80.0, 0.0, 32.0], [0.0, 80.0, 32.0], [0.0, 0.0, 1.0]], device=device, dtype=torch.float32)
    vm = torch.eye(4, device=device, dtype=torch.float32)

    # Gaussian 0 projects to (u=22, v=32) — strictly inside unknown region AND within 10px of object_mask!
    # Gaussian 1 projects to (u=44, v=32) — strictly inside valid object_mask region!
    xyz = torch.tensor([[-0.125, 0.0, 1.0], [0.15, 0.0, 1.0]], device=device, dtype=torch.float32, requires_grad=True)
    scale = torch.tensor([[0.015, 0.015, 0.015], [0.015, 0.015, 0.015]], device=device, dtype=torch.float32, requires_grad=True)
    opacity = torch.tensor([0.75, 0.75], device=device, dtype=torch.float32, requires_grad=True)
    rgb = torch.tensor([[0.8, -0.4, -0.4], [0.8, -0.4, -0.4]], device=device, dtype=torch.float32, requires_grad=True)
    quat = torch.tensor([[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]], device=device, dtype=torch.float32)

    # Valid mask excludes a generous box [12:52, 10:34] around Gaussian 0 (u=22, v=32)
    valid = torch.ones((H, W), device=device, dtype=torch.bool)
    valid[12:52, 10:34] = False
    obj_mask = torch.zeros((H, W), device=device, dtype=torch.bool)
    obj_mask[24:40, 35:54] = True  # Immediately adjacent (1px away!) so obj_band_px=10 overlaps Gaussian 0!
    target_rgb = torch.zeros((H, W, 3), device=device, dtype=torch.float32)
    target_rgb[obj_mask] = torch.tensor([0.9, 0.2, 0.1], device=device)

    raw_depth = torch.full((H, W), 1.2, device=device, dtype=torch.float32)
    gt_depth = pool_valid_depth(raw_depth, valid, gt_minpool=1)
    assert float(gt_depth[~valid].abs().max().item()) == 0.0

    fg = {"xyz": xyz, "scale": scale, "opacity": opacity, "rgb": rgb, "quat": quat}
    cam = dict(K=K, viewmat=vm, rgb=target_rgb, valid=valid, obj=obj_mask, gripper=None, H=H, W=W, cid=0)

    # 1. Under Rule B (render_round_loss_with_support + pooled depth): Gaussian 0 gradient MUST BE EXACT 0.0
    l1, lp, dss, _, _ = render_round_loss_with_support(
        fg, [cam], lpips_fn=lpips_fn, obj_alpha=9.0, obj_band_px=10, use_ssim=True
    )
    dep, _ = render_depth_loss(fg, [dict(K=K, viewmat=vm, gt=gt_depth)], bg=None, gt_minpool=0, min_alpha=0.05)
    total = 4.0 * (l1 + 0.5 * dss + lp) + 2.0 * dep
    total.backward()

    assert opacity.grad is not None and rgb.grad is not None and scale.grad is not None
    assert opacity.grad[0].item() == 0.0
    assert float(rgb.grad[0].abs().max().item()) == 0.0
    assert float(scale.grad[0].abs().max().item()) == 0.0
    assert abs(opacity.grad[1].item()) > 0.0

    # 2. Control: old render_round_loss(..., band_outside_valid=True) leaks non-zero gradient onto Gaussian 0
    opacity.grad.zero_()
    rgb.grad.zero_()
    scale.grad.zero_()
    xyz.grad.zero_()
    l1_old, lp_old, dss_old, _, _ = render_round_loss(
        fg, [cam], lpips_fn=lpips_fn, obj_alpha=9.0, obj_band_px=10, band_outside_valid=True, use_ssim=True
    )
    (4.0 * (l1_old + 0.5 * dss_old + lp_old)).backward()
    assert abs(opacity.grad[0].item()) > 0.0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for synthetic thin-object training test")
def test_synthetic_thin_object_empty_masks_collapse_under_none_and_survive_under_rules_gpu(tmp_path: Path) -> None:
    """Empty masks in 10/12 views drive a thin object transparent under 'none', while views/pixels/both keep it visible."""
    ep = _write_thin_object_episode(
        tmp_path / "thin_ribbon.h5",
        recording_id="999-thin-ribbon/episode_0",
        num_frames=1,
        num_cameras=12,
        empty_mask_cams=set(range(10)),  # 10 of 12 views have empty masks (mirroring crepe-paper-cloth)
        hw=(64, 64),
    )
    # Short Phase A (1 epoch, 25 updates) to learn exact geometry first
    codec_cfg = CodecConfig.from_workspace(DEFORM_LO, DEFORM_HI, decoder_levels=2, grid=(16, 16, 16))
    phase_a_dir = tmp_path / "phase_a"
    phase_a_cfg = TrainConfig(
        n_epochs=1,
        iters=30,
        val_iters=1,
        val_interval=1,
        save_interval=1,
        checkpoint_every_updates=0,
        phase_a=2,
        phase_b=2,
        lr=1e-3,
        min_lr=1e-3,
        warmup=0,
        seed=1701,
        fast_loader=True,
        cache_mb=64.0,
        prefetch_steps=0,
        decode_workers=1,
        monitor_every_updates=0,
    )
    phase_a_ckpt = train_loop([ep], [ep], phase_a_dir, codec_cfg=codec_cfg, train_cfg=phase_a_cfg, device="cuda")

    # Run 60 updates of Phase B (frozen VAE, head trained with 4 sampled views/update) under all 4 rules
    results: dict[str, dict[str, float | bool]] = {}
    for rule in ("none", "views", "pixels", "both"):
        out_r = tmp_path / f"phase_b_{rule}"
        tcfg = TrainConfig(
            n_epochs=1,
            iters=60,
            val_iters=1,
            val_interval=1,
            save_interval=1,
            checkpoint_every_updates=0,
            phase_a=0,
            phase_b=5,
            lr=1e-3,
            min_lr=1e-3,
            warmup=0,
            render_views_per_step=4,
            seed=1701,
            fast_loader=True,
            cache_mb=64.0,
            prefetch_steps=0,
            decode_workers=1,
            view_support_rule=rule,
            support_inside_min=0.02,
            support_coverage_min=0.05,
            monitor_every_updates=30,
        )
        train_loop(
            [ep],
            [ep],
            out_r,
            codec_cfg=codec_cfg,
            train_cfg=tcfg,
            device="cuda",
            init_from_path=phase_a_ckpt,
        )
        mon_lines = [
            json.loads(ln)
            for ln in (out_r / "visibility_monitor.jsonl").read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        assert len(mon_lines) >= 2  # periodic at 30/60 + validation
        final_obj = mon_lines[-1]["per_object"]["999-thin-ribbon"]
        results[rule] = {
            "kept": float(final_obj["mean_kept_particles"]),
            "vis_frac": float(final_obj["visible_fraction"]),
            "med_opac": float(final_obj["median_opacity"]),
            "max_opac": float(final_obj["max_opacity"]),
            "warn": bool(final_obj["low_visibility_warning"]),
            "voxel_iou": float(final_obj["mean_voxel_iou"]),
        }

    # Under "none", 10/12 empty masks collapse visibility drastically vs all three rules
    assert results["none"]["voxel_iou"] >= 0.25
    assert results["none"]["vis_frac"] < 0.10
    assert results["none"]["warn"] is True
    for rule in ("views", "pixels", "both"):
        assert results[rule]["kept"] > results["none"]["kept"] * 3.0 + 10.0
        assert results[rule]["vis_frac"] > 0.40
        assert results[rule]["max_opac"] > 0.30
        assert results[rule]["warn"] is False

    # Also verify a frame with 0 usable views under Rule A trains geometric terms cleanly and logs the flag
    ep_zero = _write_thin_object_episode(
        tmp_path / "zero_usable.h5",
        recording_id="999-zero/episode_0",
        num_frames=1,
        num_cameras=4,
        empty_mask_cams={0, 1, 2, 3},
        hw=(64, 64),
    )
    out_zero = tmp_path / "zero_usable_out"
    tcfg_zero = TrainConfig(
        n_epochs=1,
        iters=2,
        val_iters=1,
        val_interval=1,
        save_interval=1,
        checkpoint_every_updates=0,
        phase_a=0,
        phase_b=5,
        lr=1e-4,
        min_lr=1e-4,
        warmup=0,
        render_views_per_step=4,
        seed=1701,
        fast_loader=True,
        cache_mb=64.0,
        prefetch_steps=0,
        decode_workers=1,
        view_support_rule="views",
        monitor_every_updates=0,
    )
    train_loop([ep_zero], [ep_zero], out_zero, codec_cfg=codec_cfg, train_cfg=tcfg_zero, device="cuda")
    upd = [json.loads(ln) for ln in (out_zero / "updates.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(upd) == 2
    assert all(u["n_usable_views"] == 0 and u["render_skipped_no_usable_views"] is True and u["n_render_views"] == 0 for u in upd)
    assert all(u["stepped"] is True for u in upd)
