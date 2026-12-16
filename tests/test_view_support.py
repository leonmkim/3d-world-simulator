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
from baseline.quarantine import (
    evaluate_recording_quarantine,
    main as quarantine_main,
    scan_manifest_quarantine,
    write_clean_manifest_tsv,
    write_quarantined_tsv,
)
from baseline.train_codec import (
    FastEpisodeLoader,
    FramePassSampler,
    ObjectEpisodeDataset,
    PhaseState,
    TrainConfig,
    _choose_view_positions,
    compute_step_loss,
    iter_epoch_prepared_steps,
    load_local_vgg_lpips,
    main as train_codec_main,
    pool_valid_depth,
    run_frozen_gradient_check,
    train_loop,
)
from baseline.view_support import (
    REMEDY_G_OBJ_ALPHA,
    REMEDY_G_OBJ_BAND_PX,
    REMEDY_G_SUPPORT_MODE,
    REMEDY_G_VIEW_SUPPORT_RULE,
    SUPERVISION_RECIPE_DEFAULT,
    SUPERVISION_RECIPE_REMEDY_G,
    ObjectVisibilityMonitor,
    ViewSupportConfig,
    compute_frame_view_support_from_reader,
    compute_frame_view_support_from_views,
    compute_unknown_pixel_mask,
    filter_cloud_cells_3d,
    inpaint_unknown_detached,
    project_cloud_to_view,
    render_round_loss_with_support,
    resolve_supervision_recipe_args,
    select_usable_view_positions,
)
from models.gsplat_render_loss import (
    _dilate,
    render_depth_loss,
    render_gaussians,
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

    # Now test exact zero gradient from excluded pixels AND zero artificial boundary jumps when
    # rendered (flat 0.2) and target (0.8) disagree across the mask cut, using per-image detached fill.
    rendered = torch.full((1, H, W, 3), 0.2, dtype=torch.float32, requires_grad=True)
    obj_mask = torch.zeros((H, W), dtype=torch.bool)
    obj_mask[8:24, 4:8] = True  # Right next to the excluded region (within 10px dilated foreground band!)
    objd = _dilate(obj_mask, 10)
    assert bool((objd & (~valid[0])).any())  # Confirm dilated band overlaps excluded region

    wmap = (valid[0].float() * (1.0 + 9.0 * objd.float())).unsqueeze(0)
    fill_r = inpaint_unknown_detached(rendered, valid)
    fill_t = inpaint_unknown_detached(target, valid)
    valid_3 = valid.unsqueeze(-1)
    rendered_win = torch.where(valid_3, rendered, fill_r)
    target_win = torch.where(valid_3, target, fill_t)

    # Flat render filled from its own valid side has ZERO artificial jump at the exclusion boundary!
    max_jump_y = float((rendered_win[:, 1:, :, :] - rendered_win[:, :-1, :, :]).abs().max().item())
    max_jump_x = float((rendered_win[:, :, 1:, :] - rendered_win[:, :, :-1, :]).abs().max().item())
    assert max_jump_y < 1e-6 and max_jump_x < 1e-6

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


def test_supervision_recipe_remedy_g_preset_and_conflict_refusal() -> None:
    """Variant G is one named setting; old behavior stays default; area balance stays opt-in and off."""
    cfg_default = TrainConfig()
    assert cfg_default.supervision_recipe == SUPERVISION_RECIPE_DEFAULT
    assert cfg_default.support_mode == "legacy"
    assert cfg_default.view_support_rule == "none"
    assert cfg_default.render_obj_band_px == 10
    assert cfg_default.render_obj_alpha == 9.0
    assert cfg_default.render_area_balance is False

    cfg_g = TrainConfig(supervision_recipe=SUPERVISION_RECIPE_REMEDY_G)
    assert cfg_g.supervision_recipe == SUPERVISION_RECIPE_REMEDY_G
    assert cfg_g.support_mode == REMEDY_G_SUPPORT_MODE == "carbon"
    assert cfg_g.view_support_rule == REMEDY_G_VIEW_SUPPORT_RULE == "both"
    assert cfg_g.render_obj_band_px == REMEDY_G_OBJ_BAND_PX == 0
    assert cfg_g.render_obj_alpha == REMEDY_G_OBJ_ALPHA == 9.0  # object pixel weight = 1 + 9 = 10
    assert cfg_g.render_area_balance is False
    assert cfg_g.monitor_every_updates == 250  # visibility monitor on by default with remedy_g
    # Round-trip through to_dict()
    assert TrainConfig(**cfg_g.to_dict()) == cfg_g

    # Contradictions refused in TrainConfig and CLI resolver
    with pytest.raises(ValueError, match="area-balanced"):
        TrainConfig(supervision_recipe="remedy_g", render_area_balance=True)
    with pytest.raises(ValueError, match="visibility monitor"):
        TrainConfig(supervision_recipe="remedy_g", monitor_every_updates=-1)

    res_g = resolve_supervision_recipe_args(supervision_recipe="remedy_g")
    assert res_g == {
        "supervision_recipe": "remedy_g",
        "view_support_rule": "both",
        "support_mode": "carbon",
        "render_obj_band_px": 0,
        "render_obj_alpha": 9.0,
        "render_area_balance": False,
        "monitor_every_updates": 250,
    }
    for bad_kw in (
        {"view_support_rule": "views"},
        {"support_mode": "legacy"},
        {"render_obj_band_px": 10},
        {"render_obj_alpha": 0.0},
        {"render_area_balance": True},
        {"monitor_every_updates": -1},
    ):
        with pytest.raises(ValueError):
            resolve_supervision_recipe_args(supervision_recipe="remedy_g", **bad_kw)

    # Area weighting remains an opt-in option under default
    res_area = resolve_supervision_recipe_args(supervision_recipe="default", render_area_balance=True)
    assert res_area["render_area_balance"] is True
    assert res_area["view_support_rule"] == "none"


def test_carbon_remedy_g_parity_on_reconstruct_v1_tight_crop_and_deeper_prefetch(tmp_path: Path) -> None:
    """Remedy G (carbon mode) matches bit-for-bit across stored vs reconstruct_v1/tight_crop_v1 and both loaders."""
    from tests.test_points_reconstruct import _write_paired_episodes

    stored_ep, recon_ep = _write_paired_episodes(tmp_path, n_frames=6, color_available=True)
    vs_cfg = TrainConfig(supervision_recipe="remedy_g").view_support_config()
    assert vs_cfg.mode == "carbon" and vs_cfg.rule == "both"

    with EpisodeReader(stored_ep) as r_s, EpisodeReader(recon_ep) as r_r:
        for slot in range(len(r_s)):
            pts_s = r_s.read_frame_points(slot, include_aux=False, compact_in_bounds=True)
            pts_r = r_r.read_frame_points(slot, include_aux=False, compact_in_bounds=True)
            assert np.array_equal(pts_s.xyz_model_in_bounds, pts_r.xyz_model_in_bounds)
            sup_s = compute_frame_view_support_from_reader(
                r_s, slot, pts_s.xyz_model_in_bounds, r_s.available_camera_indices(slot), vs_cfg
            )
            sup_r = compute_frame_view_support_from_reader(
                r_r, slot, pts_r.xyz_model_in_bounds, r_r.available_camera_indices(slot), vs_cfg
            )
            assert sup_s == sup_r
            views_r = r_r.read_frame_render_views(slot)
            sup_r_views = compute_frame_view_support_from_views(views_r, pts_r.xyz_model_in_bounds, vs_cfg)
            assert sup_r == sup_r_views

    # Deeper memory-bounded prefetch (prefetch_steps=4) under remedy_g matches bit-for-bit between stored & compact
    phase_b = PhaseState(
        epoch=10, name="phase_b_frozen_vae", seed_active=True, vae_frozen=True, particle_weight=1.0, encoder_frozen=True
    )
    pm = np.zeros(3, dtype=np.float32)
    ps = np.ones(3, dtype=np.float32)
    with (
        ObjectEpisodeDataset([stored_ep]) as ds_s,
        ObjectEpisodeDataset([recon_ep]) as ds_r,
        FastEpisodeLoader(ds_s, cache_mb=64.0, decode_workers=2) as fl_s,
        FastEpisodeLoader(ds_r, cache_mb=64.0, decode_workers=2) as fl_r,
    ):
        pf_stats: dict[str, int] = {}
        steps_s = list(
            iter_epoch_prepared_steps(
                fl_s,
                ep_start_step=0,
                iters=6,
                frame_sampler=FramePassSampler(len(ds_s), seed=1701),
                step_rng=np.random.default_rng(1701),
                phase=phase_b,
                pos_mean=pm,
                pos_std=ps,
                max_points=50_000,
                color_aug=False,
                render_views_per_step=1,
                prefetch_steps=4,
                prefetch_max_mb=64.0,
                view_support=vs_cfg,
            )
        )
        steps_r = list(
            iter_epoch_prepared_steps(
                fl_r,
                ep_start_step=0,
                iters=6,
                frame_sampler=FramePassSampler(len(ds_r), seed=1701),
                step_rng=np.random.default_rng(1701),
                phase=phase_b,
                pos_mean=pm,
                pos_std=ps,
                max_points=50_000,
                color_aug=False,
                render_views_per_step=1,
                prefetch_steps=4,
                prefetch_max_mb=64.0,
                view_support=vs_cfg,
                prefetch_stats=pf_stats,
            )
        )
        assert pf_stats["depth"] == 4
        assert len(steps_s) == len(steps_r) == 6
        for ss, sr in zip(steps_s, steps_r):
            assert ss.sampled_view_indices == sr.sampled_view_indices
            assert ss.n_usable_views == sr.n_usable_views
            assert np.array_equal(ss.prepared_points.pts1, sr.prepared_points.pts1)
            for vs, vr in zip(ss.selected_views, sr.selected_views):
                assert np.array_equal(vs.object_mask, vr.object_mask)
                assert np.array_equal(
                    compute_unknown_pixel_mask(vs, ss.frame_points.xyz_model_in_bounds, vs_cfg),
                    compute_unknown_pixel_mask(vr, sr.frame_points.xyz_model_in_bounds, vs_cfg),
                )


def _write_quarantine_fixture(
    path: Path,
    *,
    recording_id: str,
    role: str = "development_train",
    corrupted: bool = False,
    robot_occluded: bool = False,
    compact_reconstruct: bool = False,
    num_frames: int = 5,
) -> Path:
    """Create a stored-point or reconstruct_v1/tight_crop_v1 episode for testing the quarantine rule."""
    from baseline.points_reconstruct import (
        IMAGE_LAYOUT_TIGHT_CROP_V1,
        POINTS_LAYOUT_RECONSTRUCT_V1,
        compute_frame_points_digest,
        reconstruct_frame_points,
    )

    H, W = 96, 96
    V = 2
    center = (DEFORM_LO.astype(np.float64) + DEFORM_HI.astype(np.float64)) * 0.5
    K = np.zeros((V, 3, 3), dtype=np.float64)
    cam_T_w = np.zeros((V, 4, 4), dtype=np.float64)
    crops = np.repeat(np.array([[0, 0, W, H]], dtype=np.int32), V, axis=0)
    img_hw = np.repeat(np.array([[H, W]], dtype=np.int32), V, axis=0)
    for v in range(V):
        K[v] = np.array([[110.0, 0.0, W * 0.5], [0.0, 110.0, H * 0.5], [0.0, 0.0, 1.0]], dtype=np.float64)
        ang = 0.4 * v
        cam_pos = center + np.array([0.45 * np.sin(ang), -0.45 * np.cos(ang), 0.10], dtype=np.float64)
        cam_T_w[v] = _look_at_viewmat(cam_pos, center)

    # Dense in-bounds patch for cam 0 & cam 1 masks
    # Create depth + mask on cam 0 that reconstructs an in-bounds object patch (plus extra points if corrupted)
    if corrupted:
        # Large dense in-bounds patch spanning much of image (pixels [15:80, 15:80]),
        # while cam 1 mask only covers a tiny [15:30, 15:30] corner (so > 75% of projected cells fall outside mask!)
        # AND add out-of-workspace points (or out-of-bounds count in reconstruct_v1) so in_bounds_frac ~ 0.40 < 0.70.
        obj_cam0 = np.zeros((H, W), dtype=bool)
        obj_cam0[18:78, 18:78] = True
        obj_cam1 = np.zeros((H, W), dtype=bool)
        obj_cam1[42:54, 42:54] = True
    else:
        obj_cam0 = np.zeros((H, W), dtype=bool)
        obj_cam0[36:60, 36:60] = True
        obj_cam1 = np.zeros((H, W), dtype=bool)
        obj_cam1[36:60, 36:60] = True

    depth_mm_views = []
    mask_views = []
    rgb_views = []
    ign_views = []
    # Put points on the plane at z = 0.46 m in cam 0 (right at center, strictly inside DEFORM workspace)
    for v, om_base in enumerate((obj_cam0, obj_cam1)):
        ign = np.zeros((H, W), dtype=bool)
        om = om_base.copy()
        if robot_occluded and v == 1:
            # Robot occludes 75% of the object in cam 1 -> outside O_v alone is ~0.75 (>0.60),
            # but outside (O_v | I_v) is ~0.0 (NOT corrupted!).
            ign[36:60, 42:60] = True
            om[36:60, 42:60] = False
        d_mm = np.where(om, 460, 0).astype(np.uint16)
        rgb = np.zeros((H, W, 3), dtype=np.uint8)
        rgb[om] = np.array([200, 80, 60], dtype=np.uint8)
        depth_mm_views.append(d_mm)
        mask_views.append(om)
        rgb_views.append(rgb)
        ign_views.append(ign)

    # Rebuild with V = 3 views when corrupted so cam 0 supplies dense cloud and cams 1,2 have tiny masks (>80% outside)
    if corrupted:
        V = 3
        K = np.zeros((V, 3, 3), dtype=np.float64)
        cam_T_w = np.zeros((V, 4, 4), dtype=np.float64)
        crops = np.repeat(np.array([[0, 0, W, H]], dtype=np.int32), V, axis=0)
        img_hw = np.repeat(np.array([[H, W]], dtype=np.int32), V, axis=0)
        for v in range(V):
            K[v] = np.array([[110.0, 0.0, W * 0.5], [0.0, 110.0, H * 0.5], [0.0, 0.0, 1.0]], dtype=np.float64)
            ang = 0.05 * (v - 1)
            cam_pos = center + np.array([0.45 * np.sin(ang), -0.45 * np.cos(ang), 0.02], dtype=np.float64)
            cam_T_w[v] = _look_at_viewmat(cam_pos, center)
        om_big = np.zeros((H, W), dtype=bool)
        om_big[18:78, 18:78] = True
        om_tiny = np.zeros((H, W), dtype=bool)
        om_tiny[40:56, 40:56] = True
        mask_views = [om_big, om_tiny, om_tiny]
        depth_mm_views = [np.where(m, 450, 0).astype(np.uint16) for m in mask_views]
        rgb_views = [np.where(m[..., None], np.array([200, 80, 60], dtype=np.uint8), 0) for m in mask_views]
        ign_views = [np.zeros((H, W), dtype=bool) for _ in range(V)]

    xyz_rec, uv_rec, cam_rec, rgb_rec = reconstruct_frame_points(
        depth_mm_views,
        mask_views,
        rgb_views,
        K,
        cam_T_w,
        crops,
        np.ones(V, dtype=np.uint8),
        depth_unit_m=0.001,
    )
    n_in = int(len(xyz_rec))
    n_oob = int(n_in * 2) if corrupted else 0  # in_bounds_frac = 1/3 = 0.333 < 0.70 when corrupted
    n_tot = n_in + n_oob

    vlen_u8 = h5py.vlen_dtype(np.uint8)
    utf8 = h5py.string_dtype(encoding="utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as f:
        f.attrs["format_version"] = "wsim_episode_v1"
        f.attrs["source"] = "deform360"
        f.attrs["recording_id"] = recording_id
        f.attrs["case_id"] = "case_eval" if role == "evaluation_fit" else ""
        f.attrs["role"] = role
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
        f.attrs["depth_unit_m"] = 0.001
        f.create_dataset("model_T_world", data=np.eye(4, dtype=np.float64))
        f.create_dataset("frames/index", data=np.arange(num_frames, dtype=np.int64))
        f.create_dataset("cameras/name", data=np.array([f"cam_{v:02d}".encode() for v in range(V)]))
        f.create_dataset("cameras/K", data=K)
        f.create_dataset("cameras/camera_T_world", data=cam_T_w)
        f.create_dataset("cameras/image_size_hw", data=img_hw)
        f.create_dataset("exposures/available", data=np.ones((num_frames, V), dtype=np.uint8))

        g_img = f.create_group("images")
        g_img.create_dataset("crop_xyxy", data=crops)
        rgb_ds = g_img.create_dataset("rgb_png", shape=(num_frames, V), dtype=vlen_u8)
        obj_ds = g_img.create_dataset("object_png", shape=(num_frames, V), dtype=vlen_u8)
        depth_ds = g_img.create_dataset("depth_png", shape=(num_frames, V), dtype=vlen_u8)
        ign_ds = g_img.create_dataset("ignore_png", shape=(num_frames, V), dtype=vlen_u8)

        if compact_reconstruct:
            f.attrs["points_layout"] = POINTS_LAYOUT_RECONSTRUCT_V1
            f.attrs["image_layout"] = IMAGE_LAYOUT_TIGHT_CROP_V1
            g_img.attrs["image_layout"] = IMAGE_LAYOUT_TIGHT_CROP_V1
            tight_ds = g_img.create_dataset("tight_crop_xyxy", shape=(num_frames, V, 4), dtype=np.int32)
            for t in range(num_frames):
                for v in range(V):
                    ys, xs = np.nonzero(mask_views[v])
                    if len(ys) == 0:
                        tight_ds[t, v] = np.array([0, 0, 0, 0], dtype=np.int32)
                        obj_ds[t, v] = np.zeros((0,), dtype=np.uint8)
                        depth_ds[t, v] = np.zeros((0,), dtype=np.uint8)
                        rgb_ds[t, v] = np.zeros((0,), dtype=np.uint8)
                    else:
                        tx0, ty0, tx1, ty1 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
                        tight_ds[t, v] = np.array([tx0, ty0, tx1, ty1], dtype=np.int32)
                        obj_ds[t, v] = _encode_png((mask_views[v][ty0:ty1, tx0:tx1].astype(np.uint8) * 255))
                        depth_ds[t, v] = _encode_png(depth_mm_views[v][ty0:ty1, tx0:tx1])
                        rgb_ds[t, v] = _encode_png(rgb_views[v][ty0:ty1, tx0:tx1])
                    ign_ds[t, v] = _encode_png(ign_views[v].astype(np.uint8) * 255)
            digest = compute_frame_points_digest(xyz_rec, uv_rec, cam_rec, rgb_rec)
            g_pts = f.create_group("points")
            g_pts.attrs["points_layout"] = POINTS_LAYOUT_RECONSTRUCT_V1
            g_pts.create_dataset("frame_sha256", data=np.array([digest] * num_frames, dtype=object), dtype=utf8)
            g_pts.create_dataset("n_points_total", data=np.full((num_frames,), n_tot, dtype=np.int64))
            g_pts.create_dataset("n_points_in_bounds", data=np.full((num_frames,), n_in, dtype=np.int64))
            g_pts.create_dataset("n_points_out_of_bounds", data=np.full((num_frames,), n_oob, dtype=np.int64))
        else:
            for t in range(num_frames):
                for v in range(V):
                    obj_ds[t, v] = _encode_png(mask_views[v].astype(np.uint8) * 255)
                    depth_ds[t, v] = _encode_png(depth_mm_views[v])
                    rgb_ds[t, v] = _encode_png(rgb_views[v])
                    ign_ds[t, v] = _encode_png(ign_views[v].astype(np.uint8) * 255)
            if n_oob > 0:
                oob_pts = np.tile(np.array([[5.0, 5.0, 5.0]], dtype=np.float32), (n_oob, 1))
                oob_rgb = np.zeros((n_oob, 3), dtype=np.uint8)
                frame_xyz = np.concatenate([xyz_rec, oob_pts], axis=0)
                frame_rgb = np.concatenate([rgb_rec, oob_rgb], axis=0)
            else:
                frame_xyz = xyz_rec
                frame_rgb = rgb_rec
            offsets = np.arange(0, (num_frames + 1) * len(frame_xyz), len(frame_xyz), dtype=np.int64)
            f.create_dataset("points/offsets", data=offsets)
            f.create_dataset("points/xyz", data=np.concatenate([frame_xyz] * num_frames, axis=0))
            f.create_dataset("points/rgb", data=np.concatenate([frame_rgb] * num_frames, axis=0))
    return path


def test_quarantine_rule_cli_and_reconstruct_v1(tmp_path: Path) -> None:
    """Quarantine rule catches corrupted training clouds on stored AND compact files, spares robot-occluded & eval."""
    ep_clean_stored = _write_quarantine_fixture(
        tmp_path / "clean_stored.h5", recording_id="001-rope/ep0", corrupted=False, compact_reconstruct=False
    )
    ep_clean_compact = _write_quarantine_fixture(
        tmp_path / "clean_compact.h5", recording_id="001-rope/ep1", corrupted=False, compact_reconstruct=True
    )
    ep_occ_train = _write_quarantine_fixture(
        tmp_path / "robot_occluded.h5", recording_id="lab/ep_occ", corrupted=False, robot_occluded=True, compact_reconstruct=False
    )
    ep_bad_stored = _write_quarantine_fixture(
        tmp_path / "corrupt_stored.h5", recording_id="148-paper/ep4_stored", corrupted=True, compact_reconstruct=False
    )
    ep_bad_compact = _write_quarantine_fixture(
        tmp_path / "corrupt_compact.h5", recording_id="148-paper/ep4_compact", corrupted=True, compact_reconstruct=True
    )
    ep_bad_eval = _write_quarantine_fixture(
        tmp_path / "corrupt_eval.h5",
        recording_id="148-paper/ep_eval",
        role="evaluation_fit",
        corrupted=True,
        compact_reconstruct=True,
    )

    manifest = tmp_path / "inputs.tsv"
    manifest.write_text(
        "path\trecording_id\trole\n"
        f"{ep_clean_stored.name}\t001-rope/ep0\tdevelopment_train\n"
        f"{ep_clean_compact.name}\t001-rope/ep1\tdevelopment_train\n"
        f"{ep_occ_train.name}\tlab/ep_occ\tdevelopment_train\n"
        f"{ep_bad_stored.name}\t148-paper/ep4_stored\tdevelopment_train\n"
        f"{ep_bad_compact.name}\t148-paper/ep4_compact\tdevelopment_train\n"
        f"{ep_bad_eval.name}\t148-paper/ep_eval\tevaluation_fit\n",
        encoding="utf-8",
    )

    q_tsv = tmp_path / "quarantined.tsv"
    all_tsv = tmp_path / "all_scan.tsv"
    clean_tsv = tmp_path / "clean_inputs.tsv"
    rc = quarantine_main([
        "--manifest", str(manifest),
        "--out", str(q_tsv),
        "--all-out", str(all_tsv),
        "--clean-manifest-out", str(clean_tsv),
        "--decode-workers", "2",
    ])
    assert rc == 0
    assert q_tsv.is_file() and all_tsv.is_file() and clean_tsv.is_file()

    import csv
    with q_tsv.open("r", encoding="utf-8") as fh:
        q_rows = list(csv.DictReader(fh, delimiter="\t"))
    by_rec = {r["recording_id"]: r for r in q_rows}
    # Only the two corrupted development_train files are quarantined; eval is flagged_non_train (excluded=false)
    assert set(by_rec.keys()) == {"148-paper/ep4_stored", "148-paper/ep4_compact", "148-paper/ep_eval"}
    assert by_rec["148-paper/ep4_stored"]["status"] == "quarantined"
    assert by_rec["148-paper/ep4_stored"]["excluded"] == "true"
    assert by_rec["148-paper/ep4_compact"]["status"] == "quarantined"
    assert by_rec["148-paper/ep4_compact"]["excluded"] == "true"
    assert by_rec["148-paper/ep4_compact"]["points_layout"] == "reconstruct_v1"
    assert by_rec["148-paper/ep4_compact"]["image_layout"] == "tight_crop_v1"
    assert float(by_rec["148-paper/ep4_compact"]["in_bounds_frac_med"]) < 0.70
    assert float(by_rec["148-paper/ep4_compact"]["proj_outside_mask_ign_med"]) > 0.60
    # Stored and compact corrupted recordings produce identical metrics!
    assert abs(
        float(by_rec["148-paper/ep4_stored"]["in_bounds_frac_med"])
        - float(by_rec["148-paper/ep4_compact"]["in_bounds_frac_med"])
    ) < 1e-6
    assert abs(
        float(by_rec["148-paper/ep4_stored"]["proj_outside_mask_ign_med"])
        - float(by_rec["148-paper/ep4_compact"]["proj_outside_mask_ign_med"])
    ) < 1e-6
    # Benchmark evaluation_fit is NEVER excluded
    assert by_rec["148-paper/ep_eval"]["status"] == "flagged_non_train"
    assert by_rec["148-paper/ep_eval"]["excluded"] == "false"

    # Clean manifest excludes ONLY the 2 quarantined development_train rows, keeping clean, robot-occluded, AND eval!
    with clean_tsv.open("r", encoding="utf-8") as fh:
        clean_rows = list(csv.DictReader(fh, delimiter="\t"))
    assert [r["recording_id"] for r in clean_rows] == [
        "001-rope/ep0",
        "001-rope/ep1",
        "lab/ep_occ",
        "148-paper/ep_eval",
    ]


def _check_boundary_jumps(raw_hw3: torch.Tensor, filled_hw3: torch.Tensor, valid_hw: torch.Tensor) -> tuple[int, float, float]:
    """Return (n_created_gt_015, max_filled_bnd_jump, max_raw_bnd_jump) across both image axes."""
    n_created = 0
    max_fil_bnd = 0.0
    max_raw_bnd = 0.0
    for axis in (0, 1):
        if axis == 0:
            d_raw = (raw_hw3[1:, :, :] - raw_hw3[:-1, :, :]).abs().max(dim=-1).values
            d_fil = (filled_hw3[1:, :, :] - filled_hw3[:-1, :, :]).abs().max(dim=-1).values
            bnd = valid_hw[1:, :] ^ valid_hw[:-1, :]
        else:
            d_raw = (raw_hw3[:, 1:, :] - raw_hw3[:, :-1, :]).abs().max(dim=-1).values
            d_fil = (filled_hw3[:, 1:, :] - filled_hw3[:, :-1, :]).abs().max(dim=-1).values
            bnd = valid_hw[:, 1:] ^ valid_hw[:, :-1]
        n_created += int(((d_raw < 0.01) & (d_fil > 0.15)).sum().item())
        if bool(bnd.any()):
            max_fil_bnd = max(max_fil_bnd, float(d_fil[bnd].max().item()))
            max_raw_bnd = max(max_raw_bnd, float(d_raw[bnd].max().item()))
    return n_created, max_fil_bnd, max_raw_bnd


def test_rule_b_per_image_fill_no_boundary_jumps_synthetic_and_real_probe() -> None:
    """Verify per-image detached fill eliminates M1 boundary edges on disagreeing inputs and real 148/5 frame 118."""
    # 1. Synthetic disagreeing render (0.2) vs target (0.8) with interior cut
    H, W = 64, 64
    valid = torch.ones((1, H, W), dtype=torch.bool)
    valid[:, 16:48, 20:44] = False
    rend_flat = torch.full((1, H, W, 3), 0.2, dtype=torch.float32)
    targ_flat = torch.full((1, H, W, 3), 0.8, dtype=torch.float32)
    fill_r = inpaint_unknown_detached(rend_flat, valid)
    rend_win = torch.where(valid.unsqueeze(-1), rend_flat, fill_r)
    n_c, max_f, max_r = _check_boundary_jumps(rend_flat[0], rend_win[0], valid[0])
    assert n_c == 0 and max_f <= max_r + 1e-6

    # 2. Synthetic smooth gradient render with mask cut inside bright target strip
    yy, xx = torch.meshgrid(torch.linspace(0.0, 0.3, H), torch.linspace(0.0, 0.3, W), indexing="ij")
    rend_grad = torch.stack([yy, xx, 0.5 * (yy + xx)], dim=-1).unsqueeze(0)
    fill_g = inpaint_unknown_detached(rend_grad, valid)
    rend_grad_win = torch.where(valid.unsqueeze(-1), rend_grad, fill_g)
    n_cg, max_fg, max_rg = _check_boundary_jumps(rend_grad[0], rend_grad_win[0], valid[0])
    assert n_cg == 0
    assert max_fg <= max_rg + 0.02

    # 3. Auditor's real-frame probe on 148-crepe-paper-cloth/episode_5 frame 118 when staged locally (pbody/GRASP)
    candidate_pairs = [
        (
            Path("/mnt/data0/leonmkim/wsim_remedy_g/s3_data/148-crepe-paper-cloth/episode_5/episode.h5"),
            Path("/mnt/data0/leonmkim/wsim_remedy_g/s3_data/model_9.pth"),
        ),
        (
            Path("/mnt/kostas-graid/datasets/leonmkim/belt_perception_shared/world_simulator_baseline_20261215/inputs/three_objects_train_v1/148-crepe-paper-cloth/episode_5/episode.h5"),
            Path("/mnt/kostas-graid/datasets/leonmkim/runs/world_simulator_baseline_20261215/sprint1/S3/s3-obs-s1701-grasp-fast-r1/grasp_only_checkpoints/model_9.pth"),
        ),
    ]
    if torch.cuda.is_available():
        for ep_p, ck_p in candidate_pairs:
            if ep_p.is_file() and ck_p.is_file():
                device = torch.device("cuda")
                ck = torch.load(ck_p, map_location="cpu", weights_only=True)
                codec = build_object_codec(CodecConfig(**ck["codec_config"]), device=device)
                codec.vae.load_state_dict(ck["model_state_dict"])
                codec.head.load_state_dict(ck["seed_head_state_dict"])
                codec.eval()
                pos_mean = np.asarray(ck["pos_mean"], dtype=np.float32)
                pos_std = np.asarray(ck["pos_std"], dtype=np.float32)
                with EpisodeReader(ep_p) as r:
                    sl = r.slot_for_frame(118)
                    pts = r.read_frame_points(sl)
                    views = r.read_frame_render_views(sl)
                vs_cfg = ViewSupportConfig(rule="both", mode="carbon")
                sup = compute_frame_view_support_from_views(views, pts.xyz_model_in_bounds, vs_cfg)
                usable_views = [views[i] for i, s in enumerate(sup) if s.usable]
                assert usable_views
                centers = filter_cloud_cells_3d(
                    pts.xyz_model_in_bounds, cell_m=vs_cfg.voxel_cell_m, min_nbr_points=vs_cfg.min_nbr_points
                )
                with torch.no_grad():
                    p = pts.xyz_model_in_bounds[: codec.cfg.max_points]
                    c = pts.rgb_u8_in_bounds[: codec.cfg.max_points].astype(np.float32) / 127.5 - 1.0
                    mean = codec.encode_normalized(
                        torch.from_numpy(((p - pos_mean) / pos_std)[None]).to(device),
                        torch.from_numpy(c[None]).to(device),
                        pos_mean=pos_mean,
                        pos_std=pos_std,
                    )
                    occ_m = codec.vae.encoder._compute_bottleneck_occ_mask(
                        torch.from_numpy(p).to(device), batch_size=1
                    )
                    out = codec.decode_cells(mean, occ_mask_0=occ_m, use_gt_mask=False)
                    seeds = (out[f"scene_occ_{codec.finest_level}"][:, 0] > 0.0).nonzero(as_tuple=False).long()[
                        : codec.cfg.max_seeds
                    ]
                    rg, _ = codec.head(out["feat_finest"], seeds, codec.bounds_min, codec.spacing_fine)
                    rgb01 = (rg["rgb"].reshape(-1, 3).clamp(-1, 1) + 1.0) * 0.5
                    total_created = 0
                    for v in usable_views:
                        unk = compute_unknown_pixel_mask(
                            v, pts.xyz_model_in_bounds, vs_cfg, precomputed_cell_centers=centers
                        )
                        valid_hw = torch.from_numpy(~unk).to(device)
                        rend, _ = render_gaussians(
                            rg["xyz"].reshape(-1, 3),
                            rg["scale"].reshape(-1, 3),
                            rg["opacity"].reshape(-1),
                            rgb01,
                            torch.from_numpy(v.viewmat_model).to(device).unsqueeze(0),
                            torch.from_numpy(v.K_crop).to(device).unsqueeze(0),
                            v.width,
                            v.height,
                            quats=rg["quat"].reshape(-1, 4),
                        )
                        fill_real = inpaint_unknown_detached(rend, valid_hw.unsqueeze(0))
                        win_real = torch.where(valid_hw.unsqueeze(0).unsqueeze(-1), rend, fill_real)
                        n_cr, max_fb, max_rb = _check_boundary_jumps(rend[0], win_real[0], valid_hw)
                        total_created += n_cr
                        assert max_fb <= max_rb + 1e-4, f"{v.name}: filled jump {max_fb} > raw jump {max_rb}"
                    assert total_created == 0
                break


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for monitor overlap/coverage rendering probe")
def test_visibility_monitor_warns_on_zero_overlap_and_coverage_when_all_particles_kept(tmp_path: Path) -> None:
    """A model keeping 100% of particles at sub-threshold opacity (zero rendered overlap/coverage) MUST warn."""
    ep = _write_thin_object_episode(tmp_path / "mon_probe.h5", num_frames=1, num_cameras=4, empty_mask_cams={0})
    device = torch.device("cuda")
    with ObjectEpisodeDataset([ep]) as ds:
        pos_mean, pos_std = ds.compute_norm_params(seed=0)
        codec = build_object_codec(CodecConfig.from_workspace(ds.workspace.min_m, ds.workspace.max_m), device=device)

        # Wrap codec head so every particle is kept (opacity=0.01 > 0.005, small scale) yet rendered alpha << 0.5
        orig_head_forward = codec.head.forward

        def _faint_head(feat, seeds, bmin, vsize):
            r, info = orig_head_forward(feat, seeds, bmin, vsize)
            r = dict(r)
            r["opacity"] = torch.full_like(r["opacity"], 0.01)
            r["scale"] = torch.full_like(r["scale"], 0.001)
            return r, info

        codec.head.forward = _faint_head  # type: ignore[method-assign]
        # Force intact voxel geometry by patching decode_cells finest occupancy logits to match observed occupancy
        orig_decode = codec.decode_cells

        def _exact_geom_decode(mean, occ_mask_0=None, use_gt_mask=False):
            out = orig_decode(mean, occ_mask_0=occ_mask_0, use_gt_mask=use_gt_mask)
            # Load observed mask from frame 0 to guarantee voxel_iou == 1.0
            from models.losses import compute_occupancy_targets

            pts0, _, _ = ds.get_frame(0)
            pts_t = torch.from_numpy(pts0.xyz_model_in_bounds[: codec.cfg.max_points][None]).to(device)
            obs = compute_occupancy_targets(pts_t, codec.bounds_min, codec.bounds_max, codec.grid_shapes)[-1]
            out[f"scene_occ_{codec.finest_level}"] = torch.where(obs > 0.5, 5.0, -5.0)
            return out

        codec.decode_cells = _exact_geom_decode  # type: ignore[method-assign]

        mon = ObjectVisibilityMonitor(
            ds,
            pos_mean=pos_mean,
            pos_std=pos_std,
            support_cfg=ViewSupportConfig(rule="both", mode="carbon"),
            out_dir=tmp_path / "mon_out",
        )
        rec = mon.evaluate(
            codec,
            global_step=250,
            epoch=10,
            phase_name="phase_b_frozen_vae",
            trigger="periodic",
            seed_active=True,
            device=device,
        )
        obj_stats = next(iter(rec["per_object"].values()))
        assert obj_stats["visible_fraction"] == 1.0
        assert obj_stats["mean_voxel_iou"] == 1.0
        assert obj_stats["supported_overlap"] == 0.0
        assert obj_stats["supported_coverage"] == 0.0
        assert obj_stats["low_visibility_warning"] is True
        assert "supported_overlap" in obj_stats["low_visibility_reasons"]
        assert "supported_coverage" in obj_stats["low_visibility_reasons"]
        assert len(rec["warnings"]) == 1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for --check-only remedy_g GPU check")
def test_check_only_with_remedy_g_applies_view_filtering_and_unknown_pixels_gpu(tmp_path: Path) -> None:
    """--check-only --supervision-recipe remedy_g must apply carbon view filtering and unknown-pixel masking."""
    ep = _write_thin_object_episode(
        tmp_path / "check_only_ep.h5",
        num_frames=1,
        num_cameras=6,
        empty_mask_cams={0, 1, 2},
        partial_mask_cams={3},
    )
    out_dir = tmp_path / "check_only_out"
    rc = train_codec_main(
        [
            "--train-episodes",
            str(ep),
            "--out-dir",
            str(out_dir),
            "--supervision-recipe",
            "remedy_g",
            "--check-only",
            "--render-views-per-step",
            "4",
            "--device",
            "cuda",
        ]
    )
    assert rc == 0
    doc = json.loads((out_dir / "check_only.json").read_text(encoding="utf-8"))
    assert doc["train_config"]["supervision_recipe"] == "remedy_g"
    assert doc["train_config"]["support_mode"] == "carbon"
    assert doc["train_config"]["view_support_rule"] == "both"
    phase_b = doc["phases"][1]
    assert phase_b["view_support_rule"] == "both"
    assert phase_b["render_band_outside_valid"] is False
    assert phase_b["render_obj_band_px"] == 0
    assert phase_b["render_obj_alpha"] == 9.0
    assert phase_b["n_usable_views"] == 3  # 3 empty-mask views excluded out of 6
    assert phase_b["n_render_views"] == 3
    assert phase_b["loss_finite"] is True
    assert phase_b["grad_finite"] is True
    assert phase_b["weights_unchanged"] is True
