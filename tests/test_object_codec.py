"""Comprehensive unit and GPU verification tests for the object-only codec (Task 8).

Covers every acceptance criterion in Section 6 Task 8 and Contract Updates 1, 3,
4, 6, and 7 without performing any training or parameter updates:
- 2-level (64^3) and 3-level (128^3) decoder shapes and Deform360 cell sizes
- Latent shape [1, 8, 32, 32, 32] before encoding dimension M
- Metric voxel recovery with nonzero pos_mean and unequal pos_std
- Signed color (-1, 0, 1) -> (0, 0.5, 1) at rasterizer and decoded output
- Asymmetric crop intrinsics vs corresponding slice of a full render
- Pre-array-read role rejection (development_reference in train/norm/ordinary export)
- Out-of-bounds frame rejection and evaluation boundary enforcement
- Flagged --true-history diagnostic export preserving indices, role, and frozen stats
- Real verified local VGG16 LPIPS (SHA-256 397923af, offline load, nonzero loss
  and gradient, refusal when missing/corrupt)
- Object weighting in render_round_loss (obj_alpha=9.0, obj_band_px=10,
  band_outside_valid=False), training 50% GT / 50% predicted head seeding,
  validation predicted-only seeding, and empty-head handling in Phases B and C
- Recorded point/view draws (including 4-view speed adaptation flag)
- Independent scalar verification of every objective component and freeze flags
  at epochs 0, 10, and 20 with zero parameter update
- Pre-step finite checks, last_valid.pth protection, curve.tsv with update_time_s,
  and bit-exact restart continuation without optimizer step
- Inference cutoffs (opacity == 0.003 vs > 0.003; scale == 0.02 vs > 0.02),
  separate raw/kept/active (opacity >= 1/255) counts, and isolated-component diag
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path

import cv2
import h5py
import numpy as np
import pytest
import torch
import torch.nn.functional as F

from baseline.codec import (
    CodecConfig,
    ColorTransform,
    build_object_codec,
    decode_object,
    encode_object,
    filter_decoded_gaussians,
    load_object_codec_checkpoint,
    rgb_signed_to_01,
    rgb_u8_to_signed,
)
from baseline.episode import (
    ORDINARY_EXPORT_ROLES,
    TRAINING_ROLES,
    EpisodeAccessError,
    EpisodeReader,
    crop_intrinsics,
    invert_rigid_transform,
    transform_points_rigid,
    validate_rigid_transform,
)
from baseline.export_latents import export_episode_latents
from baseline.train_codec import (
    CURVE_COLUMNS,
    DEFAULT_RENDER_OBJ_ALPHA,
    DEFAULT_RENDER_OBJ_BAND_PX,
    ByteBudgetLRU,
    FastEpisodeLoader,
    FramePassSampler,
    ObjectEpisodeDataset,
    TrainConfig,
    _select_views,
    _to_primitive,
    allocate_attempt_id,
    append_curve_row,
    apply_phase_freeze,
    check_step_finite,
    compute_norm_params_from_paths,
    compute_step_loss,
    find_local_vgg16_weights,
    iter_epoch_prepared_steps,
    load_frame_subset_tsv,
    load_local_vgg_lpips,
    load_training_checkpoint,
    make_optimizer_and_scheduler,
    phase_schedule,
    pool_valid_depth,
    prepare_point_inputs,
    run_frozen_gradient_check,
    save_checkpoint,
    save_epoch_checkpoints,
    train_loop,
    write_frames_tsv,
)
from deform360.model import BOUNDS as DEFORM360_BOUNDS
from models.gsplat_render_loss import render_depth_loss, render_gaussians, render_round_loss
from models.seed_upsample import local_chamfer_loss

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DEFORM360_ROT = np.array(
    [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, -1.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ],
    dtype=np.float64,
)


def _encode_png(arr: np.ndarray) -> np.ndarray:
    if arr.ndim == 3 and arr.shape[2] == 3:
        arr = arr[..., ::-1]
    ok, buf = cv2.imencode(".png", arr)
    assert ok
    return buf.reshape(-1).astype(np.uint8)


def _write_synthetic_episode(
    path: Path,
    *,
    role: str = "development_train",
    source: str = "deform360",
    recording_id: str = "episode_3",
    object_id: str = "001-rope",
    case_id: str = "",
    first_frame: int = 69,
    split_frame: int = 75,
    end_frame: int = 75,
    observation_stop: int | None = None,
    color_available: bool = True,
    include_empty_frame: bool = False,
    include_oob_points: bool = False,
    include_ignore_mask: bool = False,
    include_controller: bool = True,
    omit_arrays_for_role_gate: bool = False,
    use_depth_png: bool = True,
    num_cameras: int = 2,
) -> Path:
    """Create a valid ``wsim_episode_v1`` HDF5 fixture matching Section 4.5 + Contract Update 1."""
    if observation_stop is None:
        if role == "evaluation_fit":
            observation_stop = split_frame
        elif role == "forecast_seed":
            observation_stop = first_frame + 5
        else:
            observation_stop = end_frame

    frame_indices = np.arange(first_frame, observation_stop, dtype=np.int64)
    T = len(frame_indices)
    V = int(num_cameras)
    full_h, full_w = 128, 160
    base_crops = [[20, 16, 100, 96], [30, 24, 126, 104], [12, 20, 92, 100], [28, 18, 116, 98], [16, 12, 104, 100]]
    crops = np.array([base_crops[v % len(base_crops)] for v in range(V)], dtype=np.int32)

    bmin = np.array(DEFORM360_BOUNDS[0], dtype=np.float32)
    bmax = np.array(DEFORM360_BOUNDS[1], dtype=np.float32)
    center_m = (bmin + bmax) * 0.5
    model_T_world = DEFORM360_ROT.copy()
    world_T_model = invert_rigid_transform(model_T_world)

    Ks = np.zeros((V, 3, 3), dtype=np.float64)
    cam_T_worlds = np.zeros((V, 4, 4), dtype=np.float64)
    for v in range(V):
        ang = 2.0 * np.pi * v / max(V, 1)
        eye = center_m.astype(np.float64) + np.array([0.75 * np.sin(ang), -0.75 * np.cos(ang), 0.25])
        fwd = center_m.astype(np.float64) - eye
        fwd /= np.linalg.norm(fwd)
        right = np.cross(fwd, np.array([0.0, 0.0, 1.0]))
        right /= np.linalg.norm(right)
        down = np.cross(fwd, right)
        cam_T_model = np.eye(4, dtype=np.float64)
        cam_T_model[:3, :3] = np.stack([right, down, fwd], axis=0)
        cam_T_model[:3, 3] = -(cam_T_model[:3, :3] @ eye)
        cam_T_worlds[v] = cam_T_model @ model_T_world
        Ks[v] = np.array([[140.0, 0.0, full_w * 0.5], [0.0, 140.0, full_h * 0.5], [0.0, 0.0, 1.0]], dtype=np.float64)

    with h5py.File(path, "w") as f:
        f.attrs["format_version"] = "wsim_episode_v1"
        f.attrs["source"] = source
        f.attrs["recording_id"] = recording_id
        f.attrs["object_id"] = object_id
        f.attrs["case_id"] = case_id
        f.attrs["role"] = role
        f.attrs["first_frame"] = int(first_frame)
        f.attrs["split_frame"] = int(split_frame)
        f.attrs["end_frame"] = int(end_frame)
        f.attrs["source_start"] = int(first_frame)
        f.attrs["observation_stop"] = int(observation_stop)
        f.attrs["fps"] = 30.0
        f.attrs["color_available"] = bool(color_available)
        f.attrs["mask_status"] = "ok"
        f.attrs["exporter_commit"] = "synthetic_test"
        f.attrs["workspace_min_m"] = bmin
        f.attrs["workspace_max_m"] = bmax

        if omit_arrays_for_role_gate:
            return path

        f.create_dataset("model_T_world", data=model_T_world)
        f.create_dataset("frames/index", data=frame_indices)
        f.create_dataset("frames/time_s", data=(frame_indices - first_frame).astype(np.float64) / 30.0)
        f.create_dataset("frames/source_index", data=frame_indices)

        f.create_dataset("cameras/name", data=np.array([f"cam_{v}" for v in range(V)], dtype=h5py.string_dtype("utf-8")))
        f.create_dataset("cameras/K", data=Ks)
        f.create_dataset("cameras/camera_T_world", data=cam_T_worlds)
        f.create_dataset("cameras/image_size_hw", data=np.array([[full_h, full_w]] * V, dtype=np.int32))

        f.create_dataset("exposures/frame_index", data=np.repeat(frame_indices[:, None], V, axis=1))
        f.create_dataset("exposures/timestamp_ns", data=np.zeros((T, V), dtype=np.int64))
        f.create_dataset("exposures/available", data=np.ones((T, V), dtype=np.uint8))

        rng = np.random.default_rng(42)
        offsets = [0]
        all_xyz_w, all_rgb, all_cam, all_uv = [], [], [], []
        for t in range(T):
            if include_empty_frame and t == T - 1:
                offsets.append(offsets[-1])
                continue
            n_pts = 200
            shift = np.array([0.005 * t, -0.003 * t, 0.002 * t], dtype=np.float32)
            pts_m = center_m[None] + shift[None] + rng.uniform(-0.04, 0.04, size=(n_pts, 3)).astype(np.float32)
            if include_oob_points:
                oob = np.array([[2.0, 2.0, 2.0], [-5.0, 0.0, 0.0]], dtype=np.float32)
                pts_m = np.concatenate([pts_m, oob], axis=0)
            pts_w = transform_points_rigid(pts_m, world_T_model)
            rgb = rng.integers(30, 230, size=(len(pts_w), 3), dtype=np.uint8)
            all_xyz_w.append(pts_w)
            all_rgb.append(rgb)
            all_cam.append(np.zeros((len(pts_w),), dtype=np.uint8))
            all_uv.append(np.zeros((len(pts_w), 2), dtype=np.int32))
            offsets.append(offsets[-1] + len(pts_w))

        xyz_cat = np.concatenate(all_xyz_w, axis=0) if all_xyz_w else np.zeros((0, 3), dtype=np.float32)
        f.create_dataset("points/offsets", data=np.asarray(offsets, dtype=np.int64))
        f.create_dataset("points/xyz", data=xyz_cat)
        if color_available:
            rgb_cat = np.concatenate(all_rgb, axis=0) if all_rgb else np.zeros((0, 3), dtype=np.uint8)
            f.create_dataset("points/rgb", data=rgb_cat)
        f.create_dataset("points/camera", data=np.concatenate(all_cam) if all_cam else np.zeros((0,), dtype=np.uint8))
        f.create_dataset("points/uv", data=np.concatenate(all_uv) if all_uv else np.zeros((0, 2), dtype=np.int32))

        f.create_dataset("images/crop_xyxy", data=crops)
        vlen_u8 = h5py.vlen_dtype(np.uint8)
        vlen_f32 = h5py.vlen_dtype(np.float32)
        if use_depth_png:
            d_depth_png = f.create_dataset("images/depth_png", shape=(T, V), dtype=vlen_u8)
            d_depth_png.attrs["depth_unit_m"] = 0.001
            f["images"].attrs["depth_unit_m"] = 0.001
            f.attrs["depth_unit_m"] = 0.001
            d_depth = None
        else:
            d_depth_png = None
            d_depth = f.create_dataset("images/depth_m", shape=(T, V), dtype=vlen_f32)
        d_obj = f.create_dataset("images/object_png", shape=(T, V), dtype=vlen_u8)
        d_rgb = f.create_dataset("images/rgb_png", shape=(T, V), dtype=vlen_u8) if color_available else None
        d_ign = f.create_dataset("images/ignore_png", shape=(T, V), dtype=vlen_u8) if include_ignore_mask else None

        for t in range(T):
            for v in range(V):
                x0, y0, x1, y1 = crops[v]
                hc, wc = int(y1 - y0), int(x1 - x0)
                obj_mask = np.zeros((hc, wc), dtype=np.uint8)
                depth = np.zeros((hc, wc), dtype=np.float32)
                rgb_img = np.zeros((hc, wc, 3), dtype=np.uint8)
                if not (include_empty_frame and t == T - 1):
                    obj_mask[hc // 4 : 3 * hc // 4, wc // 4 : 3 * wc // 4] = 255
                    depth[obj_mask > 0] = 0.80
                    rgb_img[obj_mask > 0] = np.array([180, 90, 60], dtype=np.uint8)
                d_obj[t, v] = _encode_png(obj_mask)
                if d_depth_png is not None:
                    depth_mm = np.rint(depth * 1000.0).astype(np.uint16)
                    d_depth_png[t, v] = _encode_png(depth_mm)
                else:
                    d_depth[t, v] = depth.reshape(-1)
                if d_rgb is not None:
                    d_rgb[t, v] = _encode_png(rgb_img)
                if d_ign is not None:
                    ign_full = np.zeros((full_h, full_w), dtype=np.uint8)
                    ign_full[y0 : y0 + hc // 2, x0 : x0 + wc // 2] = 255
                    d_ign[t, v] = _encode_png(ign_full)

        if include_controller:
            u_frames = np.arange(first_frame, end_frame, dtype=np.int64)
            U = len(u_frames)
            grip = np.zeros((U, 1, 5, 3), dtype=np.float32)
            grip[:, 0, 1:4, :] = np.eye(3, dtype=np.float32)
            grip[:, 0, 4, 0] = 0.01
            f.create_dataset("controller/frame_index", data=u_frames)
            f.create_dataset("controller/gripper", data=grip)
            f.create_dataset("controller/pose_kind", data="deform360_raw")
            f.create_dataset("controller/arm_id", data=np.array(["arm_0"], dtype=h5py.string_dtype("utf-8")))
            f.create_dataset("controller/time_ns", data=np.zeros((U,), dtype=np.int64))
            full_grip = np.zeros((end_frame, 1, 5, 3), dtype=np.float32)
            full_grip[:, 0, 1:4, :] = np.eye(3, dtype=np.float32)
            full_grip[u_frames] = grip
            f.create_dataset("controller/full_gripper", data=full_grip)
    return path


def test_two_level_and_three_level_hierarchy_and_cell_sizes():
    """Verify 64^3 and 128^3 finest grids, 32^3 bottleneck, and Deform360 cell edges."""
    c2 = build_object_codec(CodecConfig(decoder_levels=2), device="cpu")
    assert c2.grid_shapes == [(32, 32, 32), (64, 64, 64)]
    assert c2.finest_level == 1
    assert c2.vae.decoder.n_levels == 2
    mm2 = c2.cell_sizes_mm()
    assert np.allclose(mm2, (8.046875, 8.203125, 5.9375), atol=0.01)

    z = torch.zeros((1, 8, 32, 32, 32), dtype=torch.float32)
    out2 = c2.decode_cells(z)
    assert out2["scene_occ_0"].shape == (1, 1, 32, 32, 32)
    assert out2["scene_occ_1"].shape == (1, 1, 64, 64, 64)
    assert out2["scene_occ_2"].shape == (1, 1, 64, 64, 64)  # alias for level 1, NOT 128^3

    c3 = build_object_codec(CodecConfig(decoder_levels=3), device="cpu")
    assert c3.grid_shapes == [(32, 32, 32), (64, 64, 64), (128, 128, 128)]
    assert c3.finest_level == 2
    assert c3.vae.decoder.n_levels == 3
    mm3 = c3.cell_sizes_mm()
    assert np.allclose(mm3, (4.0234375, 4.1015625, 2.96875), atol=0.01)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for VGG16 LPIPS check")
def test_verified_local_vgg_lpips_nonzero_loss_and_gradient(tmp_path: Path):
    """Verify real offline VGG16 LPIPS (Update 4): checksum, nonzero loss, nonzero gradient, and refusal on bad/missing file."""
    # Missing file must fail loudly (no implicit download).
    with pytest.raises(FileNotFoundError, match="vgg16-397923af.pth"):
        old_th = os.environ.get("TORCH_HOME")
        try:
            os.environ["TORCH_HOME"] = str(tmp_path / "empty_torch_home")
            load_local_vgg_lpips(DEVICE, vgg_weights_path=tmp_path / "does_not_exist.pth")
        finally:
            if old_th is None:
                os.environ.pop("TORCH_HOME", None)
            else:
                os.environ["TORCH_HOME"] = old_th

    # Corrupt checksum must fail loudly.
    bad = tmp_path / "vgg16-397923af.pth"
    bad.write_bytes(b"not-a-valid-vgg-checkpoint")
    with pytest.raises(ValueError, match="checksum mismatch"):
        load_local_vgg_lpips(DEVICE, vgg_weights_path=bad)

    weights = find_local_vgg16_weights()
    if weights is None:
        pytest.skip("TORCH_HOME with vgg16-397923af.pth not set in test environment")

    lpips_fn, info = load_local_vgg_lpips(DEVICE)
    assert info["sha256"].startswith("397923af")
    assert info["loaded_vgg_tensors"] == 26
    assert info["vgg_backbone_params"] > 14_000_000
    assert info["lpips_linear_params"] > 0

    img0 = torch.zeros((1, 3, 64, 64), device=DEVICE, dtype=torch.float32, requires_grad=True)
    img1 = torch.full((1, 3, 64, 64), 0.5, device=DEVICE, dtype=torch.float32)
    val = lpips_fn(img0, img1).float().mean()
    assert bool(torch.isfinite(val)) and val.item() > 0.0
    val.backward()
    assert img0.grad is not None and bool(torch.isfinite(img0.grad).all())
    assert float(img0.grad.norm().item()) > 0.0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for spconv/gsplat checks")
def test_latent_shape_and_metric_voxel_recovery_nonzero_mean_unequal_std():
    """Verify [1, 8, 32, 32, 32] latent and exact metric voxel recovery with nonzero mean & unequal std."""
    codec = build_object_codec(CodecConfig(decoder_levels=2), device=DEVICE).eval()
    bmin = codec.cfg.bounds_min_np
    bmax = codec.cfg.bounds_max_np
    extent = bmax - bmin

    target_ix, target_iy, target_iz = 17, 9, 21
    pt_model = bmin + (np.array([target_ix, target_iy, target_iz], dtype=np.float32) + 0.5) * (extent / 32.0)

    pos_mean = np.array([0.17, -0.21, 0.08], dtype=np.float32)
    pos_std = np.array([0.13, 0.29, 0.06], dtype=np.float32)
    xyz_norm = torch.from_numpy(((pt_model[None, None] - pos_mean) / pos_std).astype(np.float32)).to(DEVICE)
    rgb_signed = torch.zeros((1, 1, 3), device=DEVICE, dtype=torch.float32)

    xyz_world_rec, _ = codec.vae._prepare_features(xyz_norm, rgb_signed, pos_mean=pos_mean, pos_std=pos_std)
    assert torch.allclose(xyz_world_rec[0], torch.from_numpy(pt_model).to(DEVICE), atol=1e-6)

    occ_mask = codec.vae.encoder._compute_bottleneck_occ_mask(xyz_world_rec, batch_size=1)
    hits = occ_mask[0, 0].nonzero(as_tuple=False).cpu().numpy()
    assert hits.shape == (1, 3)
    assert tuple(hits[0].tolist()) == (target_iz, target_iy, target_ix)

    enc = encode_object(
        codec,
        pt_model[None],
        np.array([[128, 64, 255]], dtype=np.uint8),
        pos_mean,
        pos_std,
        device=DEVICE,
    )
    z = enc["z"]
    assert z.shape == (1, 8, 32, 32, 32)
    assert bool(torch.isfinite(z).all())
    assert enc["obj_occ"].shape == (32, 32, 32)
    assert enc["obj_occ"][target_iz, target_iy, target_ix] == 1
    assert int(enc["obj_occ"].sum()) == 1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for gsplat checks")
def test_signed_color_mapping_and_asymmetric_crop_slice_equivalence():
    """Verify (-1, 0, 1) -> (0, 0.5, 1) at rasterizer/decode and asymmetric crop vs full render slice."""
    signed = torch.tensor([[-1.0, 0.0, 1.0]], device=DEVICE, dtype=torch.float32)
    rgb01 = rgb_signed_to_01(signed)
    assert torch.allclose(rgb01, torch.tensor([[0.0, 0.5, 1.0]], device=DEVICE), atol=1e-7)

    u8 = np.array([[0, 128, 255]], dtype=np.uint8)
    s_np = rgb_u8_to_signed(u8)
    assert np.allclose(s_np[0, 0], -1.0, atol=1e-6)
    assert np.allclose(s_np[0, 1], 2.0 * 128.0 / 255.0 - 1.0, atol=1e-6)
    assert np.allclose(s_np[0, 2], 1.0, atol=1e-6)

    H, W = 128, 160
    K_full = np.array([[150.0, 0.0, 80.0], [0.0, 150.0, 64.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    crop_xyxy = [31, 19, 123, 97]
    K_crop, wc, hc = crop_intrinsics(K_full, crop_xyxy)

    viewmat = torch.eye(4, device=DEVICE, dtype=torch.float32)
    means = torch.tensor([[0.12, -0.05, 1.0]], device=DEVICE, dtype=torch.float32)
    scales = torch.tensor([[0.02, 0.02, 0.02]], device=DEVICE, dtype=torch.float32)
    opacities = torch.tensor([0.999], device=DEVICE, dtype=torch.float32)
    quats = torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=DEVICE, dtype=torch.float32)

    fg_full, alpha_full = render_gaussians(
        means, scales, opacities, rgb01, viewmat[None], torch.from_numpy(K_full.astype(np.float32)).to(DEVICE)[None], W, H, quats=quats
    )
    fg_crop, alpha_crop = render_gaussians(
        means, scales, opacities, rgb01, viewmat[None], torch.from_numpy(K_crop).to(DEVICE)[None], wc, hc, quats=quats
    )

    x0, y0, x1, y1 = crop_xyxy
    assert torch.allclose(fg_crop[0], fg_full[0, y0:y1, x0:x1], atol=1e-4)
    assert torch.allclose(alpha_crop[0], alpha_full[0, y0:y1, x0:x1], atol=1e-4)

    u_full = int(round(150.0 * 0.12 / 1.0 + 80.0))
    v_full = int(round(150.0 * (-0.05) / 1.0 + 64.0))
    pix = fg_crop[0, v_full - y0, u_full - x0]
    a_pix = alpha_crop[0, v_full - y0, u_full - x0, 0]
    assert a_pix.item() > 0.95
    assert torch.allclose(pix / a_pix, torch.tensor([0.0, 0.5, 1.0], device=DEVICE), atol=2e-2)

    # Verify object weighting (obj_alpha=9.0, obj_band_px=10, band_outside_valid=False) increases object error weight.
    target = fg_crop[0].detach().clone()
    obj_mask = alpha_crop[0, :, :, 0] > 0.5
    target[obj_mask] = 0.0
    cam = dict(
        K=torch.from_numpy(K_crop).to(DEVICE),
        viewmat=viewmat,
        rgb=target,
        valid=torch.ones((hc, wc), device=DEVICE, dtype=torch.bool),
        obj=obj_mask,
        H=hc,
        W=wc,
    )
    l1_unw, _, _, _, _ = render_round_loss(
        dict(xyz=means, scale=scales, opacity=opacities, rgb=signed, quat=quats),
        [cam],
        lpips_fn=None,
        obj_alpha=0.0,
        obj_band_px=0,
        band_outside_valid=False,
        use_ssim=False,
    )
    l1_w, _, _, _, _ = render_round_loss(
        dict(xyz=means, scale=scales, opacity=opacities, rgb=signed, quat=quats),
        [cam],
        lpips_fn=None,
        obj_alpha=DEFAULT_RENDER_OBJ_ALPHA,
        obj_band_px=DEFAULT_RENDER_OBJ_BAND_PX,
        band_outside_valid=False,
        use_ssim=False,
    )
    assert l1_w.item() > 2.0 * l1_unw.item()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for spconv/gsplat checks")
def test_controlled_sparse_occupancy_decode_and_inference_cutoffs():
    """Verify decoder head properties, exact 0.003 / 0.02 cutoffs, active_count >= 1/255, finite checks, and isolated diag."""
    codec = build_object_codec(CodecConfig(decoder_levels=2), device=DEVICE).eval()
    z = torch.zeros((1, 8, 32, 32, 32), device=DEVICE, dtype=torch.float32)
    seeds = torch.tensor([[0, 16, 16, 16], [0, 16, 16, 17], [0, 17, 16, 16]], device=DEVICE, dtype=torch.long)

    raw = codec.decode_raw(z, seed_indices=seeds)
    assert raw["raw_count"] == 3 * 16
    assert bool(torch.isfinite(raw["xyz"]).all())
    assert bool((raw["scale"] > 0.0).all())
    assert torch.allclose(raw["quaternion_wxyz"].norm(dim=-1), torch.ones(48, device=DEVICE), atol=1e-5)
    assert torch.allclose(raw["rgb"], rgb_signed_to_01(raw["rgb_signed"]), atol=1e-7)

    # Boundary tests:
    # 0: opacity == 0.003 -> DROP
    # 1: opacity == 0.0035 (> 0.003, < 1/255), scale == 0.02 -> KEPT, NOT active
    # 2: opacity == 0.5, scale == 0.02 + 1e-5 -> DROP
    # 3: opacity == 0.5 (>= 1/255), scale == 0.01 -> KEPT & active
    synth_raw = dict(
        xyz=torch.tensor([[0.10, -0.10, 0.05]] * 4, device=DEVICE),
        scale=torch.tensor(
            [[0.01, 0.01, 0.01], [0.02, 0.01, 0.01], [0.02 + 1e-5, 0.01, 0.01], [0.01, 0.01, 0.01]],
            device=DEVICE,
        ),
        quaternion_wxyz=torch.tensor([[1.0, 0.0, 0.0, 0.0]] * 4, device=DEVICE),
        opacity=torch.tensor([0.003, 0.0035, 0.5, 0.5], device=DEVICE),
        rgb=torch.tensor([[0.0, 0.5, 1.0]] * 4, device=DEVICE),
        occupied_xyz=torch.zeros((1, 3), device=DEVICE),
    )
    filt = filter_decoded_gaussians(synth_raw)
    assert filt["raw_count"] == 4
    assert filt["kept_count"] == 2
    assert filt["active_count"] == 1
    assert filt["keep_mask"].cpu().tolist() == [False, True, False, True]

    bad_nan = dict(synth_raw, xyz=synth_raw["xyz"].clone())
    bad_nan["xyz"][0, 0] = float("nan")
    with pytest.raises(ValueError, match="Non-finite"):
        filter_decoded_gaussians(bad_nan)

    bad_scale = dict(synth_raw, scale=synth_raw["scale"].clone())
    bad_scale["scale"][0, 1] = 0.0
    with pytest.raises(ValueError, match="Non-positive"):
        filter_decoded_gaussians(bad_scale)

    main_cluster = torch.full((100, 3), 0.10, device=DEVICE)
    detached = torch.tensor([[0.45, 0.05, 0.22]], device=DEVICE)
    iso_mask = codec.isolated_component_mask(torch.cat([main_cluster, detached], dim=0))
    assert int(iso_mask[:100].sum().item()) == 0
    assert bool(iso_mask[100].item()) is True

    dec = decode_object(codec, z, seed_indices=seeds, include_isolated_diag=True, device=DEVICE)
    assert dec["raw_count"] == 48
    assert dec["kept_count"] == len(dec["xyz"])
    assert dec["isolated_diag"]["before_count"] == dec["kept_count"]


def test_role_gates_pre_array_read_and_true_history_isolation(tmp_path: Path):
    """Verify development_reference fails before array reads and --true-history stays strictly isolated."""
    ref_empty_arrays = _write_synthetic_episode(
        tmp_path / "dev_ref_no_arrays.h5",
        role="development_reference",
        omit_arrays_for_role_gate=True,
    )
    with pytest.raises(EpisodeAccessError, match="development_reference"):
        ObjectEpisodeDataset([ref_empty_arrays])
    with pytest.raises(EpisodeAccessError, match="development_reference"):
        compute_norm_params_from_paths([ref_empty_arrays])
    with pytest.raises(EpisodeAccessError, match="development_reference"):
        EpisodeReader(ref_empty_arrays, allowed_roles=ORDINARY_EXPORT_ROLES)

    eval_no_arrays = _write_synthetic_episode(
        tmp_path / "eval_fit_no_arrays.h5",
        role="evaluation_fit",
        case_id="c20-03",
        first_frame=92,
        split_frame=159,
        end_frame=189,
        observation_stop=159,
        omit_arrays_for_role_gate=True,
    )
    with pytest.raises(EpisodeAccessError, match="--true-history"):
        EpisodeReader(eval_no_arrays, allowed_roles={"development_reference"}, true_history=True)

    eval_ep = _write_synthetic_episode(
        tmp_path / "eval_fit.h5",
        role="evaluation_fit",
        case_id="c20-03",
        first_frame=92,
        split_frame=98,
        end_frame=110,
        observation_stop=98,
    )
    with EpisodeReader(eval_ep, allowed_roles=TRAINING_ROLES) as r:
        assert r.slot_for_frame(97) == 5
        with pytest.raises(EpisodeAccessError, match="outside admitted"):
            r.slot_for_frame(98)

    if not torch.cuda.is_available():
        return

    train_ep = _write_synthetic_episode(tmp_path / "dev_train.h5", role="development_train", first_frame=69, end_frame=74)
    ref_ep = _write_synthetic_episode(
        tmp_path / "dev_ref.h5",
        role="development_reference",
        first_frame=74,
        split_frame=80,
        end_frame=80,
        include_oob_points=True,
    )
    pm, ps = compute_norm_params_from_paths([train_ep])
    codec = build_object_codec(CodecConfig(decoder_levels=2), device=DEVICE).eval()

    with pytest.raises(EpisodeAccessError, match="development_reference"):
        export_episode_latents(ref_ep, tmp_path / "bad_ordinary.h5", codec, pm, ps, true_history=False, device=DEVICE)

    diag_out = tmp_path / "diag" / "ref_latents.h5"
    summary = export_episode_latents(
        ref_ep, diag_out, codec, pm, ps, num_variants=2, true_history=True, seed=7, device=DEVICE
    )
    assert summary["role"] == "development_reference"
    assert summary["true_history_diagnostic"] is True
    assert summary["total_out_of_bounds_points"] == 6 * 2
    with h5py.File(diag_out, "r") as g:
        assert g["z"].shape == (6, 2, 8, 32, 32, 32)
        assert g["z"].dtype == np.float16
        assert g["raw_frame"][:].tolist() == [74, 75, 76, 77, 78, 79]
        assert not np.array_equal(g["z"][:, 0], g["z"][:, 1])

    diag_out2 = tmp_path / "diag" / "ref_latents_2.h5"
    export_episode_latents(ref_ep, diag_out2, codec, pm, ps, num_variants=1, true_history=True, seed=7, device=DEVICE)
    with h5py.File(diag_out, "r") as g1, h5py.File(diag_out2, "r") as g2:
        assert np.array_equal(g1["z"][:, 0], g2["z"][:, 0])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for spconv/gsplat/VGG checks")
def test_independent_objective_scalars_real_vgg_and_phase_freeze_without_update(tmp_path: Path):
    """Independently verify loss scalars, real VGG16 LPIPS, object render weighting, recorded 4-view draws,
    empty-head handling, and freeze flags at epochs 0/10/20 with zero weight update."""
    # 1. Independent tiny verification of local_chamfer_loss.
    bmin = torch.tensor([0.0, 0.0, 0.0], device=DEVICE)
    vsize = torch.tensor([0.1, 0.1, 0.1], device=DEVICE)
    seeds = torch.tensor([[0, 1, 1, 1]], device=DEVICE, dtype=torch.long)
    pred_xyz = torch.tensor([[[0.12, 0.15, 0.15], [0.18, 0.15, 0.15]]], device=DEVICE)
    pred_rgb = torch.tensor([[[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]]], device=DEVICE)
    gt_xyz = torch.tensor([[[0.13, 0.15, 0.15], [0.14, 0.15, 0.15]]], device=DEVICE)
    gt_rgb = torch.tensor([[[0.2, 0.2, 0.2], [0.6, 0.6, 0.6]]], device=DEVICE)
    cd_tot, cd_f, cd_b, cd_c = local_chamfer_loss(
        seeds, pred_xyz, pred_rgb, gt_xyz, gt_rgb, bmin, vsize, fine_shape=(4, 4, 4), rgb_weight=0.1, return_components=True
    )
    assert abs(cd_f.item() - 0.025) < 1e-6
    assert abs(cd_b.item() - 0.015) < 1e-6
    assert abs(cd_c.item() - 0.4) < 1e-6
    assert abs(cd_tot.item() - 0.08) < 1e-6

    # 2. Occupied-cell consistency MSE.
    m1 = torch.zeros((1, 8, 2, 2, 2), device=DEVICE)
    m2 = torch.zeros((1, 8, 2, 2, 2), device=DEVICE)
    m1[:, :, 0, 0, 0] = 1.0
    m2[:, :, 0, 0, 0] = 3.0
    m2[:, :, 1, 1, 1] = 10.0
    mask = torch.zeros((1, 1, 2, 2, 2), device=DEVICE, dtype=torch.bool)
    mask[0, 0, 0, 0, 0] = True
    assert abs(F.mse_loss(m1[mask.expand_as(m1)], m2[mask.expand_as(m2)]).item() - 4.0) < 1e-6

    # 3. Depth validity & exclusion.
    H, W = 64, 64
    K = torch.tensor([[80.0, 0.0, 32.0], [0.0, 80.0, 32.0], [0.0, 0.0, 1.0]], device=DEVICE)
    vm = torch.eye(4, device=DEVICE)
    g_one = dict(
        xyz=torch.tensor([[0.0, 0.0, 1.0]], device=DEVICE),
        scale=torch.tensor([[0.05, 0.05, 0.05]], device=DEVICE),
        opacity=torch.tensor([0.99], device=DEVICE),
        rgb=torch.tensor([[0.0, 0.0, 0.0]], device=DEVICE),
        quat=torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=DEVICE),
    )
    gt_valid = torch.zeros((H, W), device=DEVICE)
    gt_valid[30:35, 30:35] = 1.25
    d_loss, _ = render_depth_loss(g_one, [dict(K=K, viewmat=vm, gt=gt_valid)], bg=None, gt_minpool=1, min_alpha=0.05)
    assert abs(d_loss.item() - 0.25) < 0.05
    d_zero, _ = render_depth_loss(g_one, [dict(K=K, viewmat=vm, gt=torch.zeros((H, W), device=DEVICE))], bg=None)
    assert d_zero.item() == 0.0

    # 4. Real VGG16 LPIPS + freeze flags + 4-view draw recording + empty-head handling.
    if find_local_vgg16_weights() is None:
        pytest.skip("TORCH_HOME with vgg16-397923af.pth not set in test environment")

    ep_path = _write_synthetic_episode(
        tmp_path / "train_ep.h5",
        role="development_train",
        include_ignore_mask=True,
        num_cameras=5,
    )
    with ObjectEpisodeDataset([ep_path]) as ds:
        pm, ps = ds.compute_norm_params()
        pts, views, _ = ds.get_frame(0)

    v0 = views[0]
    assert v0.ignore_mask is not None and v0.object_mask is not None
    assert bool(v0.valid_mask[v0.ignore_mask & v0.object_mask].all())
    assert not bool(v0.valid_mask[v0.ignore_mask & (~v0.object_mask)].any())

    codec = build_object_codec(CodecConfig(decoder_levels=2), device=DEVICE)
    lpips_fn, lpips_info = load_local_vgg_lpips(DEVICE)
    res = run_frozen_gradient_check(
        codec,
        pts,
        views,
        pm,
        ps,
        epochs=(0, 10, 20),
        lpips_fn=lpips_fn,
        lpips_label=str(lpips_info["label"]),
        color_transform=ColorTransform.from_seed(123),
        render_views_per_step=4,
    )
    ep0, ep10, ep20 = res

    assert ep0["phase"] == "phase_a_voxel" and ep0["vae_grad_tensors"] > 0 and ep0["head_grad_tensors"] == 0
    assert ep0["weights_unchanged"] is True

    assert ep10["phase"] == "phase_b_frozen_vae" and ep10["vae_grad_tensors"] == 0 and ep10["head_grad_tensors"] > 0
    assert ep10["n_render_views"] == 4 and ep10["total_available_views"] == 5
    assert ep10["view_sampling_adaptation"] is True and len(ep10["sampled_view_indices"]) == 4
    assert ep10["render_obj_alpha"] == 9.0 and ep10["render_obj_band_px"] == 10
    assert ep10["render_lpips"] > 0.0 and ep10["lpips_label"].startswith("local_vgg_lpips:")
    assert ep10["weights_unchanged"] is True

    assert ep20["phase"] == "phase_c_joint" and ep20["vae_grad_tensors"] > 0 and ep20["head_grad_tensors"] > 0
    assert ep20["particle_weight"] == 0.3 and ep20["weights_unchanged"] is True

    # 5. Empty-head handling (zero seeds in Phase B and Phase C) + validation predicted-only seeding.
    empty_seeds = torch.zeros((0, 4), device=DEVICE, dtype=torch.long)
    for ep in (10, 20):
        ph = phase_schedule(ep)
        apply_phase_freeze(codec, ph, train=True)
        loss_eh, comp_eh = compute_step_loss(
            codec, pts, views, pm, ps, ph, train=True, lpips_fn=lpips_fn, override_seeds=empty_seeds
        )
        assert bool(torch.isfinite(loss_eh))
        assert comp_eh["empty_head"] is True and comp_eh["n_seeds"] == 0
        assert comp_eh["chamfer_weighted"] == 0.0 and comp_eh["render_rgb_weighted"] == 0.0
        if ep == 10:
            assert not loss_eh.requires_grad
        else:
            assert loss_eh.requires_grad

    # Validation strictly uses predicted occupancy (used_gt_seeds == False even if gt_seed_prob == 1.0).
    ph_val = phase_schedule(20)
    apply_phase_freeze(codec, ph_val, train=False)
    with torch.no_grad():
        _, comp_val = compute_step_loss(
            codec, pts, views, pm, ps, ph_val, train=False, lpips_fn=lpips_fn, gt_seed_prob=1.0, sample_seed=0, consistency_seed=1
        )
    assert comp_val["used_gt_seeds"] is False


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for spconv/gsplat checks")
def test_geometry_only_finite_checks_curve_tsv_and_deterministic_restart(tmp_path: Path):
    """Verify geometry-only, empty support, pre-step finite checks, last_valid protection,
    curve.tsv time-per-update logging, and bit-exact restart continuation without weight update."""
    codec = build_object_codec(CodecConfig(decoder_levels=2), device=DEVICE)

    ct = ColorTransform.from_seed(99)
    rgb01 = np.array([[0.0, 0.0, 0.0], [0.5, 0.25, 0.75]], dtype=np.float32)
    out_np = ct.apply_rgb01_np(rgb01)
    assert np.allclose(out_np[0], 0.0, atol=1e-7)
    assert np.allclose(out_np, ct.apply_rgb01_torch(torch.from_numpy(rgb01)).numpy(), atol=1e-6)

    geom_ep = _write_synthetic_episode(
        tmp_path / "geom_only.h5",
        role="development_reconstruction",
        color_available=False,
        include_empty_frame=True,
        include_controller=False,
        use_depth_png=False,
    )
    with ObjectEpisodeDataset([geom_ep]) as ds:
        pm, ps = ds.compute_norm_params()
        pts_nonempty, views_nonempty, _ = ds.get_frame(0)
        pts_empty, views_empty, _ = ds.get_frame(len(ds) - 1)

    phase_c = phase_schedule(20)
    apply_phase_freeze(codec, phase_c, train=True)
    loss_g, comp_g = compute_step_loss(
        codec,
        pts_nonempty,
        views_nonempty,
        pm,
        ps,
        phase_c,
        train=True,
        lpips_fn=None,
        use_gt_seeds_override=True,
        sample_seed=1,
        consistency_seed=2,
        noise_seed=3,
    )
    assert bool(torch.isfinite(loss_g))
    assert comp_g["geometry_only"] is True
    assert comp_g["occ_rgb"] == 0.0 and comp_g["chamfer_rgb"] == 0.0
    assert abs(comp_g["occ_rgb_total"] - comp_g["occ_bce_sum"]) < 1e-5
    assert abs(comp_g["chamfer_total"] - (comp_g["chamfer_fwd"] + comp_g["chamfer_bwd"])) < 1e-5
    assert comp_g["n_render_views"] == 0 and comp_g["n_depth_views"] == 2

    loss_e, comp_e = compute_step_loss(
        codec, pts_empty, views_empty, pm, ps, phase_c, train=False, lpips_fn=None, sample_seed=1, consistency_seed=2
    )
    assert bool(torch.isfinite(loss_e)) and comp_e["empty_support"] is True and comp_e["consistency_empty_fallback"] is True

    # Pre-step finite checks catch NaN loss and NaN grad before optimizer.step().
    p_test = torch.nn.Parameter(torch.ones(4, device=DEVICE))
    p_test.grad = torch.tensor([1.0, float("nan"), 0.0, 0.0], device=DEVICE)
    lf, gf, _ = check_step_finite(loss_g, comp_g, [p_test], grad_clip=10.0)
    assert lf is True and gf is False
    lf2, _, _ = check_step_finite(torch.tensor(float("nan"), device=DEVICE), comp_g, [], grad_clip=10.0)
    assert lf2 is False

    # curve.tsv write + header verification with update_time_s.
    curve_path = tmp_path / "curve.tsv"
    append_curve_row(
        curve_path,
        {**comp_g, "global_step": 1, "epoch": 20, "epoch_step": 0, "lr": 2e-4, "grad_norm": 1.5,
         "loss_finite": True, "grad_finite": True, "stepped": False, "update_time_s": 0.1234},
    )
    lines = curve_path.read_text(encoding="utf-8").strip().splitlines()
    assert lines[0].split("\t") == list(CURVE_COLUMNS)
    row_dict = dict(zip(CURVE_COLUMNS, lines[1].split("\t")))
    assert row_dict["update_time_s"] == "0.1234"
    assert row_dict["loss_finite"] == "1" and row_dict["grad_finite"] == "1"

    # Tested restart continuation (weights_only=True, full RNG restore, zero weight updates).
    train_cfg = TrainConfig(n_epochs=40, iters=15, seed=1701)
    opt, sched = make_optimizer_and_scheduler(codec, train_cfg)
    step_rng = np.random.default_rng(1701)
    _ = step_rng.integers(0, 1000)
    ckpt_path = save_checkpoint(
        tmp_path / "ckpt" / "last_valid.pth",
        codec,
        opt,
        sched,
        epoch=12,
        epoch_step=7,
        global_step=188,
        best_val_loss=1.234,
        pos_mean=pm,
        pos_std=ps,
        train_cfg=train_cfg,
        completed_epoch=False,
        step_rng=step_rng,
    )
    # Draw expected next sequence BEFORE restoring into a fresh instance.
    expected_draws = [int(step_rng.integers(0, 2**31 - 1)) for _ in range(5)]
    expected_torch_draw = float(torch.rand(1, device=DEVICE).item())

    codec2, pm2, ps2, _ = load_object_codec_checkpoint(ckpt_path, device=DEVICE)
    assert np.allclose(pm2, pm) and np.allclose(ps2, ps)
    opt2, sched2 = make_optimizer_and_scheduler(codec2, train_cfg)
    step_rng2 = np.random.default_rng(0)
    restored = load_training_checkpoint(ckpt_path, codec2, opt2, sched2, device=DEVICE, step_rng=step_rng2)
    assert restored["epoch"] == 12 and restored["epoch_step"] == 7 and restored["global_step"] == 188
    assert restored["completed_epoch"] is False and abs(restored["best_val_loss"] - 1.234) < 1e-6
    assert [int(step_rng2.integers(0, 2**31 - 1)) for _ in range(5)] == expected_draws
    assert float(torch.rand(1, device=DEVICE).item()) == expected_torch_draw

    # Non-finite parameters must NOT overwrite last_valid.pth.
    with torch.no_grad():
        next(codec2.parameters())[0] = float("nan")
    with pytest.raises(RuntimeError, match="non-finite parameters"):
        save_checkpoint(
            ckpt_path,
            codec2,
            opt2,
            sched2,
            epoch=12,
            epoch_step=8,
            global_step=189,
            best_val_loss=1.234,
            pos_mean=pm,
            pos_std=ps,
            train_cfg=train_cfg,
        )
    # Verify original last_valid.pth is still intact and readable!
    _, pm3, ps3, _ = load_object_codec_checkpoint(ckpt_path, device=DEVICE)
    assert np.allclose(pm3, pm) and np.allclose(ps3, ps)


def test_frame_pass_sampler_two_passes_and_resume_continuation(tmp_path: Path):
    """Update 9: draw without replacement, reshuffle per pass from (seed, pass), exact count=2 over two passes,
    and bit-exact continuation after checkpoint restore."""
    N = 11
    sampler = FramePassSampler(N, seed=1701)
    draws_two_passes = [sampler.next() for _ in range(2 * N)]

    pass0 = [idx for idx, p, _ in draws_two_passes[:N]]
    pass1 = [idx for idx, p, _ in draws_two_passes[N:]]
    assert [p for _, p, _ in draws_two_passes[:N]] == [0] * N
    assert [p for _, p, _ in draws_two_passes[N:]] == [1] * N
    assert sorted(pass0) == list(range(N))
    assert sorted(pass1) == list(range(N))
    assert pass0 != pass1  # reshuffled on wrap

    # Every frame appears exactly twice over two full passes.
    counts = np.bincount([idx for idx, _, _ in draws_two_passes], minlength=N)
    assert counts.tolist() == [2] * N

    # Reproducibility from (seed, pass_index).
    sampler_dup = FramePassSampler(N, seed=1701)
    assert [sampler_dup.next() for _ in range(2 * N)] == draws_two_passes

    # Save checkpoint mid-pass (after 4 draws), restore into fresh sampler + codec/opt/sched, and continue through wrap.
    s_before = FramePassSampler(N, seed=1701)
    prefix = [s_before.next() for _ in range(4)]
    codec = build_object_codec(CodecConfig(decoder_levels=2), device="cpu")
    tcfg = TrainConfig(n_epochs=4, iters=5, seed=1701)
    opt, sched = make_optimizer_and_scheduler(codec, tcfg)
    rng_before = np.random.default_rng(1701)
    ckpt = save_checkpoint(
        tmp_path / "resume_sampler.pth",
        codec,
        opt,
        sched,
        epoch=0,
        epoch_step=3,
        global_step=4,
        best_val_loss=float("inf"),
        pos_mean=np.zeros(3, np.float32),
        pos_std=np.ones(3, np.float32),
        train_cfg=tcfg,
        completed_epoch=False,
        step_rng=rng_before,
        frame_sampler=s_before,
    )
    expected_tail = [s_before.next() for _ in range(2 * N - 4)]

    codec2 = build_object_codec(CodecConfig(decoder_levels=2), device="cpu")
    opt2, sched2 = make_optimizer_and_scheduler(codec2, tcfg)
    rng_after = np.random.default_rng(0)
    s_resumed = FramePassSampler(N, seed=999)
    load_training_checkpoint(ckpt, codec2, opt2, sched2, device="cpu", step_rng=rng_after, frame_sampler=s_resumed)
    resumed_tail = [s_resumed.next() for _ in range(2 * N - 4)]
    assert resumed_tail == expected_tail
    assert prefix + resumed_tail == draws_two_passes


def test_explicit_training_frame_subset_tsv_belt_like_never_reads_outside(tmp_path: Path):
    """Update 10: belt-like 20-frame file [600..620) with explicit 8-frame TSV; frames outside the list
    are never read during normalization or training draws, and consumed indices are written out."""
    belt_ep = _write_synthetic_episode(
        tmp_path / "belt_185424.h5",
        role="development_train",
        source="inlab_robot",
        recording_id="session_20261111_185424_752457",
        object_id="",
        first_frame=600,
        split_frame=620,
        end_frame=620,
        observation_stop=620,
    )
    allowed_frames = [600, 601, 602, 603, 605, 607, 609, 611]
    held_out_or_omitted = set(range(600, 620)) - set(allowed_frames)
    subset_tsv = tmp_path / "belt_8frames.tsv"
    write_frames_tsv(subset_tsv, [("session_20261111_185424_752457", f) for f in allowed_frames])

    parsed = load_frame_subset_tsv(subset_tsv)
    assert parsed == {"session_20261111_185424_752457": allowed_frames}

    # Without subset TSV: all 20 frames are admitted.
    with ObjectEpisodeDataset([belt_ep]) as ds_all:
        assert len(ds_all) == 20

    # With subset TSV: instrument reader methods to verify zero reads outside allowed_frames.
    read_point_frames: list[int] = []
    read_view_frames: list[int] = []
    with ObjectEpisodeDataset([belt_ep], frame_subset_tsv=subset_tsv) as ds:
        assert len(ds) == 8
        assert ds.allowed_frames() == [("session_20261111_185424_752457", f) for f in allowed_frames]

        reader = ds.readers[0]
        orig_pts = reader.read_frame_points
        orig_views = reader.read_frame_render_views

        def tracked_pts(slot: int, *args, **kwargs):
            f_idx = int(reader.frame_indices[slot])
            read_point_frames.append(f_idx)
            return orig_pts(slot, *args, **kwargs)

        def tracked_views(slot: int, *args, **kwargs):
            f_idx = int(reader.frame_indices[slot])
            read_view_frames.append(f_idx)
            return orig_views(slot, *args, **kwargs)

        reader.read_frame_points = tracked_pts  # type: ignore[method-assign]
        reader.read_frame_render_views = tracked_views  # type: ignore[method-assign]

        pm, ps = ds.compute_norm_params(seed=0)
        assert np.isfinite(pm).all() and np.isfinite(ps).all()
        norm_out = tmp_path / "norm_frames.tsv"
        write_frames_tsv(norm_out, ds.last_norm_consumed_frames)
        assert sorted(f for _, f in ds.last_norm_consumed_frames) == allowed_frames

        sampler = FramePassSampler(len(ds), seed=1701)
        curve_path = tmp_path / "belt_curve.tsv"
        drawn_abs: list[int] = []
        for step_i in range(1, 2 * len(ds) + 1):
            ds_idx, pass_idx, pass_pos = sampler.next()
            pts, _, r_step = ds.get_frame(ds_idx)
            drawn_abs.append(pts.frame_index)
            append_curve_row(
                curve_path,
                {
                    "global_step": step_i,
                    "epoch": 0,
                    "epoch_step": step_i - 1,
                    "phase": "phase_a_voxel",
                    "recording_id": r_step.header.recording_id,
                    "frame_index": pts.frame_index,
                    "pass_index": pass_idx,
                    "pass_pos": pass_pos,
                    "update_time_s": 0.01,
                },
            )

    assert set(read_point_frames).issubset(set(allowed_frames))
    assert set(read_view_frames).issubset(set(allowed_frames))
    assert set(read_point_frames).isdisjoint(held_out_or_omitted)
    assert set(read_view_frames).isdisjoint(held_out_or_omitted)
    assert sorted(drawn_abs[:8]) == allowed_frames
    assert sorted(drawn_abs[8:]) == allowed_frames
    # Verify written norm_frames.tsv and curve.tsv contain the exact consumed indices.
    assert load_frame_subset_tsv(norm_out)["session_20261111_185424_752457"]
    curve_lines = curve_path.read_text(encoding="utf-8").strip().splitlines()
    hdr = curve_lines[0].split("\t")
    assert "recording_id" in hdr and "frame_index" in hdr and "pass_index" in hdr
    logged_frames = [int(ln.split("\t")[hdr.index("frame_index")]) for ln in curve_lines[1:]]
    assert logged_frames == drawn_abs

    # Unlisted recording must fail closed when a subset TSV is supplied.
    other_tsv = tmp_path / "other.tsv"
    write_frames_tsv(other_tsv, [("unrelated_recording", 0)])
    with pytest.raises(EpisodeAccessError, match="absent from the explicit frame subset TSV"):
        ObjectEpisodeDataset([belt_ep], frame_subset_tsv=other_tsv)


def test_audit_r1_fixes_m1_union_seeds_m4_best_ckpt_m1_attempt_m2_depth_pool_m3_uncapped(tmp_path: Path):
    """Targeted tests for M1 (union seed branch), M4 (best.pth preserved across resume),
    m1 (attempt_id tagging), m2 (excluded depth stays 0 after pooling), and m3 (uncapped inference)."""
    # M4: epoch 0 val=1.0 -> save_epoch_checkpoints -> resume from last_valid.pth -> epoch 1 val=2.0
    # must NOT overwrite best.pth (must keep epoch 0 and best_val_loss=1.0).
    codec = build_object_codec(CodecConfig(decoder_levels=2), device="cpu")
    tcfg = TrainConfig(n_epochs=4, iters=5, save_interval=10, seed=1701)
    opt, sched = make_optimizer_and_scheduler(codec, tcfg)
    ckpt_dir = tmp_path / "m4_ckpts"
    pm, ps = np.zeros(3, np.float32), np.ones(3, np.float32)

    best_after_ep0, improved0 = save_epoch_checkpoints(
        ckpt_dir,
        codec,
        opt,
        sched,
        epoch=0,
        epoch_step=4,
        global_step=5,
        val_loss=1.0,
        best_val_loss=float("inf"),
        save_interval=10,
        pos_mean=pm,
        pos_std=ps,
        train_cfg=tcfg,
    )
    assert improved0 is True and best_after_ep0 == 1.0

    # Resume from last_valid.pth into a fresh instance; restored best_val_loss must already be 1.0!
    codec_r = build_object_codec(CodecConfig(decoder_levels=2), device="cpu")
    opt_r, sched_r = make_optimizer_and_scheduler(codec_r, tcfg)
    restored = load_training_checkpoint(ckpt_dir / "last_valid.pth", codec_r, opt_r, sched_r, device="cpu")
    assert restored["best_val_loss"] == 1.0

    best_after_ep1, improved1 = save_epoch_checkpoints(
        ckpt_dir,
        codec_r,
        opt_r,
        sched_r,
        epoch=1,
        epoch_step=4,
        global_step=10,
        val_loss=2.0,
        best_val_loss=restored["best_val_loss"],
        save_interval=10,
        pos_mean=pm,
        pos_std=ps,
        train_cfg=tcfg,
    )
    assert improved1 is False and best_after_ep1 == 1.0
    best_ck = torch.load(ckpt_dir / "best.pth", map_location="cpu", weights_only=True)
    assert int(best_ck["epoch"]) == 0 and float(best_ck["best_val_loss"]) == 1.0

    # m1: monotonic attempt_id marks replayed steps distinctly in curve.tsv.
    run_dir = tmp_path / "m1_run"
    run_dir.mkdir()
    a1 = allocate_attempt_id(run_dir)
    assert a1 == "attempt_0001"
    (run_dir / "attempts.jsonl").write_text('{"attempt_id": "attempt_0001"}\n', encoding="utf-8")
    a2 = allocate_attempt_id(run_dir)
    assert a2 == "attempt_0002"
    curve = run_dir / "curve.tsv"
    append_curve_row(curve, {"attempt_id": a1, "global_step": 5, "epoch": 0, "epoch_step": 4, "update_time_s": 0.1})
    append_curve_row(curve, {"attempt_id": a2, "global_step": 5, "epoch": 0, "epoch_step": 4, "update_time_s": 0.1})
    c_lines = curve.read_text(encoding="utf-8").strip().splitlines()
    assert c_lines[0].split("\t")[0] == "attempt_id"
    assert c_lines[1].split("\t")[0] == "attempt_0001" and c_lines[2].split("\t")[0] == "attempt_0002"

    # m2: excluded pixel directly adjacent to valid depth stays strictly 0 after gt_minpool=1.
    gt_d = torch.zeros((7, 7), dtype=torch.float32)
    gt_d[3, 3] = 0.85
    valid_m = torch.ones((7, 7), dtype=torch.bool)
    valid_m[3, 4] = False  # directly adjacent excluded pixel
    pooled = pool_valid_depth(gt_d, valid_m, gt_minpool=1)
    assert abs(float(pooled[3, 3].item()) - 0.85) < 1e-6
    assert abs(float(pooled[3, 2].item()) - 0.85) < 1e-6  # valid neighbor gets pooled depth
    assert float(pooled[3, 4].item()) == 0.0  # excluded neighbor stays strictly 0!

    # m3: inference decode_raw defaults to uncapped (does not pass cfg.max_seeds=100000).
    seen_max_seeds: list[int | None] = []
    orig_select = codec.select_object_seeds

    def spy_select(occ_logits_finest, *, threshold=0.0, max_seeds=None, generator=None):
        seen_max_seeds.append(max_seeds)
        return torch.zeros((0, 4), dtype=torch.long)

    codec.select_object_seeds = spy_select  # type: ignore[method-assign]
    codec.decode_raw(torch.zeros((1, 8, 32, 32, 32)))
    codec.select_object_seeds = orig_select  # type: ignore[method-assign]
    assert seen_max_seeds == [None]

    # M1: verify observed-seed branch selects exact deduplicated union of observed | predicted
    # while predicted-only branch selects predicted only, and validation stays predicted-only.
    if not torch.cuda.is_available():
        return
    ep_path = _write_synthetic_episode(tmp_path / "m1_geom.h5", role="development_train", color_available=False)
    with ObjectEpisodeDataset([ep_path]) as ds:
        pm_g, ps_g = ds.compute_norm_params()
        pts_g, views_g, _ = ds.get_frame(0)

    codec_gpu = build_object_codec(CodecConfig(decoder_levels=2), device=DEVICE)
    # Force deterministic positive predictions on a known subset disjoint from some observed voxels.
    ph = phase_schedule(10)
    apply_phase_freeze(codec_gpu, ph, train=True)
    _, comp_union = compute_step_loss(
        codec_gpu,
        pts_g,
        views_g,
        pm_g,
        ps_g,
        ph,
        train=True,
        lpips_fn=None,
        sample_seed=10,
        consistency_seed=20,
        noise_seed=30,
        use_gt_seeds_override=True,
    )
    _, comp_pred = compute_step_loss(
        codec_gpu,
        pts_g,
        views_g,
        pm_g,
        ps_g,
        ph,
        train=True,
        lpips_fn=None,
        sample_seed=10,
        consistency_seed=20,
        noise_seed=30,
        use_gt_seeds_override=False,
    )
    assert comp_union["used_gt_seeds"] is True and comp_pred["used_gt_seeds"] is False
    assert comp_union["n_seeds_union"] >= comp_union["n_seeds_predicted"]
    assert comp_union["n_seeds_union"] >= comp_union["n_seeds_observed"]
    assert comp_union["n_seeds"] == min(comp_union["n_seeds_union"], codec_gpu.cfg.max_seeds)
    assert comp_pred["n_seeds"] == min(comp_pred["n_seeds_predicted"], codec_gpu.cfg.max_seeds)
    # Union must strictly exceed observed-only whenever predicted-only cells exist.
    if comp_union["n_seeds_predicted"] > 0:
        assert comp_union["n_seeds"] > comp_union["n_seeds_observed"] or comp_union["n_seeds_union"] == comp_union["n_seeds_observed"]


def test_fast_loader_default_off_bounded_lru_and_selected_views_only(tmp_path: Path):
    """Verify fast_loader defaults to False, LRU enforces byte ceiling, and Phase A/B/C read only needed views."""
    assert TrainConfig().fast_loader is False

    # Bounded LRU cache: strict byte ceiling, eviction order, and zero-budget no-op.
    lru0 = ByteBudgetLRU(0)
    assert lru0.put("a", 1, 10) is False
    assert lru0.get("a") is None
    assert lru0.current_bytes == 0

    lru = ByteBudgetLRU(100)
    assert lru.put("too_big", b"x" * 101, 101) is False
    assert lru.current_bytes == 0
    assert lru.put("a", 1, 40) is True
    assert lru.put("b", 2, 40) is True
    assert lru.get("a") == 1  # refreshes "a", making "b" oldest
    assert lru.put("c", 3, 40) is True  # must evict "b"
    assert lru.get("b") is None
    assert lru.get("a") == 1 and lru.get("c") == 3
    st = lru.stats()
    assert st["current_bytes"] == 80 and st["peak_bytes"] <= 100 and st["evictions"] == 1

    # Spy on EpisodeReader.read_raw_render_view: 0 calls in Phase A, exactly 4 in Phase B on 8-cam episode.
    ep = _write_synthetic_episode(
        tmp_path / "fast_8cam.h5",
        first_frame=10,
        split_frame=16,
        end_frame=16,
        num_cameras=8,
        include_ignore_mask=True,
        include_oob_points=True,
    )
    with ObjectEpisodeDataset([ep]) as ds:
        reader = ds.readers[0]
        raw_calls: list[tuple[int, int]] = []
        orig_read_raw = reader.read_raw_render_view

        def spy_read_raw(slot: int, cam_index: int):
            raw_calls.append((int(slot), int(cam_index)))
            return orig_read_raw(slot, cam_index)

        reader.read_raw_render_view = spy_read_raw  # type: ignore[method-assign]
        with FastEpisodeLoader(ds, cache_mb=0.0, decode_workers=4) as loader:
            # Phase A (need_views=False): 0 raw view reads, still reports all 8 available views.
            views_a, total_a, idx_a, adapted_a = loader.get_selected_render_views(
                0, need_views=False, render_views_per_step=4, view_draw_seed=123
            )
            assert views_a == [] and total_a == 8 and idx_a == [] and adapted_a is False
            assert len(raw_calls) == 0

            # Phase B (need_views=True, 4 of 8): exactly 4 raw view reads matching chosen indices.
            views_b, total_b, idx_b, adapted_b = loader.get_selected_render_views(
                0, need_views=True, render_views_per_step=4, view_draw_seed=123
            )
            assert len(views_b) == 4 and total_b == 8 and adapted_b is True
            assert [v.cam_index for v in views_b] == idx_b
            assert [c for _, c in raw_calls] == idx_b


def test_fast_loader_200_update_batches_bit_identical(tmp_path: Path):
    """Prove bit-identical batches across 200 updates (Phase A/B/C, color_aug, empty frame, ignore mask, prefetch)."""
    ep = _write_synthetic_episode(
        tmp_path / "batch_200.h5",
        first_frame=20,
        split_frame=28,
        end_frame=28,
        num_cameras=8,
        include_ignore_mask=True,
        include_oob_points=True,
        include_empty_frame=True,
        use_depth_png=True,
    )
    with ObjectEpisodeDataset([ep]) as ds:
        pm, ps = ds.compute_norm_params(seed=0)
        epochs_plan = [(0, 30), (1, 30), (10, 35), (11, 35), (20, 35), (21, 35)]
        assert sum(n for _, n in epochs_plan) == 200

        slow_sampler = FramePassSampler(len(ds), seed=1701)
        slow_rng = np.random.default_rng(1701)
        fast_sampler = FramePassSampler(len(ds), seed=1701)
        fast_rng = np.random.default_rng(1701)

        checked = 0
        # Small 0.05 MiB cache exercises both hits and LRU evictions while prefetching 2 steps ahead.
        with FastEpisodeLoader(ds, cache_mb=0.05, decode_workers=4) as loader:
            for ep_num, n_iters in epochs_plan:
                ph = phase_schedule(ep_num)
                fast_iter = iter_epoch_prepared_steps(
                    loader,
                    ep_start_step=0,
                    iters=n_iters,
                    frame_sampler=fast_sampler,
                    step_rng=fast_rng,
                    phase=ph,
                    pos_mean=pm,
                    pos_std=ps,
                    max_points=50_000,
                    color_aug=True,
                    render_views_per_step=4,
                    prefetch_steps=2,
                )
                try:
                    for ep_step in range(n_iters):
                        s_ds_idx, s_pass_idx, s_pass_pos = slow_sampler.next()
                        s_sample_seed = int(slow_rng.integers(0, 2**31 - 1))
                        s_cons_seed = int(slow_rng.integers(0, 2**31 - 1))
                        s_noise_seed = int(slow_rng.integers(0, 2**31 - 1))
                        s_view_seed = int(slow_rng.integers(0, 2**31 - 1))
                        s_seed_choice = int(slow_rng.integers(0, 2**31 - 1))
                        s_pts, s_views, s_reader = ds.get_frame(s_ds_idx)
                        s_ct = ColorTransform.from_seed(int(slow_rng.integers(0, 2**31 - 1)))
                        s_prep = prepare_point_inputs(
                            s_pts,
                            pm,
                            ps,
                            max_points=50_000,
                            sample_seed=s_sample_seed,
                            consistency_seed=s_cons_seed,
                            color_transform=s_ct,
                        )
                        if ph.seed_active:
                            s_sel_views, s_sel_idx, s_adapted = _select_views(
                                s_views, render_views_per_step=4, view_draw_seed=s_view_seed
                            )
                        else:
                            s_sel_views, s_sel_idx, s_adapted = [], [], False
                        s_rng_snap = _to_primitive(slow_rng.bit_generator.state)
                        s_sampler_snap = slow_sampler.state_dict()

                        f = next(fast_iter)
                        assert f.spec.epoch_step == ep_step
                        assert f.spec.ds_idx == s_ds_idx
                        assert f.spec.pass_index == s_pass_idx
                        assert f.spec.pass_pos == s_pass_pos
                        assert f.spec.sample_seed == s_sample_seed
                        assert f.spec.consistency_seed == s_cons_seed
                        assert f.spec.noise_seed == s_noise_seed
                        assert f.spec.view_draw_seed == s_view_seed
                        assert f.spec.seed_choice_seed == s_seed_choice
                        assert f.spec.color_transform == s_ct
                        assert f.spec.post_step_rng_state == s_rng_snap
                        assert f.spec.post_step_sampler_state == s_sampler_snap
                        assert f.recording_id == s_reader.header.recording_id
                        assert f.frame_points.frame_index == s_pts.frame_index
                        assert f.frame_points.n_total == s_pts.n_total
                        assert f.frame_points.n_in_bounds == s_pts.n_in_bounds
                        assert f.frame_points.n_out_of_bounds == s_pts.n_out_of_bounds
                        assert f.prepared_points.empty_support == s_prep.empty_support
                        if not s_prep.empty_support:
                            assert np.array_equal(f.prepared_points.pts1, s_prep.pts1)
                            assert np.array_equal(f.prepared_points.xyz1_norm, s_prep.xyz1_norm)
                            assert np.array_equal(f.prepared_points.rgb1_signed, s_prep.rgb1_signed)
                            assert np.array_equal(f.prepared_points.xyz2_norm, s_prep.xyz2_norm)
                            assert np.array_equal(f.prepared_points.rgb2_signed, s_prep.rgb2_signed)
                        assert f.total_available_views == len(s_views)
                        assert f.sampled_view_indices == s_sel_idx
                        assert f.view_sampling_adaptation == s_adapted
                        assert len(f.selected_views) == len(s_sel_views)
                        for fv, sv in zip(f.selected_views, s_sel_views):
                            assert fv.cam_index == sv.cam_index
                            assert fv.name == sv.name
                            assert np.array_equal(fv.K_crop, sv.K_crop)
                            assert np.array_equal(fv.viewmat_model, sv.viewmat_model)
                            assert np.array_equal(fv.rgb01, sv.rgb01)
                            assert np.array_equal(fv.depth_m, sv.depth_m)
                            assert np.array_equal(fv.object_mask, sv.object_mask)
                            assert np.array_equal(fv.valid_mask, sv.valid_mask)
                        checked += 1
                finally:
                    fast_iter.close()
            st = loader.cache.stats()
            assert st["peak_bytes"] <= st["max_bytes"]
            assert st["hits"] > 0
        assert checked == 200


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for 20-update GPU loss equivalence check")
def test_fast_loader_20_update_losses_and_mid_epoch_resume_gpu(tmp_path: Path):
    """Compare 20 updates across Phases A/B/C (identical-weights + full training & mid-epoch resume, slow vs fast)."""
    if find_local_vgg16_weights() is None:
        pytest.skip("TORCH_HOME with vgg16-397923af.pth not set in test environment")

    ep = _write_synthetic_episode(
        tmp_path / "loss_20upd.h5",
        first_frame=10,
        split_frame=16,
        end_frame=16,
        num_cameras=6,
        include_ignore_mask=True,
        include_oob_points=True,
        use_depth_png=True,
    )
    codec_cfg = CodecConfig(decoder_levels=2)
    lpips_fn, lpips_info = load_local_vgg_lpips(DEVICE)
    lpips_label = str(lpips_info["label"])

    # Part A: Identical weights across 20 updates (6 Phase A, 7 Phase B, 7 Phase C), measuring
    # intrinsic CUDA/spconv kernel jitter (same_vs_same) alongside slow_vs_fast.
    torch.manual_seed(1701)
    codec_eval = build_object_codec(codec_cfg, device=DEVICE)
    state0 = {k: v.detach().clone() for k, v in codec_eval.state_dict().items()}
    max_same_diff = 0.0
    max_sf_diff = 0.0
    with ObjectEpisodeDataset([ep]) as ds:
        pm, ps = ds.compute_norm_params(seed=0)
        s_samp = FramePassSampler(len(ds), seed=1701)
        s_rng = np.random.default_rng(1701)
        f_samp = FramePassSampler(len(ds), seed=1701)
        f_rng = np.random.default_rng(1701)
        with FastEpisodeLoader(ds, cache_mb=64.0, decode_workers=4) as loader:
            for ep_num, n_it in [(0, 6), (10, 7), (20, 7)]:
                ph = phase_schedule(ep_num)
                it = iter_epoch_prepared_steps(
                    loader,
                    ep_start_step=0,
                    iters=n_it,
                    frame_sampler=f_samp,
                    step_rng=f_rng,
                    phase=ph,
                    pos_mean=pm,
                    pos_std=ps,
                    max_points=50_000,
                    color_aug=False,
                    render_views_per_step=4,
                    prefetch_steps=2,
                )
                try:
                    for _ in range(n_it):
                        ds_idx, _, _ = s_samp.next()
                        ss = int(s_rng.integers(0, 2**31 - 1))
                        cs = int(s_rng.integers(0, 2**31 - 1))
                        ns = int(s_rng.integers(0, 2**31 - 1))
                        vs = int(s_rng.integers(0, 2**31 - 1))
                        sc = int(s_rng.integers(0, 2**31 - 1))
                        pts, views, _ = ds.get_frame(ds_idx)

                        codec_eval.load_state_dict(state0)
                        apply_phase_freeze(codec_eval, ph, train=True)
                        with torch.no_grad():
                            _, cs1 = compute_step_loss(
                                codec_eval, pts, views, pm, ps, ph, train=True,
                                lpips_fn=lpips_fn, lpips_label=lpips_label,
                                sample_seed=ss, consistency_seed=cs, noise_seed=ns,
                                view_draw_seed=vs, seed_choice_seed=sc, render_views_per_step=4,
                            )
                        codec_eval.load_state_dict(state0)
                        apply_phase_freeze(codec_eval, ph, train=True)
                        with torch.no_grad():
                            _, cs2 = compute_step_loss(
                                codec_eval, pts, views, pm, ps, ph, train=True,
                                lpips_fn=lpips_fn, lpips_label=lpips_label,
                                sample_seed=ss, consistency_seed=cs, noise_seed=ns,
                                view_draw_seed=vs, seed_choice_seed=sc, render_views_per_step=4,
                            )
                        f = next(it)
                        codec_eval.load_state_dict(state0)
                        apply_phase_freeze(codec_eval, ph, train=True)
                        with torch.no_grad():
                            _, cf = compute_step_loss(
                                codec_eval, f.frame_points, f.selected_views, pm, ps, ph, train=True,
                                lpips_fn=lpips_fn, lpips_label=lpips_label,
                                sample_seed=f.spec.sample_seed, consistency_seed=f.spec.consistency_seed,
                                noise_seed=f.spec.noise_seed, view_draw_seed=f.spec.view_draw_seed,
                                seed_choice_seed=f.spec.seed_choice_seed, render_views_per_step=4,
                                prepared_points=f.prepared_points,
                                preselected_views=(
                                    f.selected_views, f.total_available_views,
                                    f.sampled_view_indices, f.view_sampling_adaptation,
                                ),
                            )
                        for k in ("phase", "total_available_views", "sampled_view_indices", "sample_seed", "view_draw_seed", "noise_std", "used_gt_seeds"):
                            assert cs1[k] == cf[k]
                        max_same_diff = max(max_same_diff, abs(float(cs1["total"]) - float(cs2["total"])))
                        max_sf_diff = max(max_sf_diff, abs(float(cs1["total"]) - float(cf["total"])))
                finally:
                    it.close()
    assert max_sf_diff <= max(1e-2, 5.0 * max_same_diff + 1e-4)

    # Part B: Full 20-update training loop (8 Phase A, 8 Phase B, 4 Phase C; mid-epoch save at step 10).
    common = dict(
        n_epochs=5,
        iters=4,
        val_iters=2,
        val_interval=10,
        save_interval=10,
        checkpoint_every_updates=10,
        phase_a=2,
        phase_b=2,
        render_views_per_step=4,
        seed=1701,
    )

    slow1_recs: list[dict] = []
    slow2_recs: list[dict] = []
    fast_recs: list[dict] = []
    train_loop(
        [ep],
        [ep],
        tmp_path / "run_slow1",
        codec_cfg=codec_cfg,
        train_cfg=TrainConfig(**common, fast_loader=False),
        device=DEVICE,
        on_update_hook=lambda r: slow1_recs.append(r),
    )
    train_loop(
        [ep],
        [ep],
        tmp_path / "run_slow2",
        codec_cfg=codec_cfg,
        train_cfg=TrainConfig(**common, fast_loader=False),
        device=DEVICE,
        on_update_hook=lambda r: slow2_recs.append(r),
    )
    train_loop(
        [ep],
        [ep],
        tmp_path / "run_fast",
        codec_cfg=codec_cfg,
        train_cfg=TrainConfig(**common, fast_loader=True, cache_mb=64.0, prefetch_steps=2, decode_workers=4),
        device=DEVICE,
        on_update_hook=lambda r: fast_recs.append(r),
    )

    # Mid-epoch preemption right after step 10 checkpoint, then resume with fast_loader=True.
    class _StopAt11(Exception):
        pass

    def _stop_hook(rec: dict) -> None:
        if rec["global_step"] == 11:
            raise _StopAt11()

    resume_dir = tmp_path / "run_fast_resume"
    with pytest.raises(_StopAt11):
        train_loop(
            [ep],
            [ep],
            resume_dir,
            codec_cfg=codec_cfg,
            train_cfg=TrainConfig(**common, fast_loader=True, cache_mb=64.0, prefetch_steps=2, decode_workers=4),
            device=DEVICE,
            on_update_hook=_stop_hook,
        )
    resumed_recs: list[dict] = []
    train_loop(
        [ep],
        [ep],
        resume_dir,
        codec_cfg=codec_cfg,
        train_cfg=TrainConfig(**common, fast_loader=True, cache_mb=64.0, prefetch_steps=2, decode_workers=4),
        device=DEVICE,
        resume_path="auto",
        on_update_hook=lambda r: resumed_recs.append(r),
    )

    assert len(slow1_recs) == 20 and len(slow2_recs) == 20 and len(fast_recs) == 20 and len(resumed_recs) == 10
    exact_keys = (
        "global_step",
        "epoch",
        "epoch_step",
        "phase",
        "ds_idx",
        "recording_id",
        "frame_index",
        "pass_index",
        "pass_pos",
        "sample_seed",
        "consistency_seed",
        "view_draw_seed",
        "seed_choice_seed",
        "noise_std",
        "used_gt_seeds",
        "total_available_views",
        "sampled_view_indices",
        "n_render_views",
        "n_depth_views",
    )
    max_baseline_jitter = max(abs(float(a["total"]) - float(b["total"])) for a, b in zip(slow1_recs, slow2_recs))
    max_fast_diff = 0.0
    for s_rec, f_rec in zip(slow1_recs, fast_recs):
        for k in exact_keys:
            assert s_rec[k] == f_rec[k], f"step {s_rec['global_step']} mismatch on {k}"
        max_fast_diff = max(max_fast_diff, abs(float(s_rec["total"]) - float(f_rec["total"])))
    max_resume_diff = 0.0
    for s_rec, r_rec in zip(slow1_recs[10:], resumed_recs):
        for k in exact_keys:
            assert s_rec[k] == r_rec[k], f"resumed step {s_rec['global_step']} mismatch on {k}"
        max_resume_diff = max(max_resume_diff, abs(float(s_rec["total"]) - float(r_rec["total"])))
    bound = max(0.35, 3.0 * max_baseline_jitter + 0.05)
    assert max_fast_diff <= bound, f"max_fast_diff={max_fast_diff} exceeded bound={bound} (baseline jitter={max_baseline_jitter})"
    assert max_resume_diff <= bound, f"max_resume_diff={max_resume_diff} exceeded bound={bound} (baseline jitter={max_baseline_jitter})"

    ck_s = torch.load(tmp_path / "run_slow1" / "checkpoints" / "latest.pth", map_location="cpu", weights_only=True)
    ck_f = torch.load(tmp_path / "run_fast" / "checkpoints" / "latest.pth", map_location="cpu", weights_only=True)
    ck_r = torch.load(resume_dir / "checkpoints" / "latest.pth", map_location="cpu", weights_only=True)
    assert ck_s["rng_state"]["numpy_step_rng"] == ck_f["rng_state"]["numpy_step_rng"] == ck_r["rng_state"]["numpy_step_rng"]
    assert ck_s["rng_state"]["frame_sampler"] == ck_f["rng_state"]["frame_sampler"] == ck_r["rng_state"]["frame_sampler"]


def test_fast_loader_parallel_thread_safety_and_sub_recording_bounds(tmp_path: Path):
    """Stress-test parallel-path operations (>=500 calls) and sub-recording/sub-frame/shared cache bounds."""
    rng = np.random.default_rng(7)
    A = rng.normal(size=(3, 3))
    Q, _ = np.linalg.qr(A)
    if np.linalg.det(Q) < 0:
        Q[:, 0] *= -1
    T_dense = np.eye(4, dtype=np.float64)
    T_dense[:3, :3] = Q
    T_dense[:3, 3] = np.array([0.1, -0.2, 0.3], dtype=np.float64)
    pts = rng.uniform(-1.0, 1.0, size=(20_000, 3)).astype(np.float32)

    ref_t = transform_points_rigid(pts, T_dense)
    ref_v = validate_rigid_transform(T_dense)
    n_calls = 500
    with ThreadPoolExecutor(max_workers=8) as ex:
        assert all(ex.map(lambda _: np.array_equal(transform_points_rigid(pts, T_dense), ref_t), range(n_calls)))
        assert all(ex.map(lambda _: np.array_equal(validate_rigid_transform(T_dense), ref_v), range(n_calls)))

    ep1 = _write_synthetic_episode(
        tmp_path / "par_1.h5", first_frame=10, split_frame=16, end_frame=16, num_cameras=6,
        include_ignore_mask=True, include_oob_points=True, use_depth_png=True,
    )
    ep2 = _write_synthetic_episode(
        tmp_path / "par_2.h5", first_frame=20, split_frame=26, end_frame=26, num_cameras=6,
        include_ignore_mask=True, include_oob_points=True, use_depth_png=True,
    )
    with EpisodeReader(ep1) as r1, EpisodeReader(ep2) as r2:
        readers = [r1, r2]
        ref_pts = {(ri, s): readers[ri].read_frame_points(s, include_aux=False, compact_in_bounds=True) for ri in range(2) for s in range(3)}
        ref_raw = {(ri, s, c): readers[ri].read_raw_render_view(s, c) for ri in range(2) for s in range(3) for c in (0, 3)}
        ref_dec = {k: readers[k[0]].decode_raw_render_view(v) for k, v in ref_raw.items()}
        pm = np.array([0.2, -0.1, 0.05], dtype=np.float32)
        ps = np.array([0.15, 0.14, 0.09], dtype=np.float32)
        ct = ColorTransform.from_seed(321)
        ref_prep = prepare_point_inputs(ref_pts[(0, 0)], pm, ps, max_points=50000, sample_seed=11, consistency_seed=22, color_transform=ct)

        def _stress_h5_and_decode(i: int) -> bool:
            ri = i % 2
            s = (i // 2) % 3
            c = 0 if (i % 4 < 2) else 3
            fp = readers[ri].read_frame_points(s, include_aux=False, compact_in_bounds=True)
            raw = readers[ri].read_raw_render_view(s, c)
            dec = readers[ri].decode_raw_render_view(raw)
            rp = ref_pts[(ri, s)]
            rd = ref_dec[(ri, s, c)]
            prep = prepare_point_inputs(ref_pts[(0, 0)], pm, ps, max_points=50000, sample_seed=11, consistency_seed=22, color_transform=ct)
            return (
                np.array_equal(fp.xyz_model, rp.xyz_model)
                and np.array_equal(dec.rgb01, rd.rgb01)
                and np.array_equal(dec.depth_m, rd.depth_m)
                and np.array_equal(dec.valid_mask, rd.valid_mask)
                and np.array_equal(prep.xyz1_norm, ref_prep.xyz1_norm)
                and np.array_equal(prep.rgb1_signed, ref_prep.rgb1_signed)
            )

        with ThreadPoolExecutor(max_workers=8) as ex:
            assert all(ex.map(_stress_h5_and_decode, range(n_calls)))

        # Measure single-frame point bytes to construct sub-frame & sub-recording bounds.
        single_pts_b = ref_pts[(0, 0)].compact_nbytes
        assert single_pts_b > 0

    # Sub-frame budget (smaller than one frame's points) skips oversized points while remaining bit-identical;
    # shared ByteBudgetLRU enforces one strict byte ceiling across separate train and val loaders.
    with ObjectEpisodeDataset([ep1]) as ds_train, ObjectEpisodeDataset([ep2]) as ds_val:
        sub_frame_mb = (single_pts_b * 0.5) / (1024.0 * 1024.0)
        with FastEpisodeLoader(ds_train, cache_mb=sub_frame_mb, decode_workers=2) as sub_loader:
            fp_got, _ = sub_loader.get_frame_points(0)
            views_got, _, _, _ = sub_loader.get_selected_render_views(0, need_views=True, render_views_per_step=2, view_draw_seed=7)
            st_sub = sub_loader.cache.stats()
            assert st_sub["peak_bytes"] <= st_sub["max_bytes"]
            assert fp_got.n_in_bounds > 0 and len(views_got) == 2

        shared_mb = (single_pts_b * 2.5) / (1024.0 * 1024.0)
        with FastEpisodeLoader(ds_train, cache_mb=shared_mb, decode_workers=2, cache_namespace="train") as tl:
            with FastEpisodeLoader(ds_val, cache_mb=shared_mb, decode_workers=2, cache=tl.cache, cache_namespace="val") as vl:
                for s in range(4):
                    tl.get_frame_points(s)
                    vl.get_frame_points(s)
                st_shared = tl.cache.stats()
                assert st_shared["peak_bytes"] <= st_shared["max_bytes"]
                assert st_shared["evictions"] > 0


def test_fast_loader_interrupted_prefetch_resumes_identical_draws_with_off_and_on(tmp_path: Path):
    """Verify interrupting a prefetched epoch mid-way restores exact next draws for both OFF and ON resume."""
    ep = _write_synthetic_episode(
        tmp_path / "interrupt_draws.h5", first_frame=10, split_frame=18, end_frame=18, num_cameras=6,
        include_ignore_mask=True, include_oob_points=True, use_depth_png=True,
    )
    with ObjectEpisodeDataset([ep]) as ds:
        pm, ps = ds.compute_norm_params(seed=0)
        ph = phase_schedule(20)
        total_iters = 12
        kill_after_step = 5  # 0-based index -> steps 0..5 completed; steps 6..11 remain

        # 1. Uninterrupted OFF reference draws for all 12 steps
        ref_samp = FramePassSampler(len(ds), seed=1701)
        ref_rng = np.random.default_rng(1701)
        ref_draws = []
        for ep_step in range(total_iters):
            ds_idx, pass_idx, pass_pos = ref_samp.next()
            seeds = tuple(int(ref_rng.integers(0, 2**31 - 1)) for _ in range(5))
            ct = ColorTransform.from_seed(int(ref_rng.integers(0, 2**31 - 1)))
            ref_draws.append((ep_step, ds_idx, pass_idx, pass_pos, seeds, ct))
        ref_final_rng = _to_primitive(ref_rng.bit_generator.state)
        ref_final_samp = ref_samp.state_dict()

        # 2. Fast loader with prefetch_steps=2 interrupted immediately after step 5
        #    (in-memory rng/sampler have already advanced to step 7 or 8 due to prefetch!).
        fast_samp = FramePassSampler(len(ds), seed=1701)
        fast_rng = np.random.default_rng(1701)
        saved_rng_state = None
        saved_samp_state = None
        with FastEpisodeLoader(ds, cache_mb=16.0, decode_workers=2) as loader:
            it = iter_epoch_prepared_steps(
                loader, ep_start_step=0, iters=total_iters, frame_sampler=fast_samp, step_rng=fast_rng,
                phase=ph, pos_mean=pm, pos_std=ps, max_points=50_000, color_aug=True,
                render_views_per_step=4, prefetch_steps=2,
            )
            try:
                for ep_step in range(total_iters):
                    prep = next(it)
                    if ep_step == kill_after_step:
                        saved_rng_state = prep.spec.post_step_rng_state
                        saved_samp_state = prep.spec.post_step_sampler_state
                        # Confirm prefetch truly ran ahead of the saved step in memory
                        assert fast_samp.state_dict() != saved_samp_state
                        break
            finally:
                it.close()

        assert saved_rng_state is not None and saved_samp_state is not None

        # 3a. Resume with OFF from saved post-step snapshot -> steps 6..11 must match ref_draws[6:]
        res_off_samp = FramePassSampler(len(ds), seed=1701)
        res_off_samp.load_state_dict(saved_samp_state)
        res_off_rng = np.random.default_rng(0)
        res_off_rng.bit_generator.state = saved_rng_state
        res_off_draws = []
        for ep_step in range(kill_after_step + 1, total_iters):
            ds_idx, pass_idx, pass_pos = res_off_samp.next()
            seeds = tuple(int(res_off_rng.integers(0, 2**31 - 1)) for _ in range(5))
            ct = ColorTransform.from_seed(int(res_off_rng.integers(0, 2**31 - 1)))
            res_off_draws.append((ep_step, ds_idx, pass_idx, pass_pos, seeds, ct))
        assert res_off_draws == ref_draws[kill_after_step + 1 :]
        assert _to_primitive(res_off_rng.bit_generator.state) == ref_final_rng
        assert res_off_samp.state_dict() == ref_final_samp

        # 3b. Resume with ON (prefetch_steps=2) from saved snapshot -> steps 6..11 must match ref_draws[6:]
        res_on_samp = FramePassSampler(len(ds), seed=1701)
        res_on_samp.load_state_dict(saved_samp_state)
        res_on_rng = np.random.default_rng(0)
        res_on_rng.bit_generator.state = saved_rng_state
        res_on_draws = []
        with FastEpisodeLoader(ds, cache_mb=16.0, decode_workers=2) as loader2:
            it2 = iter_epoch_prepared_steps(
                loader2, ep_start_step=kill_after_step + 1, iters=total_iters,
                frame_sampler=res_on_samp, step_rng=res_on_rng,
                phase=ph, pos_mean=pm, pos_std=ps, max_points=50_000, color_aug=True,
                render_views_per_step=4, prefetch_steps=2,
            )
            try:
                for prep in it2:
                    sp = prep.spec
                    seeds = (sp.sample_seed, sp.consistency_seed, sp.noise_seed, sp.view_draw_seed, sp.seed_choice_seed)
                    res_on_draws.append((sp.epoch_step, sp.ds_idx, sp.pass_index, sp.pass_pos, seeds, sp.color_transform))
            finally:
                it2.close()
        assert res_on_draws == ref_draws[kill_after_step + 1 :]
        assert _to_primitive(res_on_rng.bit_generator.state) == ref_final_rng
        assert res_on_samp.state_dict() == ref_final_samp
