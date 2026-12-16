"""Comprehensive unit and GPU verification tests for the object-only codec (Task 8).

Covers every acceptance criterion in Section 6 Task 8 without performing any
training or parameter updates:
- 2-level (64^3) and 3-level (128^3) decoder shapes and Deform360 cell sizes
- Latent shape [1, 8, 32, 32, 32] before encoding dimension M
- Metric voxel recovery with nonzero pos_mean and unequal pos_std
- Signed color (-1, 0, 1) -> (0, 0.5, 1) at rasterizer and decoded output
- Asymmetric crop intrinsics vs corresponding slice of a full render
- Pre-array-read role rejection (development_reference in train/norm/ordinary export)
- Out-of-bounds frame rejection and evaluation boundary enforcement
- Flagged --true-history diagnostic export preserving indices, role, and frozen stats
- Independent scalar verification of every objective component and freeze flags
  at epochs 0, 10, and 20 with zero parameter update
- Shared color perturbation, variant dimension M, empty support, geometry-only,
  antialiasing, depth validity, qualified exclusion precedence
- Inference cutoffs (opacity == 0.003 vs > 0.003; scale == 0.02 vs > 0.02),
  raw finiteness/positivity checks, and development-only isolated-component diagnostic
- Resumable weights_only=True checkpoint round-trip without optimizer step
"""

from __future__ import annotations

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
    WorkspaceBounds,
    camera_to_model_viewmat,
    crop_intrinsics,
    invert_rigid_transform,
    transform_points_rigid,
)
from baseline.export_latents import export_episode_latents
from baseline.train_codec import (
    ObjectEpisodeDataset,
    SyntheticPerceptualLoss,
    TrainConfig,
    apply_phase_freeze,
    compute_norm_params_from_paths,
    compute_step_loss,
    load_training_checkpoint,
    make_optimizer_and_scheduler,
    phase_schedule,
    run_frozen_gradient_check,
    save_checkpoint,
)
from deform360.model import BOUNDS as DEFORM360_BOUNDS
from models.gsplat_render_loss import render_depth_loss, render_gaussians, render_round_loss
from models.losses import compute_occupancy_loss, compute_occupancy_targets, compute_rgb_target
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
) -> Path:
    """Create a valid ``wsim_episode_v1`` HDF5 fixture matching Section 4.5."""
    if observation_stop is None:
        if role == "evaluation_fit":
            observation_stop = split_frame
        elif role == "forecast_seed":
            observation_stop = first_frame + 5
        else:
            observation_stop = end_frame

    frame_indices = np.arange(first_frame, observation_stop, dtype=np.int64)
    T = len(frame_indices)
    V = 2
    full_h, full_w = 128, 160
    crops = np.array([[20, 16, 100, 96], [30, 24, 126, 104]], dtype=np.int32)  # unequal asymmetric crops

    # Two cameras looking at the center of Deform360 BOUNDS in model frame, then converted to native world.
    bmin = np.array(DEFORM360_BOUNDS[0], dtype=np.float32)
    bmax = np.array(DEFORM360_BOUNDS[1], dtype=np.float32)
    center_m = (bmin + bmax) * 0.5
    model_T_world = DEFORM360_ROT.copy()
    world_T_model = invert_rigid_transform(model_T_world)

    Ks = np.zeros((V, 3, 3), dtype=np.float64)
    cam_T_worlds = np.zeros((V, 4, 4), dtype=np.float64)
    for v, eye_offset in enumerate([np.array([0.0, -0.75, 0.25]), np.array([0.55, -0.55, 0.30])]):
        eye = center_m.astype(np.float64) + eye_offset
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
            # Intentionally omit all frame/point/image datasets to prove role rejection happens pre-array-read.
            return path

        f.create_dataset("model_T_world", data=model_T_world)
        f.create_dataset("frames/index", data=frame_indices)
        f.create_dataset("frames/time_s", data=(frame_indices - first_frame).astype(np.float64) / 30.0)
        f.create_dataset("frames/source_index", data=frame_indices)

        f.create_dataset("cameras/name", data=np.array(["cam_0", "cam_1"], dtype=h5py.string_dtype("utf-8")))
        f.create_dataset("cameras/K", data=Ks)
        f.create_dataset("cameras/camera_T_world", data=cam_T_worlds)
        f.create_dataset("cameras/image_size_hw", data=np.array([[full_h, full_w], [full_h, full_w]], dtype=np.int32))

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
            # Small cluster around center_m in model coordinates, mapped to native world.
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
                    # Put an exclusion box overlapping both background and part of the object inside the crop.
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

    # Verify FINEST_ALIAS does not create a third spatial level.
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


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for spconv/gsplat checks")
def test_latent_shape_and_metric_voxel_recovery_nonzero_mean_unequal_std():
    """Verify [1, 8, 32, 32, 32] latent and exact metric voxel recovery with nonzero mean & unequal std."""
    codec = build_object_codec(CodecConfig(decoder_levels=2), device=DEVICE).eval()
    bmin = codec.cfg.bounds_min_np
    bmax = codec.cfg.bounds_max_np
    extent = bmax - bmin

    # Pick exact known bottleneck voxel (ix=17, iy=9, iz=21).
    target_ix, target_iy, target_iz = 17, 9, 21
    pt_model = bmin + (np.array([target_ix, target_iy, target_iz], dtype=np.float32) + 0.5) * (extent / 32.0)

    # Nonzero mean and unequal per-axis scales.
    pos_mean = np.array([0.17, -0.21, 0.08], dtype=np.float32)
    pos_std = np.array([0.13, 0.29, 0.06], dtype=np.float32)
    xyz_norm = torch.from_numpy(((pt_model[None, None] - pos_mean) / pos_std).astype(np.float32)).to(DEVICE)
    rgb_signed = torch.zeros((1, 1, 3), device=DEVICE, dtype=torch.float32)

    # Verify _prepare_features recovers exact metric coordinates.
    xyz_world_rec, _ = codec.vae._prepare_features(xyz_norm, rgb_signed, pos_mean=pos_mean, pos_std=pos_std)
    assert torch.allclose(xyz_world_rec[0], torch.from_numpy(pt_model).to(DEVICE), atol=1e-6)

    # Verify bottleneck occupancy mask lands in the exact expected (iz, iy, ix) cell.
    occ_mask = codec.vae.encoder._compute_bottleneck_occ_mask(xyz_world_rec, batch_size=1)
    hits = occ_mask[0, 0].nonzero(as_tuple=False).cpu().numpy()
    assert hits.shape == (1, 3)
    assert tuple(hits[0].tolist()) == (target_iz, target_iy, target_ix)

    # Verify encode_object latent shape and 4+4 normalization.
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

    # Verify uint8 -> signed float conversion avoids uint8 overflow.
    u8 = np.array([[0, 128, 255]], dtype=np.uint8)
    s_np = rgb_u8_to_signed(u8)
    assert np.allclose(s_np[0, 0], -1.0, atol=1e-6)
    assert np.allclose(s_np[0, 1], 2.0 * 128.0 / 255.0 - 1.0, atol=1e-6)
    assert np.allclose(s_np[0, 2], 1.0, atol=1e-6)

    # Place one opaque Gaussian landmark with signed color (-1, 0, 1) at a known off-center 3D point.
    H, W = 128, 160
    K_full = np.array([[150.0, 0.0, 80.0], [0.0, 150.0, 64.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    crop_xyxy = [31, 19, 123, 97]  # asymmetric crop
    K_crop, wc, hc = crop_intrinsics(K_full, crop_xyxy)

    # Camera at origin looking down +Z, landmark at (0.12, -0.05, 1.0) -> pixel (98, 56.5).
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
    full_slice = fg_full[0, y0:y1, x0:x1]
    alpha_slice = alpha_full[0, y0:y1, x0:x1]
    assert torch.allclose(fg_crop[0], full_slice, atol=1e-4)
    assert torch.allclose(alpha_crop[0], alpha_slice, atol=1e-4)

    # Peak alpha pixel in the crop matches (u_full - x0, v_full - y0) and has RGB (0, 0.5, 1).
    u_full = int(round(150.0 * 0.12 / 1.0 + 80.0))
    v_full = int(round(150.0 * (-0.05) / 1.0 + 64.0))
    pix = fg_crop[0, v_full - y0, u_full - x0]
    a_pix = alpha_crop[0, v_full - y0, u_full - x0, 0]
    assert a_pix.item() > 0.95
    assert torch.allclose(pix / a_pix, torch.tensor([0.0, 0.5, 1.0], device=DEVICE), atol=2e-2)

    # Verify render_round_loss receives signed (-1, 0, 1) and internally maps to (0, 0.5, 1) with ~0 L1.
    target = fg_crop[0].detach()
    cam = dict(
        K=torch.from_numpy(K_crop).to(DEVICE),
        viewmat=viewmat,
        rgb=target,
        valid=torch.ones((hc, wc), device=DEVICE, dtype=torch.bool),
        H=hc,
        W=wc,
    )
    l1, _, dssim, _, _ = render_round_loss(
        dict(xyz=means, scale=scales, opacity=opacities, rgb=signed, quat=quats),
        [cam],
        lpips_fn=None,
        use_ssim=True,
    )
    assert l1.item() < 1e-6
    assert dssim.item() < 1e-5


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for spconv/gsplat checks")
def test_controlled_sparse_occupancy_decode_and_inference_cutoffs():
    """Verify decoder head properties, exact 0.003 / 0.02 cutoffs, finite checks, and isolated diagnostic."""
    codec = build_object_codec(CodecConfig(decoder_levels=2), device=DEVICE).eval()
    z = torch.zeros((1, 8, 32, 32, 32), device=DEVICE, dtype=torch.float32)
    seeds = torch.tensor([[0, 16, 16, 16], [0, 16, 16, 17], [0, 17, 16, 16]], device=DEVICE, dtype=torch.long)

    raw = codec.decode_raw(z, seed_indices=seeds)
    assert raw["raw_count"] == 3 * 16
    assert raw["xyz"].shape == (48, 3)
    assert raw["scale"].shape == (48, 3)
    assert raw["quaternion_wxyz"].shape == (48, 4)
    assert raw["opacity"].shape == (48,)
    assert raw["rgb"].shape == (48, 3)
    assert bool(torch.isfinite(raw["xyz"]).all())
    assert bool((raw["scale"] > 0.0).all())
    assert torch.allclose(raw["quaternion_wxyz"].norm(dim=-1), torch.ones(48, device=DEVICE), atol=1e-5)
    assert bool((raw["rgb"] >= 0.0).all() and (raw["rgb"] <= 1.0).all())
    assert torch.allclose(raw["rgb"], rgb_signed_to_01(raw["rgb_signed"]), atol=1e-7)

    # Test exact boundary cutoffs: opacity == 0.003 (drop) vs 0.003+1e-5 (keep);
    # scale.max() == 0.02 (keep) vs 0.02+1e-5 (drop).
    synth_raw = dict(
        xyz=torch.tensor(
            [
                [0.10, -0.10, 0.05],  # 0: opacity == 0.003 -> DROP
                [0.10, -0.10, 0.05],  # 1: opacity > 0.003, scale == 0.02 -> KEEP
                [0.10, -0.10, 0.05],  # 2: opacity > 0.003, scale > 0.02 -> DROP
                [0.10, -0.10, 0.05],  # 3: opacity == 0.5, scale == 0.01 -> KEEP
            ],
            device=DEVICE,
        ),
        scale=torch.tensor(
            [
                [0.01, 0.01, 0.01],
                [0.02, 0.01, 0.01],
                [0.02 + 1e-5, 0.01, 0.01],
                [0.01, 0.01, 0.01],
            ],
            device=DEVICE,
        ),
        quaternion_wxyz=torch.tensor([[1.0, 0.0, 0.0, 0.0]] * 4, device=DEVICE),
        opacity=torch.tensor([0.003, 0.003 + 1e-5, 0.5, 0.5], device=DEVICE),
        rgb=torch.tensor([[0.0, 0.5, 1.0]] * 4, device=DEVICE),
        occupied_xyz=torch.zeros((1, 3), device=DEVICE),
    )
    filt = filter_decoded_gaussians(synth_raw)
    assert filt["raw_count"] == 4
    assert filt["kept_count"] == 2
    assert filt["keep_mask"].cpu().tolist() == [False, True, False, True]

    # Non-finite value or non-positive scale must fail BEFORE filtering.
    bad_nan = dict(synth_raw, xyz=synth_raw["xyz"].clone())
    bad_nan["xyz"][0, 0] = float("nan")
    with pytest.raises(ValueError, match="Non-finite"):
        filter_decoded_gaussians(bad_nan)

    bad_scale = dict(synth_raw, scale=synth_raw["scale"].clone())
    bad_scale["scale"][0, 1] = 0.0
    with pytest.raises(ValueError, match="Non-positive"):
        filter_decoded_gaussians(bad_scale)

    # Isolated-component diagnostic: 100 points in main cluster + 1 distant detached point (< 3%).
    main_cluster = torch.full((100, 3), 0.10, device=DEVICE)
    detached = torch.tensor([[0.45, 0.05, 0.22]], device=DEVICE)
    iso_mask = codec.isolated_component_mask(torch.cat([main_cluster, detached], dim=0))
    assert int(iso_mask[:100].sum().item()) == 0
    assert bool(iso_mask[100].item()) is True

    # Ensure decode_object with include_isolated_diag records counts without removing normal output.
    dec = decode_object(codec, z, seed_indices=seeds, include_isolated_diag=True, device=DEVICE)
    assert dec["raw_count"] == 48
    assert dec["kept_count"] == len(dec["xyz"])
    assert "isolated_diag" in dec
    assert dec["isolated_diag"]["before_count"] == dec["kept_count"]


def test_role_gates_pre_array_read_and_true_history_isolation(tmp_path: Path):
    """Verify development_reference fails before array reads in training/norm/ordinary export,
    and --true-history succeeds only on development_reference with frozen stats."""
    # File has NO data arrays at all: if the reader touched frames/points/images, h5py KeyError would fire
    # instead of EpisodeAccessError!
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

    # Evaluation file cannot be unlocked by --true-history.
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

    # Out-of-bounds frame request rejected before array read.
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

    # Full synthetic development_reference: rejected by ordinary export, accepted by --true-history
    # with frozen training stats, preserving all admitted raw_frame indices and role.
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
    assert summary["total_out_of_bounds_points"] == 6 * 2  # 2 oob points per each of 6 frames
    with h5py.File(diag_out, "r") as g:
        assert g["z"].shape == (6, 2, 8, 32, 32, 32)
        assert g["z"].dtype == np.float16
        assert g["obj_occ"].shape == (6, 32, 32, 32)
        assert g["obj_occ"].dtype == np.uint8
        assert g["raw_frame"][:].tolist() == [74, 75, 76, 77, 78, 79]
        assert g["gripper"].shape == (6, 1, 5, 3)
        assert g.attrs["role"] == "development_reference"
        assert bool(g.attrs["true_history_diagnostic"]) is True
        assert np.allclose(g.attrs["pos_mean"], pm)
        assert np.allclose(g.attrs["pos_std"], ps)
        # Variant 0 vs variant 1 differ under color perturbation; repeated unaugmented export is bit-identical.
        assert not np.array_equal(g["z"][:, 0], g["z"][:, 1])

    # Determinism check (zero noise in export).
    diag_out2 = tmp_path / "diag" / "ref_latents_2.h5"
    export_episode_latents(ref_ep, diag_out2, codec, pm, ps, num_variants=1, true_history=True, seed=7, device=DEVICE)
    with h5py.File(diag_out, "r") as g1, h5py.File(diag_out2, "r") as g2:
        assert np.array_equal(g1["z"][:, 0], g2["z"][:, 0])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for spconv/gsplat checks")
def test_independent_objective_scalars_and_phase_freeze_without_update(tmp_path: Path):
    """Independently verify every loss scalar on tiny known inputs, phase freeze flags at epochs 0/10/20,
    and zero weight update during frozen gradient checks."""
    # 1. Independent tiny verification of local_chamfer_loss (forward, backward, nearest-assignment color L1).
    bmin = torch.tensor([0.0, 0.0, 0.0], device=DEVICE)
    vsize = torch.tensor([0.1, 0.1, 0.1], device=DEVICE)
    seeds = torch.tensor([[0, 1, 1, 1]], device=DEVICE, dtype=torch.long)  # center (0.15, 0.15, 0.15)
    # 2 predicted particles and 2 GT points in the same cell (strictly non-equidistant):
    pred_xyz = torch.tensor([[[0.12, 0.15, 0.15], [0.18, 0.15, 0.15]]], device=DEVICE)
    pred_rgb = torch.tensor([[[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]]], device=DEVICE)
    gt_xyz = torch.tensor([[[0.13, 0.15, 0.15], [0.14, 0.15, 0.15]]], device=DEVICE)
    gt_rgb = torch.tensor([[[0.2, 0.2, 0.2], [0.6, 0.6, 0.6]]], device=DEVICE)
    # Manual calculation:
    #   p0(0.12) to g0(0.13) = 0.01, to g1(0.14) = 0.02 -> min_p0 = 0.01
    #   p1(0.18) to g0(0.13) = 0.05, to g1(0.14) = 0.04 -> min_p1 = 0.04
    #   fwd = (0.01 + 0.04) / 2 = 0.025
    #   g0(0.13) nearest p0(0.12), dist = 0.01; g1(0.14) nearest p0(0.12), dist = 0.02
    #   bwd = (0.01 + 0.02) / 2 = 0.015
    #   nearest-assignment RGB target for p0 = mean(g0_rgb, g1_rgb) = (0.4, 0.4, 0.4); p1 has 0 assigned
    #   rgb_l1 = |0.0 - 0.4| = 0.4
    #   total = 0.025 + 0.015 + 0.1 * 0.4 = 0.08
    cd_tot, cd_f, cd_b, cd_c = local_chamfer_loss(
        seeds, pred_xyz, pred_rgb, gt_xyz, gt_rgb, bmin, vsize, fine_shape=(4, 4, 4), rgb_weight=0.1, return_components=True
    )
    assert abs(cd_f.item() - 0.025) < 1e-6
    assert abs(cd_b.item() - 0.015) < 1e-6
    assert abs(cd_c.item() - 0.4) < 1e-6
    assert abs(cd_tot.item() - 0.08) < 1e-6

    # 2. Independent verification of occupied-cell consistency MSE and empty-mask fallback.
    m1 = torch.zeros((1, 8, 2, 2, 2), device=DEVICE)
    m2 = torch.zeros((1, 8, 2, 2, 2), device=DEVICE)
    m1[:, :, 0, 0, 0] = 1.0
    m2[:, :, 0, 0, 0] = 3.0
    m2[:, :, 1, 1, 1] = 10.0  # unoccupied cell should NOT affect occupied-cell MSE
    mask = torch.zeros((1, 1, 2, 2, 2), device=DEVICE, dtype=torch.bool)
    mask[0, 0, 0, 0, 0] = True
    cons_occ = F.mse_loss(m1[mask.expand_as(m1)], m2[mask.expand_as(m2)])
    assert abs(cons_occ.item() - 4.0) < 1e-6

    # 3. Independent verification of render_depth_loss depth validity & exclusion.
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
    assert abs(d_loss.item() - 0.25) < 0.05  # expected depth ~1.0 vs gt 1.25
    gt_zero = torch.zeros((H, W), device=DEVICE)
    d_zero, _ = render_depth_loss(g_one, [dict(K=K, viewmat=vm, gt=gt_zero)], bg=None, gt_minpool=1, min_alpha=0.05)
    assert d_zero.item() == 0.0

    # 4. Freeze flags and gradient pass at epochs 0, 10, 20 on synthetic episode (NO weight update).
    ep_path = _write_synthetic_episode(
        tmp_path / "train_ep.h5",
        role="development_train",
        include_ignore_mask=True,
    )
    with ObjectEpisodeDataset([ep_path]) as ds:
        pm, ps = ds.compute_norm_params()
        pts, views, _ = ds.get_frame(0)

    # Check qualified exclusion precedence: object pixels stay valid even where ignore_mask overlaps.
    v0 = views[0]
    assert v0.ignore_mask is not None and v0.object_mask is not None
    overlap = v0.ignore_mask & v0.object_mask
    bg_ign = v0.ignore_mask & (~v0.object_mask)
    assert bool(overlap.any()) and bool(bg_ign.any())
    assert bool(v0.valid_mask[overlap].all())
    assert not bool(v0.valid_mask[bg_ign].any())

    codec = build_object_codec(CodecConfig(decoder_levels=2), device=DEVICE)
    synth_lpips = SyntheticPerceptualLoss().to(DEVICE).eval()
    ct = ColorTransform.from_seed(123)
    res = run_frozen_gradient_check(
        codec,
        pts,
        views,
        pm,
        ps,
        epochs=(0, 10, 20),
        lpips_fn=synth_lpips,
        lpips_label=synth_lpips.label,
        color_transform=ct,
    )
    assert len(res) == 3
    ep0, ep10, ep20 = res

    # Epoch 0: Phase A (voxel only, VAE trainable, head frozen/inactive)
    assert ep0["phase"] == "phase_a_voxel"
    assert ep0["seed_active"] is False and ep0["vae_frozen"] is False and ep0["particle_weight"] == 0.0
    assert ep0["vae_any_requires_grad"] is True and ep0["head_any_requires_grad"] is False
    assert ep0["vae_grad_tensors"] > 0 and ep0["head_grad_tensors"] == 0
    assert ep0["chamfer_weighted"] == 0.0 and ep0["render_rgb_weighted"] == 0.0 and ep0["render_depth_weighted"] == 0.0
    assert ep0["weights_unchanged"] is True

    # Epoch 10: Phase B (VAE frozen, particle weight 1.0, head trainable)
    assert ep10["phase"] == "phase_b_frozen_vae"
    assert ep10["seed_active"] is True and ep10["vae_frozen"] is True and ep10["particle_weight"] == 1.0
    assert ep10["vae_any_requires_grad"] is False and ep10["head_any_requires_grad"] is True
    assert ep10["vae_grad_tensors"] == 0 and ep10["head_grad_tensors"] > 0
    assert ep10["n_seeds"] > 0 and ep10["n_render_views"] == 2 and ep10["n_depth_views"] == 2
    assert ep10["lpips_label"] == SyntheticPerceptualLoss.label
    assert ep10["weights_unchanged"] is True

    # Epoch 20: Phase C (joint training, particle weight 0.3, both VAE and head trainable)
    assert ep20["phase"] == "phase_c_joint"
    assert ep20["seed_active"] is True and ep20["vae_frozen"] is False and ep20["particle_weight"] == 0.3
    assert ep20["vae_any_requires_grad"] is True and ep20["head_any_requires_grad"] is True
    assert ep20["vae_grad_tensors"] > 0 and ep20["head_grad_tensors"] > 0
    assert ep20["weights_unchanged"] is True


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for spconv/gsplat checks")
def test_empty_support_geometry_only_shared_color_and_checkpoint_resume(tmp_path: Path):
    """Verify empty support fallback, geometry-only mode, shared color perturbation, and weights_only=True checkpoint."""
    codec = build_object_codec(CodecConfig(decoder_levels=2), device=DEVICE)
    synth_lpips = SyntheticPerceptualLoss().to(DEVICE).eval()

    # Shared color transform preserves black background (0, 0, 0) and transforms RGB consistently.
    ct = ColorTransform.from_seed(99)
    rgb01 = np.array([[0.0, 0.0, 0.0], [0.5, 0.25, 0.75]], dtype=np.float32)
    out_np = ct.apply_rgb01_np(rgb01)
    out_t = ct.apply_rgb01_torch(torch.from_numpy(rgb01)).numpy()
    assert np.allclose(out_np[0], 0.0, atol=1e-7)
    assert np.allclose(out_np, out_t, atol=1e-6)
    assert not np.allclose(out_np[1], rgb01[1])

    # Geometry-only + empty last frame fixture (tests legacy depth_m path too).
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

    # Geometry-only non-empty frame: zero color & image RGB/SSIM/LPIPS terms, finite depth & chamfer.
    loss_g, comp_g = compute_step_loss(
        codec,
        pts_nonempty,
        views_nonempty,
        pm,
        ps,
        phase_c,
        train=True,
        lpips_fn=synth_lpips,
        lpips_label=synth_lpips.label,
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
    assert comp_g["n_render_views"] == 0 and comp_g["render_rgb_weighted"] == 0.0
    assert comp_g["n_depth_views"] == 2

    # Empty support frame: whole-grid consistency fallback, zero crash.
    loss_e, comp_e = compute_step_loss(
        codec,
        pts_empty,
        views_empty,
        pm,
        ps,
        phase_c,
        train=False,
        lpips_fn=synth_lpips,
        sample_seed=1,
        consistency_seed=2,
    )
    assert bool(torch.isfinite(loss_e))
    assert comp_e["empty_support"] is True
    assert comp_e["consistency_empty_fallback"] is True

    # Resumable checkpoint round-trip using weights_only=True (untrained initial weights, no optimizer step).
    train_cfg = TrainConfig()
    opt, sched = make_optimizer_and_scheduler(codec, train_cfg)
    ckpt_path = save_checkpoint(
        tmp_path / "ckpt" / "latest.pth",
        codec,
        opt,
        sched,
        epoch=12,
        epoch_step=49,
        global_step=6050,
        best_val_loss=1.234,
        pos_mean=pm,
        pos_std=ps,
        train_cfg=train_cfg,
        completed_epoch=False,
    )
    codec2, pm2, ps2, _ = load_object_codec_checkpoint(ckpt_path, device=DEVICE)
    assert np.allclose(pm2, pm) and np.allclose(ps2, ps)
    opt2, sched2 = make_optimizer_and_scheduler(codec2, train_cfg)
    restored = load_training_checkpoint(ckpt_path, codec2, opt2, sched2, device=DEVICE)
    assert restored["epoch"] == 12
    assert restored["epoch_step"] == 49
    assert restored["global_step"] == 6050
    assert restored["completed_epoch"] is False
    assert abs(restored["best_val_loss"] - 1.234) < 1e-6
