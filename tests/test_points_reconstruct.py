"""Tests for points_layout='reconstruct_v1' and image_layout='tight_crop_v1' in the simulator fork."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys

import cv2
import h5py
import numpy as np
import pytest

from baseline.episode import EpisodeReader, WorkspaceBounds, transform_points_rigid
from baseline.points_reconstruct import (
    IMAGE_LAYOUT_TIGHT_CROP_V1,
    POINTS_LAYOUT_RECONSTRUCT_V1,
    POINTS_LAYOUT_STORED,
    compute_frame_points_digest,
    reconstruct_frame_points,
)
from baseline.train_codec import (
    FastEpisodeLoader,
    FramePassSampler,
    ObjectEpisodeDataset,
    compute_norm_params_from_paths,
    iter_epoch_prepared_steps,
    phase_schedule,
)

DEFORM360_MODEL_T_WORLD = np.array(
    [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, -1.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ],
    dtype=np.float64,
)
UTF8 = h5py.string_dtype(encoding="utf-8")
VLEN_U8 = h5py.vlen_dtype(np.dtype("uint8"))


def _encode_png_cv2(arr: np.ndarray, *, is_rgb: bool = False) -> np.ndarray:
    img = np.ascontiguousarray(arr[..., ::-1]) if is_rgb else np.ascontiguousarray(arr)
    ok, enc = cv2.imencode(".png", img, [cv2.IMWRITE_PNG_COMPRESSION, 6])
    assert ok
    return np.ascontiguousarray(enc.reshape(-1), dtype=np.uint8)


def _write_paired_episodes(
    tmp_path: Path,
    *,
    n_frames: int = 8,
    simulate_blas_perturbation_m: float = 0.0,
    color_available: bool = True,
) -> tuple[Path, Path]:
    """Create a paired (stored full-crop, reconstruct_v1 tight-crop) episode fixture."""
    ws_min = np.array([-0.30, -0.30, -0.30], dtype=np.float64)
    ws_max = np.array([0.30, 0.30, 0.30], dtype=np.float64)

    # Two calibrated cameras (with nonzero skew on cam 0)
    def _rot_z(a: float) -> np.ndarray:
        c, s = np.cos(a), np.sin(a)
        return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)

    def _rot_x(a: float) -> np.ndarray:
        c, s = np.cos(a), np.sin(a)
        return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)

    cTw0 = np.eye(4, dtype=np.float64)
    cTw0[:3, :3] = _rot_z(0.15) @ _rot_x(-0.2)
    cTw0[:3, 3] = [0.04, -0.02, 0.85]
    cTw1 = np.eye(4, dtype=np.float64)
    cTw1[:3, :3] = _rot_z(-0.22) @ _rot_x(0.18)
    cTw1[:3, 3] = [-0.05, 0.03, 0.92]

    K = np.stack(
        [
            np.array([[95.0, 0.25, 40.0], [0.0, 96.0, 32.0], [0.0, 0.0, 1.0]], dtype=np.float64),
            np.array([[110.0, 0.0, 48.0], [0.0, 108.0, 36.0], [0.0, 0.0, 1.0]], dtype=np.float64),
        ],
        axis=0,
    )
    cTw = np.stack([cTw0, cTw1], axis=0)
    hw = np.array([[64, 80], [72, 96]], dtype=np.int32)
    crop = np.array([[8, 6, 56, 54], [12, 8, 76, 60]], dtype=np.int32)
    V = 2

    stored_path = tmp_path / "ep_stored.h5"
    recon_path = tmp_path / "ep_reconstruct_v1.h5"

    def _init_common(f: h5py.File) -> None:
        f.attrs["format_version"] = "wsim_episode_v1"
        f.attrs["source"] = "deform360"
        f.attrs["recording_id"] = "synth/pair_ep"
        f.attrs["case_id"] = ""
        f.attrs["role"] = "development_train"
        f.attrs["first_frame"] = np.int64(10)
        f.attrs["split_frame"] = np.int64(10 + n_frames)
        f.attrs["end_frame"] = np.int64(10 + n_frames)
        f.attrs["source_start"] = np.int64(10)
        f.attrs["observation_stop"] = np.int64(10 + n_frames)
        f.attrs["fps"] = np.float64(30.0)
        f.attrs["color_available"] = np.bool_(color_available)
        if not color_available:
            f.attrs["absent_modality_reason"] = "geometry_only_test"
        f.attrs["depth_unit_m"] = np.float64(0.001)
        f.attrs["mask_status"] = "object_mask_only"
        f.attrs["exporter_commit"] = "deadbeef"
        f.attrs["object_id"] = "synth"
        f.attrs["workspace_min_m"] = ws_min
        f.attrs["workspace_max_m"] = ws_max
        f.create_dataset("workspace_min_m", data=ws_min)
        f.create_dataset("workspace_max_m", data=ws_max)
        f.create_dataset("model_T_world", data=DEFORM360_MODEL_T_WORLD)

        g_cam = f.create_group("cameras")
        g_cam.create_dataset("name", data=np.array(["cam_0", "cam_1"], dtype=object), dtype=UTF8)
        g_cam.create_dataset("K", data=K)
        g_cam.create_dataset("camera_T_world", data=cTw)
        g_cam.create_dataset("image_size_hw", data=hw)

        g_fr = f.create_group("frames")
        idx = np.arange(10, 10 + n_frames, dtype=np.int64)
        g_fr.create_dataset("index", data=idx)
        g_fr.create_dataset("time_s", data=(idx - 10).astype(np.float64) / 30.0)
        g_fr.create_dataset("source_index", data=idx)

        g_exp = f.create_group("exposures")
        g_exp.create_dataset("frame_index", data=np.repeat(idx[:, None], V, axis=1))
        g_exp.create_dataset("available", data=np.ones((n_frames, V), dtype=np.uint8))

    with h5py.File(stored_path, "w") as fs, h5py.File(recon_path, "w") as fr:
        _init_common(fs)
        _init_common(fr)
        fr.attrs["points_layout"] = POINTS_LAYOUT_RECONSTRUCT_V1
        fr.attrs["image_layout"] = IMAGE_LAYOUT_TIGHT_CROP_V1

        gs_img = fs.create_group("images")
        gs_img.attrs["depth_unit_m"] = np.float64(0.001)
        gs_img.create_dataset("crop_xyxy", data=crop)
        ds_s_depth = gs_img.create_dataset("depth_png", shape=(n_frames, V), dtype=VLEN_U8)
        ds_s_depth.attrs["depth_unit_m"] = np.float64(0.001)
        ds_s_obj = gs_img.create_dataset("object_png", shape=(n_frames, V), dtype=VLEN_U8)
        ds_s_rgb = gs_img.create_dataset("rgb_png", shape=(n_frames, V), dtype=VLEN_U8) if color_available else None

        gr_img = fr.create_group("images")
        gr_img.attrs["depth_unit_m"] = np.float64(0.001)
        gr_img.attrs["image_layout"] = IMAGE_LAYOUT_TIGHT_CROP_V1
        gr_img.create_dataset("crop_xyxy", data=crop)
        ds_r_tight = gr_img.create_dataset("tight_crop_xyxy", shape=(n_frames, V, 4), dtype=np.int32)
        ds_r_depth = gr_img.create_dataset("depth_png", shape=(n_frames, V), dtype=VLEN_U8)
        ds_r_depth.attrs["depth_unit_m"] = np.float64(0.001)
        ds_r_obj = gr_img.create_dataset("object_png", shape=(n_frames, V), dtype=VLEN_U8)
        ds_r_rgb = gr_img.create_dataset("rgb_png", shape=(n_frames, V), dtype=VLEN_U8) if color_available else None

        all_xyz, all_uv, all_cam, all_rgb = [], [], [], []
        offsets = [0]
        digests = []
        n_totals = []
        n_ins = []
        n_oobs = []

        for t in range(n_frames):
            rng = np.random.default_rng(500 + t)
            d_views, m_views, r_views = [], [], []
            for v in range(V):
                x0, y0, x1, y1 = (int(c) for c in crop[v])
                hc, wc = y1 - y0, x1 - x0
                depth_mm = np.zeros((hc, wc), dtype=np.uint16)
                mask = np.zeros((hc, wc), dtype=bool)
                rgb = np.zeros((hc, wc, 3), dtype=np.uint8)
                if not (t == 1 and v == 1):  # empty view on frame 1, cam 1
                    r0, r1 = 8, 22
                    c0, c1 = 10, 26
                    mask[r0:r1, c0:c1] = True
                    depth_mm[r0:r1, c0:c1] = rng.integers(820, 910, size=(r1 - r0, c1 - c0), dtype=np.uint16)
                    rgb[r0:r1, c0:c1] = rng.integers(10, 250, size=(r1 - r0, c1 - c0, 3), dtype=np.uint8)
                d_views.append(depth_mm)
                m_views.append(mask)
                r_views.append(rgb)

                ds_s_depth[t, v] = _encode_png_cv2(depth_mm)
                ds_s_obj[t, v] = _encode_png_cv2(mask.astype(np.uint8) * 255)
                if ds_s_rgb is not None:
                    ds_s_rgb[t, v] = _encode_png_cv2(rgb, is_rgb=True)

                active = mask | (depth_mm > 0) | (np.any(rgb != 0, axis=-1) if color_available else False)
                if not bool(active.any()):
                    ds_r_tight[t, v] = [0, 0, 0, 0]
                    ds_r_depth[t, v] = np.empty((0,), dtype=np.uint8)
                    ds_r_obj[t, v] = np.empty((0,), dtype=np.uint8)
                    if ds_r_rgb is not None:
                        ds_r_rgb[t, v] = np.empty((0,), dtype=np.uint8)
                else:
                    ys = np.flatnonzero(active.any(axis=1))
                    xs = np.flatnonzero(active.any(axis=0))
                    tx0, ty0, tx1, ty1 = int(xs[0]), int(ys[0]), int(xs[-1]) + 1, int(ys[-1]) + 1
                    ds_r_tight[t, v] = [tx0, ty0, tx1, ty1]
                    ds_r_depth[t, v] = _encode_png_cv2(depth_mm[ty0:ty1, tx0:tx1])
                    ds_r_obj[t, v] = _encode_png_cv2(mask[ty0:ty1, tx0:tx1].astype(np.uint8) * 255)
                    if ds_r_rgb is not None:
                        ds_r_rgb[t, v] = _encode_png_cv2(rgb[ty0:ty1, tx0:tx1], is_rgb=True)

            xyz, uv, cam, rgb_pts = reconstruct_frame_points(
                d_views,
                m_views,
                r_views if color_available else None,
                K,
                cTw,
                crop,
                np.ones((V,), dtype=np.uint8),
                depth_unit_m=0.001,
            )
            digests.append(compute_frame_points_digest(xyz, uv, cam, rgb_pts))

            # Add 5 synthetic out-of-workspace points into stored file only to verify
            # total/out-of-bounds tracking and identical in-bounds training clouds.
            oob_xyz = np.full((5, 3), 2.5, dtype=np.float32)
            oob_uv = np.zeros((5, 2), dtype=np.int32)
            oob_cam = np.zeros((5,), dtype=np.uint8)
            oob_rgb = np.full((5, 3), 123, dtype=np.uint8)

            xyz_stored = xyz.copy()
            if simulate_blas_perturbation_m > 0.0 and len(xyz_stored) > 0:
                # Perturb coordinate near zero by <= 1e-9 m (float32 ULP at 1e-6 is ~1e-13).
                xyz_stored[0, 0] = np.float32(float(xyz_stored[0, 0]) + simulate_blas_perturbation_m)

            all_xyz.append(np.concatenate([xyz_stored, oob_xyz], axis=0))
            all_uv.append(np.concatenate([uv, oob_uv], axis=0))
            all_cam.append(np.concatenate([cam, oob_cam], axis=0))
            if color_available:
                assert rgb_pts is not None
                all_rgb.append(np.concatenate([rgb_pts, oob_rgb], axis=0))
            offsets.append(offsets[-1] + len(xyz_stored) + 5)
            n_totals.append(len(xyz) + 5)
            n_ins.append(len(xyz))
            n_oobs.append(5)

        gs_pts = fs.create_group("points")
        gs_pts.create_dataset("offsets", data=np.array(offsets, dtype=np.int64))
        gs_pts.create_dataset("xyz", data=np.concatenate(all_xyz, axis=0))
        gs_pts.create_dataset("uv", data=np.concatenate(all_uv, axis=0))
        gs_pts.create_dataset("camera", data=np.concatenate(all_cam, axis=0))
        if color_available:
            gs_pts.create_dataset("rgb", data=np.concatenate(all_rgb, axis=0))

        gr_pts = fr.create_group("points")
        gr_pts.create_dataset("frame_sha256", data=np.array(digests, dtype=object), dtype=UTF8)
        gr_pts.create_dataset("n_points_total", data=np.array(n_totals, dtype=np.int64))
        gr_pts.create_dataset("n_points_in_bounds", data=np.array(n_ins, dtype=np.int64))
        gr_pts.create_dataset("n_points_out_of_bounds", data=np.array(n_oobs, dtype=np.int64))

    return stored_path, recon_path


def test_fork_reconstruct_v1_no_blas_and_digest_guard(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    stored_path, recon_path = _write_paired_episodes(tmp_path, n_frames=6)

    def _forbid(*args, **kwargs):
        raise AssertionError("BLAS/LAPACK call is forbidden during reconstruct_v1 reading")

    monkeypatch.setattr(np.linalg, "inv", _forbid)
    monkeypatch.setattr(np.linalg, "det", _forbid)
    monkeypatch.setattr(np, "matmul", _forbid)
    monkeypatch.setattr(np, "dot", _forbid)

    with EpisodeReader(stored_path) as rs, EpisodeReader(recon_path) as rr:
        assert rs.points_layout == POINTS_LAYOUT_STORED
        assert rr.points_layout == POINTS_LAYOUT_RECONSTRUCT_V1
        assert rr.image_layout == IMAGE_LAYOUT_TIGHT_CROP_V1
        with ThreadPoolExecutor(max_workers=8) as pool:
            for slot in range(len(rs)):
                cs = rs.read_frame_points(slot)
                cr = rr.read_frame_points(slot, decode_pool=pool)
                assert cr.n_total == cs.n_total
                assert cr.n_in_bounds == cs.n_in_bounds
                assert cr.n_out_of_bounds == cs.n_out_of_bounds
                assert np.array_equal(cr.xyz_model_in_bounds, cs.xyz_model_in_bounds)
                assert np.array_equal(cr.rgb_u8_in_bounds, cs.rgb_u8_in_bounds)
                vs = rs.read_frame_render_views(slot)
                vr = rr.read_frame_render_views(slot)
                assert len(vs) == len(vr)
                for a, b in zip(vs, vr):
                    assert np.array_equal(a.rgb01, b.rgb01)
                    assert np.array_equal(a.depth_m, b.depth_m)
                    assert np.array_equal(a.object_mask, b.object_mask)
                    assert np.array_equal(a.valid_mask, b.valid_mask)

    # Tampered digest must fail closed.
    with h5py.File(recon_path, "r+") as f:
        f["points/frame_sha256"][0] = "f" * 64
    with EpisodeReader(recon_path) as rr:
        with pytest.raises(ValueError, match="digest mismatch"):
            rr.read_frame_points(0)


@pytest.mark.parametrize("decode_workers", [1, 8])
def test_training_batches_identical_old_vs_new_files(tmp_path: Path, decode_workers: int) -> None:
    stored_path, recon_path = _write_paired_episodes(tmp_path, n_frames=8)

    mean_s, std_s = compute_norm_params_from_paths([stored_path], n_sample=6, max_pts_per_frame=200, seed=0)
    mean_r, std_r = compute_norm_params_from_paths([recon_path], n_sample=6, max_pts_per_frame=200, seed=0)
    assert np.array_equal(mean_s, mean_r)
    assert np.array_equal(std_s, std_r)

    phase = phase_schedule(20)

    with ObjectEpisodeDataset([stored_path]) as ds_s, ObjectEpisodeDataset([recon_path]) as ds_r:
        with FastEpisodeLoader(ds_s, cache_mb=0, decode_workers=decode_workers) as ld_s, FastEpisodeLoader(
            ds_r, cache_mb=0, decode_workers=decode_workers
        ) as ld_r:
            steps_s = list(
                iter_epoch_prepared_steps(
                    ld_s,
                    ep_start_step=0,
                    iters=12,
                    frame_sampler=FramePassSampler(len(ds_s), seed=1701),
                    step_rng=np.random.default_rng(1701),
                    phase=phase,
                    pos_mean=mean_s,
                    pos_std=std_s,
                    max_points=256,
                    color_aug=False,
                    render_views_per_step=2,
                    prefetch_steps=2,
                )
            )
            steps_r = list(
                iter_epoch_prepared_steps(
                    ld_r,
                    ep_start_step=0,
                    iters=12,
                    frame_sampler=FramePassSampler(len(ds_r), seed=1701),
                    step_rng=np.random.default_rng(1701),
                    phase=phase,
                    pos_mean=mean_r,
                    pos_std=std_r,
                    max_points=256,
                    color_aug=False,
                    render_views_per_step=2,
                    prefetch_steps=2,
                )
            )
            assert len(steps_s) == len(steps_r) == 12
            for a, b in zip(steps_s, steps_r):
                assert a.spec.ds_idx == b.spec.ds_idx
                assert a.spec.sample_seed == b.spec.sample_seed
                assert a.spec.consistency_seed == b.spec.consistency_seed
                assert a.spec.view_draw_seed == b.spec.view_draw_seed
                assert a.sampled_view_indices == b.sampled_view_indices
                assert a.frame_points.n_total == b.frame_points.n_total
                assert a.frame_points.n_in_bounds == b.frame_points.n_in_bounds
                assert a.frame_points.n_out_of_bounds == b.frame_points.n_out_of_bounds
                assert np.array_equal(a.prepared_points.pts1, b.prepared_points.pts1)
                assert np.array_equal(a.prepared_points.xyz1_norm, b.prepared_points.xyz1_norm)
                assert np.array_equal(a.prepared_points.rgb1_signed, b.prepared_points.rgb1_signed)
                assert np.array_equal(a.prepared_points.xyz2_norm, b.prepared_points.xyz2_norm)
                assert np.array_equal(a.prepared_points.rgb2_signed, b.prepared_points.rgb2_signed)
                assert len(a.selected_views) == len(b.selected_views)
                for va, vb in zip(a.selected_views, b.selected_views):
                    assert va.cam_index == vb.cam_index
                    assert np.array_equal(va.rgb01, vb.rgb01)
                    assert np.array_equal(va.depth_m, vb.depth_m)
                    assert np.array_equal(va.object_mask, vb.object_mask)
                    assert np.array_equal(va.valid_mask, vb.valid_mask)


def test_m1_compute_norm_params_and_geometry_only_verify_digest(tmp_path: Path) -> None:
    """Audit M1: geometry-only reads and compute_norm_params_from_paths must verify per-frame digests."""
    stored_path, recon_path = _write_paired_episodes(tmp_path, n_frames=6)

    # Undamaged geometry-only read returns rgb_u8=None while verifying the digest.
    with EpisodeReader(recon_path) as rr:
        cloud = rr.read_frame_points(0, include_aux=False, compact_in_bounds=True, need_rgb=False)
        assert cloud.rgb_u8 is None
        assert cloud.n_in_bounds > 0

    mean_s, std_s = compute_norm_params_from_paths([stored_path], n_sample=6, max_pts_per_frame=200, seed=0)
    mean_r, std_r = compute_norm_params_from_paths([recon_path], n_sample=6, max_pts_per_frame=200, seed=0)
    assert np.array_equal(mean_s, mean_r)
    assert np.array_equal(std_s, std_r)

    # Flip one bit in cameras/K without changing file size -> must fail closed on geometry-only & norm stats.
    orig_size = recon_path.stat().st_size
    with h5py.File(recon_path, "r+") as f:
        K = np.asarray(f["cameras/K"][:], dtype=np.float64)
        bits = K[0, 0, 0].view(np.uint64)
        K[0, 0, 0] = (bits ^ np.uint64(1 << 40)).view(np.float64)
        f["cameras/K"][:] = K
    assert recon_path.stat().st_size == orig_size

    with EpisodeReader(recon_path) as rr:
        with pytest.raises(ValueError, match="digest mismatch"):
            rr.read_frame_points(0, include_aux=False, compact_in_bounds=True, need_rgb=False)

    with pytest.raises(ValueError, match="digest mismatch"):
        compute_norm_params_from_paths([recon_path], n_sample=4, max_pts_per_frame=200, seed=0)


def test_deeper_bounded_prefetch_identical_draws_and_memory_cap(tmp_path: Path) -> None:
    """Deeper prefetch (e.g. 8 steps) and tight byte cap produce bit-identical draws and bound memory."""
    import time

    _, recon_path = _write_paired_episodes(tmp_path, n_frames=10)
    mean_r, std_r = compute_norm_params_from_paths([recon_path], n_sample=6, max_pts_per_frame=200, seed=0)
    phase = phase_schedule(20)

    def _collect(prefetch_steps: int, prefetch_max_mb: float, sleep_s: float = 0.0):
        stats: dict[str, object] = {}
        out = []
        with ObjectEpisodeDataset([recon_path]) as ds:
            with FastEpisodeLoader(ds, cache_mb=0, decode_workers=4) as ld:
                for step in iter_epoch_prepared_steps(
                    ld,
                    ep_start_step=0,
                    iters=16,
                    frame_sampler=FramePassSampler(len(ds), seed=2026),
                    step_rng=np.random.default_rng(2026),
                    phase=phase,
                    pos_mean=mean_r,
                    pos_std=std_r,
                    max_points=256,
                    color_aug=True,
                    render_views_per_step=2,
                    prefetch_steps=prefetch_steps,
                    prefetch_max_mb=prefetch_max_mb,
                    prefetch_stats=stats,
                ):
                    out.append(step)
                    if sleep_s > 0.0:
                        time.sleep(sleep_s)
        return out, stats

    ref_steps, ref_stats = _collect(prefetch_steps=0, prefetch_max_mb=1024.0)
    deep_steps, deep_stats = _collect(prefetch_steps=8, prefetch_max_mb=1024.0, sleep_s=0.015)
    # Tight budget smaller than 1 step -> must still make progress (no deadlock) and cap ready queue at 1 step.
    tight_steps, tight_stats = _collect(prefetch_steps=8, prefetch_max_mb=0.001, sleep_s=0.015)

    assert ref_stats["peak_ready_steps"] == 0
    assert int(deep_stats["peak_ready_steps"]) >= 2
    assert int(deep_stats["peak_ready_steps"]) <= 8
    assert int(tight_stats["peak_ready_steps"]) == 1

    for label, cand in (("deep_8", deep_steps), ("tight_cap", tight_steps)):
        assert len(cand) == len(ref_steps) == 16, label
        for a, b in zip(ref_steps, cand):
            assert a.spec.epoch_step == b.spec.epoch_step
            assert a.spec.ds_idx == b.spec.ds_idx
            assert a.spec.sample_seed == b.spec.sample_seed
            assert a.spec.consistency_seed == b.spec.consistency_seed
            assert a.spec.view_draw_seed == b.spec.view_draw_seed
            assert a.spec.post_step_sampler_state == b.spec.post_step_sampler_state
            assert a.sampled_view_indices == b.sampled_view_indices
            assert np.array_equal(a.prepared_points.pts1, b.prepared_points.pts1)
            assert np.array_equal(a.prepared_points.xyz1_norm, b.prepared_points.xyz1_norm)
            assert np.array_equal(a.prepared_points.rgb1_signed, b.prepared_points.rgb1_signed)
            assert np.array_equal(a.prepared_points.xyz2_norm, b.prepared_points.xyz2_norm)
            assert np.array_equal(a.prepared_points.rgb2_signed, b.prepared_points.rgb2_signed)
            for va, vb in zip(a.selected_views, b.selected_views):
                assert va.cam_index == vb.cam_index
                assert np.array_equal(va.rgb01, vb.rgb01)
                assert np.array_equal(va.depth_m, vb.depth_m)
                assert np.array_equal(va.object_mask, vb.object_mask)
                assert np.array_equal(va.valid_mask, vb.valid_mask)

    # Interrupt mid-epoch with prefetch_steps=8 after step 5 (discarding queued steps), then resume
    # from the snapshotted post-step sampler and RNG states -> resumed steps must match ref_steps[6:].
    with ObjectEpisodeDataset([recon_path]) as ds:
        with FastEpisodeLoader(ds, cache_mb=0, decode_workers=4) as ld:
            it_cut = iter_epoch_prepared_steps(
                ld,
                ep_start_step=0,
                iters=16,
                frame_sampler=FramePassSampler(len(ds), seed=2026),
                step_rng=np.random.default_rng(2026),
                phase=phase,
                pos_mean=mean_r,
                pos_std=std_r,
                max_points=256,
                color_aug=True,
                render_views_per_step=2,
                prefetch_steps=8,
                prefetch_max_mb=1024.0,
            )
            prefix = []
            try:
                for _ in range(6):
                    prefix.append(next(it_cut))
                    time.sleep(0.01)
            finally:
                it_cut.close()
            saved_sampler_state = prefix[-1].spec.post_step_sampler_state
            saved_rng_state = prefix[-1].spec.post_step_rng_state

            resumed_sampler = FramePassSampler(len(ds), seed=9999)
            resumed_sampler.load_state_dict(saved_sampler_state)
            resumed_rng = np.random.default_rng(9999)
            resumed_rng.bit_generator.state = saved_rng_state
            resumed = list(
                iter_epoch_prepared_steps(
                    ld,
                    ep_start_step=6,
                    iters=16,
                    frame_sampler=resumed_sampler,
                    step_rng=resumed_rng,
                    phase=phase,
                    pos_mean=mean_r,
                    pos_std=std_r,
                    max_points=256,
                    color_aug=True,
                    render_views_per_step=2,
                    prefetch_steps=8,
                    prefetch_max_mb=1024.0,
                )
            )
    assert len(resumed) == 10
    for a, b in zip(ref_steps[6:], resumed):
        assert a.spec.epoch_step == b.spec.epoch_step
        assert a.spec.ds_idx == b.spec.ds_idx
        assert a.spec.sample_seed == b.spec.sample_seed
        assert a.spec.view_draw_seed == b.spec.view_draw_seed
        assert a.sampled_view_indices == b.sampled_view_indices
        assert np.array_equal(a.prepared_points.pts1, b.prepared_points.pts1)
        assert np.array_equal(a.prepared_points.rgb1_signed, b.prepared_points.rgb1_signed)


def test_m2_prefetch_byte_cap_never_exceeded_when_batches_fit(tmp_path: Path) -> None:
    """Audit M2 reproduction: admit an incoming batch only if queue + incoming fits;
    allow a single oversized batch only when the queue is empty; draws identical across depths 0..32."""
    import time

    _, recon_path = _write_paired_episodes(tmp_path, n_frames=8)
    mean_r, std_r = compute_norm_params_from_paths([recon_path], n_sample=6, max_pts_per_frame=200, seed=0)
    phase = phase_schedule(20)

    def _run(prefetch_steps: int, prefetch_max_mb: float, sleep_s: float = 0.0):
        stats: dict[str, object] = {}
        out = []
        with ObjectEpisodeDataset([recon_path]) as ds:
            with FastEpisodeLoader(ds, cache_mb=0, decode_workers=4) as ld:
                for step in iter_epoch_prepared_steps(
                    ld,
                    ep_start_step=0,
                    iters=12,
                    frame_sampler=FramePassSampler(len(ds), seed=3141),
                    step_rng=np.random.default_rng(3141),
                    phase=phase,
                    pos_mean=mean_r,
                    pos_std=std_r,
                    max_points=256,
                    color_aug=False,
                    render_views_per_step=2,
                    prefetch_steps=prefetch_steps,
                    prefetch_max_mb=prefetch_max_mb,
                    prefetch_stats=stats,
                ):
                    out.append(step)
                    if sleep_s > 0.0:
                        time.sleep(sleep_s)
        return out, stats

    ref_steps, _ = _run(prefetch_steps=0, prefetch_max_mb=1024.0)
    step_sizes = [s.nbytes for s in ref_steps]
    max_step = max(step_sizes)
    min_step = min(step_sizes)
    assert min_step > 0

    # 1. Exact auditor M2 case: cap just above the largest single batch (every batch fits individually,
    #    no two batches fit together). Queue must NEVER exceed budget_bytes and peak_ready_steps == 1.
    cap_one_mb = (max_step + 1024) / (1024.0 * 1024.0)
    steps_one, stats_one = _run(prefetch_steps=8, prefetch_max_mb=cap_one_mb, sleep_s=0.02)
    assert int(stats_one["peak_ready_bytes"]) <= int(stats_one["budget_bytes"])
    assert int(stats_one["peak_ready_steps"]) == 1

    # 2. Two-batch cap: 2 batches fit, 3 do not -> peak_ready_bytes <= budget_bytes and peak_ready_steps == 2.
    cap_two_mb = (2 * max_step + 1024) / (1024.0 * 1024.0)
    steps_two, stats_two = _run(prefetch_steps=8, prefetch_max_mb=cap_two_mb, sleep_s=0.02)
    assert int(stats_two["peak_ready_bytes"]) <= int(stats_two["budget_bytes"])
    assert int(stats_two["peak_ready_steps"]) == 2

    # 3. Genuinely oversized single batch (cap < min_step): allowed only when queue is empty -> peak_ready_steps == 1.
    cap_tiny_mb = max(1, min_step // 2) / (1024.0 * 1024.0)
    steps_tiny, stats_tiny = _run(prefetch_steps=8, prefetch_max_mb=cap_tiny_mb, sleep_s=0.02)
    assert int(stats_tiny["peak_ready_steps"]) == 1
    assert int(stats_tiny["peak_ready_bytes"]) == max_step

    # 4. Identical draws and batches across depths 0, 1, 2, 8, 16, 32 (and all capped runs).
    candidates = [
        ("cap_one", steps_one),
        ("cap_two", steps_two),
        ("cap_tiny", steps_tiny),
    ]
    for depth in (1, 2, 8, 16, 32):
        c_steps, _ = _run(prefetch_steps=depth, prefetch_max_mb=1024.0)
        candidates.append((f"depth_{depth}", c_steps))

    for label, cand in candidates:
        assert len(cand) == len(ref_steps) == 12, label
        for a, b in zip(ref_steps, cand):
            assert a.spec.epoch_step == b.spec.epoch_step, label
            assert a.spec.ds_idx == b.spec.ds_idx, label
            assert a.spec.sample_seed == b.spec.sample_seed, label
            assert a.spec.view_draw_seed == b.spec.view_draw_seed, label
            assert a.spec.post_step_sampler_state == b.spec.post_step_sampler_state, label
            assert a.sampled_view_indices == b.sampled_view_indices, label
            assert np.array_equal(a.prepared_points.pts1, b.prepared_points.pts1), label
            assert np.array_equal(a.prepared_points.rgb1_signed, b.prepared_points.rgb1_signed), label


def test_geometry_only_prefetch_positive_depth_and_byte_cap(tmp_path: Path) -> None:
    """Audit r2 regression: geometry-only batches (no RGB) must work at positive prefetch depths
    both with byte cap disabled (0) and enabled, and honor the byte cap cleanly."""
    import time

    _, geo_path = _write_paired_episodes(tmp_path, n_frames=6, color_available=False)
    mean_g, std_g = compute_norm_params_from_paths([geo_path], n_sample=6, max_pts_per_frame=200, seed=0)
    phase = phase_schedule(20)

    def _run(prefetch_steps: int, prefetch_max_mb: float, sleep_s: float = 0.0):
        stats: dict[str, object] = {}
        out = []
        with ObjectEpisodeDataset([geo_path]) as ds:
            with FastEpisodeLoader(ds, cache_mb=0, decode_workers=4) as ld:
                for step in iter_epoch_prepared_steps(
                    ld,
                    ep_start_step=0,
                    iters=10,
                    frame_sampler=FramePassSampler(len(ds), seed=4242),
                    step_rng=np.random.default_rng(4242),
                    phase=phase,
                    pos_mean=mean_g,
                    pos_std=std_g,
                    max_points=256,
                    color_aug=False,
                    render_views_per_step=2,
                    prefetch_steps=prefetch_steps,
                    prefetch_max_mb=prefetch_max_mb,
                    prefetch_stats=stats,
                ):
                    out.append(step)
                    if sleep_s > 0.0:
                        time.sleep(sleep_s)
        return out, stats

    ref_steps, _ = _run(prefetch_steps=0, prefetch_max_mb=0.0)
    for step in ref_steps:
        assert step.frame_points.rgb_u8 is None
        assert step.prepared_points.geometry_only is True
        assert step.prepared_points.rgb1_signed is not None and np.all(step.prepared_points.rgb1_signed == 0.0)
        assert step.nbytes > 0
        for v in step.selected_views:
            assert v.rgb01 is None

    max_step = max(s.nbytes for s in ref_steps)
    cap_one_mb = (max_step + 1024) / (1024.0 * 1024.0)

    for depth, cap_mb, sleep_s in (
        (0, 1024.0, 0.0),
        (2, 0.0, 0.0),
        (2, 1024.0, 0.0),
        (8, 0.0, 0.0),
        (8, 1024.0, 0.01),
        (8, cap_one_mb, 0.02),
    ):
        cand, stats = _run(prefetch_steps=depth, prefetch_max_mb=cap_mb, sleep_s=sleep_s)
        if depth > 0 and cap_mb == cap_one_mb:
            assert int(stats["peak_ready_bytes"]) <= int(stats["budget_bytes"])
            assert int(stats["peak_ready_steps"]) == 1
        assert len(cand) == len(ref_steps) == 10
        for a, b in zip(ref_steps, cand):
            assert a.spec.ds_idx == b.spec.ds_idx
            assert a.spec.sample_seed == b.spec.sample_seed
            assert a.sampled_view_indices == b.sampled_view_indices
            assert np.array_equal(a.prepared_points.pts1, b.prepared_points.pts1)
            for va, vb in zip(a.selected_views, b.selected_views):
                assert va.rgb01 is None and vb.rgb01 is None
                assert np.array_equal(va.depth_m, vb.depth_m)
                assert np.array_equal(va.object_mask, vb.object_mask)
                assert np.array_equal(va.valid_mask, vb.valid_mask)
