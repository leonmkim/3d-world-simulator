"""Comprehensive unit and interface tests for Task 9 (object-only segments, rollout, predictions)."""

from __future__ import annotations

import inspect
import json
from pathlib import Path

import h5py
import numpy as np
import pytest
import torch
from torch import nn

from baseline.prediction import (
    MAX_GAUSSIAN_SCALE_M,
    MIN_GAUSSIAN_OPACITY,
    PREDICTION_FORMAT_VERSION,
    PredictionMetadata,
    STATUS_EMPTY_RETAINED,
    STATUS_INVALID_SCALE,
    STATUS_NONFINITE_LATENT,
    STATUS_NONFINITE_RAW,
    STATUS_OBSERVED_HISTORY,
    STATUS_VALID,
    filter_and_transform_gaussians,
    quat_wxyz_to_rotmat,
    read_prediction,
    rotate_sh1,
    rotmat_to_quat_wxyz,
    transform_gaussians_rigid,
    write_prediction,
)
from baseline.rollout import (
    CONTROL_PERSISTENCE,
    CONTROL_RECORDED,
    CONTROL_STATIONARY,
    CONTROL_TRUE_HISTORY,
    CheckpointScore,
    bind_workspace,
    load_frozen_dynamics,
    load_seed_controls_file,
    load_seed_latent_file,
    run_decoded_persistence,
    run_open_loop_rollout,
    run_true_history_from_file,
    run_true_history_rollout,
    select_final_stage_checkpoint,
    write_action_trace_tsv,
)
from baseline.segments import (
    POSE_KIND_DEFORM360,
    POSE_KIND_LAB,
    compute_action_norm_from_segments,
    deform360_actions,
    gripper_to_actions,
    lab_pad_actions,
    select_closed_segments,
    verify_segment_batches,
    write_segments_from_latents,
)
from deform360.data import SegmentDataset, with_stride
from deform360.model import BOUNDS, GRID, N_HISTORY, SIGMA, SpatialCoarse
from deform360.prepare import Y_UP_TO_Z_UP, gripper_actions, robot_actions

DEFORM360_PROCESSED = Path("/mnt/data2/magna/datasets/deform360/processed")
ROSTER_DIR = Path("/mnt/data0/magna/belt_perception/belt_perception/data/rosters")


def _make_synthetic_deform360_gripper(
    num_frames: int,
    *,
    num_arms: int = 2,
    closed_slice: slice = slice(10, 60),
    seed: int = 0,
) -> np.ndarray:
    """Create valid (T, A, 5, 3) Deform360 gripper poses with clear open/closed levels."""
    rng = np.random.default_rng(seed)
    g = np.zeros((num_frames, num_arms, 5, 3), dtype=np.float32)
    t = np.linspace(0.0, 1.0, num_frames, dtype=np.float32)
    for arm in range(num_arms):
        g[:, arm, 0, 0] = 0.10 + 0.15 * t + 0.05 * arm
        g[:, arm, 0, 1] = 0.08 + 0.02 * np.sin(6.0 * t)
        g[:, arm, 0, 2] = 0.15 - 0.10 * t + 0.04 * arm
        for i in range(num_frames):
            ang = 0.25 * t[i] + 0.3 * arm
            c, s = float(np.cos(ang)), float(np.sin(ang))
            g[i, arm, 1:4] = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
        g[:, arm, 4, 0] = 0.075 + rng.uniform(-0.001, 0.001, size=num_frames).astype(np.float32)
        g[closed_slice, arm, 4, 0] = (
            0.012 + rng.uniform(-0.0005, 0.0005, size=len(range(*closed_slice.indices(num_frames)))).astype(np.float32)
        )
    return g


def _write_synthetic_latent_file(
    path: Path,
    *,
    raw_frame: np.ndarray,
    gripper: np.ndarray,
    role: str = "development_train",
    pose_kind: str = POSE_KIND_DEFORM360,
    uuid: str = "001-rope/episode_3",
    case_id: str = "",
    full_gripper: np.ndarray | None = None,
    num_variants: int = 1,
    seed: int = 0,
) -> Path:
    rng = np.random.default_rng(seed)
    T = len(raw_frame)
    z = rng.standard_normal((T, num_variants, 8, GRID, GRID, GRID)).astype(np.float16)
    occ = np.zeros((T, GRID, GRID, GRID), dtype=np.uint8)
    occ[:, 14:18, 14:18, 14:18] = 1
    with h5py.File(path, "w") as f:
        f.create_dataset("z", data=z, dtype=np.float16)
        f.create_dataset("obj_occ", data=occ, dtype=np.uint8)
        f.create_dataset("raw_frame", data=np.asarray(raw_frame, dtype=np.int64), dtype=np.int64)
        f.create_dataset("gripper", data=np.asarray(gripper, dtype=np.float32), dtype=np.float32)
        if full_gripper is not None:
            f.create_dataset("full_gripper", data=np.asarray(full_gripper, dtype=np.float32), dtype=np.float32)
        f.attrs["role"] = role
        f.attrs["pose_kind"] = pose_kind
        f.attrs["uuid"] = uuid
        f.attrs["case_id"] = case_id
    return path


class _DeterministicTrackingDynamics(nn.Module):
    """Lightweight deterministic module with the exact SpatialCoarse forward signature.

    Outputs a sensitive linear combination of all five history latents, the anchor, and
    the target action so causal perturbation tests detect any change immediately.
    """

    def __init__(self):
        super().__init__()
        self.register_buffer("action_mean", torch.zeros(23))
        self.register_buffer("action_std", torch.ones(23))
        self.dummy = nn.Parameter(torch.zeros(1))
        self.calls: list[dict] = []

    def set_action_norm(self, mean, std):
        self.action_mean.copy_(torch.as_tensor(mean, device=self.action_mean.device))
        self.action_std.copy_(torch.as_tensor(std, device=self.action_std.device))

    def forward(self, z_seq, actions, noise_std, anchor, anchor_action):
        self.calls.append(
            {
                "actions": actions.detach().cpu().numpy().copy(),
                "noise_std": noise_std.detach().cpu().numpy().copy(),
                "anchor_action": anchor_action.detach().cpu().numpy().copy(),
            }
        )
        # Weight each of the 5 history slots distinctly, plus anchor and target action.
        weights = torch.tensor([0.11, 0.17, 0.23, 0.29, 0.37], device=z_seq.device, dtype=z_seq.dtype)
        hist_mix = (z_seq[:, :5] * weights[None, :, None, None, None, None]).sum(dim=1)
        target_act = actions[:, 5].sum(dim=-1, keepdim=True)[:, :, None, None, None] * 0.05
        return hist_mix + 0.13 * anchor[:, 0] + target_act


# ---------------------------------------------------------------------------
# 1. Gripper action conversions
# ---------------------------------------------------------------------------


def test_deform360_single_and_two_arm_match_upstream_and_identity_offset():
    # Identity rotation at origin -> contact = (0, 0, 0.17) m after Y_UP_TO_Z_UP rotation.
    g_id = np.zeros((1, 1, 5, 3), dtype=np.float32)
    g_id[0, 0, 1:4] = np.eye(3, dtype=np.float32)
    g_id[0, 0, 4, 0] = 0.025
    act_id = deform360_actions(g_id)
    assert act_id.shape == (1, 22)
    np.testing.assert_allclose(act_id[0, 0:3], [0.0, 0.0, 0.17], atol=1e-6)
    np.testing.assert_allclose(act_id[0, 3:9], Y_UP_TO_Z_UP[:2].reshape(6), atol=1e-6)
    np.testing.assert_allclose(act_id[0, 9], 0.025, atol=1e-6)
    np.testing.assert_allclose(act_id[0, 10:20], 0.0, atol=1e-6)
    np.testing.assert_allclose(act_id[0, 20:22], [1.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(act_id, gripper_actions(g_id), atol=1e-7)

    # Single-arm and two-arm random poses match deform360.prepare.gripper_actions exactly.
    for n_arms in (1, 2):
        g = _make_synthetic_deform360_gripper(25, num_arms=n_arms, seed=10 + n_arms)
        ours = gripper_to_actions(g, pose_kind=POSE_KIND_DEFORM360)
        ref = gripper_actions(g)
        np.testing.assert_allclose(ours, ref, atol=1e-7)
        assert ours.dtype == np.float32
        assert ours.shape == (25, 22)
        if n_arms == 1:
            np.testing.assert_allclose(ours[:, 10:20], 0.0)
            np.testing.assert_allclose(ours[:, 20:22], np.tile([1.0, 0.0], (25, 1)))
        else:
            np.testing.assert_allclose(ours[:, 20:22], np.ones((25, 2), dtype=np.float32))


def test_lab_pad_actions_no_deform360_offset_and_transforms_once():
    g = np.zeros((3, 2, 5, 3), dtype=np.float32)
    g[:, 0, 0] = [0.20, -0.10, 0.05]
    g[:, 0, 1:4] = np.eye(3, dtype=np.float32)
    g[:, 0, 4, 0] = 0.042
    g[:, 1, 0] = [-0.15, 0.25, 0.12]
    g[:, 1, 1:4] = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]], dtype=np.float32)
    g[:, 1, 4, 0] = 0.0

    # Identity transform: position must NOT receive any 17 cm offset or Y-up rotation.
    act_id = lab_pad_actions(g)
    np.testing.assert_allclose(act_id[0, 0:3], [0.20, -0.10, 0.05], atol=1e-6)
    np.testing.assert_allclose(act_id[0, 3:9], [1, 0, 0, 0, 1, 0], atol=1e-6)
    np.testing.assert_allclose(act_id[0, 9], 0.042, atol=1e-6)
    np.testing.assert_allclose(act_id[0, 10:13], [-0.15, 0.25, 0.12], atol=1e-6)
    np.testing.assert_allclose(act_id[0, 13:19], [0, -1, 0, 1, 0, 0], atol=1e-6)
    np.testing.assert_allclose(act_id[0, 19], 0.0, atol=1e-6)
    np.testing.assert_allclose(act_id[0, 20:22], [1.0, 1.0], atol=1e-6)

    # Non-identity rigid transform applied once.
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    T[:3, 3] = [0.5, -0.2, 0.1]
    act_t = lab_pad_actions(g, model_T_world=T)
    expected_p0 = T[:3, :3] @ np.array([0.20, -0.10, 0.05]) + T[:3, 3]
    np.testing.assert_allclose(act_t[0, 0:3], expected_p0, atol=1e-6)
    np.testing.assert_allclose(act_t[0, 3:9], T[:3, :3][:2].reshape(6), atol=1e-6)

    # Negative opening must fail closed.
    g_neg = g.copy()
    g_neg[0, 1, 4, 0] = -0.0054
    with pytest.raises(ValueError, match="non-negative"):
        lab_pad_actions(g_neg)


# ---------------------------------------------------------------------------
# 2. Segmentation, SegmentDataset compatibility, and batch / role guards
# ---------------------------------------------------------------------------


def test_40_state_segment_yields_30_starts_and_23_action_cols_and_ref_le_history(tmp_path: Path):
    # Full recording length 90, closed on [10, 70); after 7-frame erosion -> [13, 67).
    # Admitted prefix is 40 states [15, 55), all strictly inside the eroded full run!
    full_g = _make_synthetic_deform360_gripper(90, num_arms=2, closed_slice=slice(10, 70), seed=1)
    raw_frame = np.arange(15, 55, dtype=np.int64)  # 40 admitted states
    lat_path = _write_synthetic_latent_file(
        tmp_path / "latents" / "ep0.h5" if False else tmp_path / "ep0.h5",
        raw_frame=raw_frame,
        gripper=full_g[raw_frame],
        full_gripper=full_g,
        role="development_train",
    )

    seg_dir = tmp_path / "segments"
    summary = write_segments_from_latents([lat_path], seg_dir)
    assert summary["segments"] == 1
    assert summary["frames"] == 40
    assert summary["starts"] == 30
    assert summary["strict_frames"] == 40
    assert summary["strict_starts"] == 30

    seg_file = seg_dir / "segment_00000.h5"
    with h5py.File(seg_file, "r") as f:
        assert f["action"].shape == (40, 22)
        assert f["action"].dtype == np.float32
        assert f["z"].shape == (40, 1, 8, GRID, GRID, GRID)
        assert f["z"].dtype == np.float16
        assert f["obj_occ"].shape == (40, GRID, GRID, GRID)
        assert f["obj_occ"].dtype == np.uint8
        assert str(f.attrs["uuid"]) == "001-rope/episode_3"

    mean, std = compute_action_norm_from_segments(seg_dir, seq_len=11)
    assert mean.shape == (23,) and std.shape == (23,)
    assert mean[-1] == 0.0 and std[-1] == 1.0  # stride unnormalized
    assert np.all(std >= 0.02)  # near-constant cols get std 1.0

    # SegmentDataset returns 23-col actions (with stride) and 30 eleven-state starts.
    val_ds = SegmentDataset(seg_dir, seq_len=11, action_mean=mean, action_std=std, train=False)
    assert len(val_ds) == 30
    sample = val_ds[0]
    assert sample["z_seq"].shape == (11, 8, GRID, GRID, GRID)
    assert sample["actions"].shape == (11, 23)
    assert sample["anchor"].shape == (1, 8, GRID, GRID, GRID)
    assert sample["anchor_action"].shape == (1, 23)
    # Stride column is 1 in validation (unnormalized -> exact 1.0).
    np.testing.assert_allclose(sample["actions"][:, 22].numpy(), 1.0, atol=1e-6)
    np.testing.assert_allclose(sample["anchor_action"][:, 22].numpy(), 1.0, atol=1e-6)

    # Close cached handles in SegmentDataset before opening the segment file read-write.
    for h in val_ds.handles.values():
        h.close()
    val_ds.handles.clear()

    # Verify SegmentDataset training reference never exceeds the last history frame (s + 4*d).
    # We encode unique frame markers in channel 0 of z so we can identify drawn frames directly!
    with h5py.File(seg_file, "r+") as f:
        z_marked = np.zeros((40, 1, 8, GRID, GRID, GRID), dtype=np.float16)
        for t_idx in range(40):
            z_marked[t_idx, 0, 0] = float(t_idx)
        f["z"][:] = z_marked
    train_ds = SegmentDataset(seg_dir, seq_len=11, action_mean=mean, action_std=std, train=True)
    for idx in range(len(train_ds)):
        item = train_ds[idx]
        seq_frames = [int(round(float(item["z_seq"][k, 0, 0, 0, 0]))) for k in range(11)]
        anchor_frame = int(round(float(item["anchor"][0, 0, 0, 0, 0])))
        last_hist_frame = seq_frames[4]
        assert anchor_frame <= last_hist_frame, f"anchor {anchor_frame} > last history {last_hist_frame}"
        stride_drawn = seq_frames[1] - seq_frames[0]
        assert 1 <= stride_drawn <= 3  # floor((40-1)/10) == 3
        assert int(round(float(item["actions"][0, 22]))) == stride_drawn

    # Complete-batch verification: 30 starts passes batch_size=8, fails batch_size=32.
    info = verify_segment_batches(seg_dir, seg_dir, seq_len=11, batch_size=8)
    assert info["train_starts"] == 30 and info["val_starts"] == 30
    with pytest.raises(ValueError, match="fewer than batch_size=32"):
        verify_segment_batches(seg_dir, seq_len=11, batch_size=32)


def test_missing_full_gripper_for_deform360_fails_closed():
    g = _make_synthetic_deform360_gripper(40, num_arms=1, closed_slice=slice(0, 40))
    raw = np.arange(50, 90, dtype=np.int64)
    with pytest.raises(ValueError, match="full_gripper"):
        select_closed_segments(raw, pose_kind=POSE_KIND_DEFORM360, full_gripper=None, admitted_gripper=g)


def test_lab_sustained_grasp_fallback_reports_strict_zero_and_effective_run():
    g = np.zeros((45, 2, 5, 3), dtype=np.float32)
    g[:, :, 1:4] = np.eye(3, dtype=np.float32)
    g[:, :, 4, 0] = 0.01  # constant sustained grasp -> opening_levels returns None
    raw = np.arange(100, 145, dtype=np.int64)
    res = select_closed_segments(raw, pose_kind=POSE_KIND_LAB, admitted_gripper=g)
    assert not res.opening_detector_defined
    assert res.strict_frames == 0
    assert res.effective_frames == 45
    assert res.effective_starts == 35
    assert res.exception_applied == "lab_sustained_grasp_fallback"


def test_role_guards_reject_development_reference_before_array_reads(tmp_path: Path):
    # Create an HDF5 file with role="development_reference" and NO array datasets at all!
    # If the guard runs before array reads, it must raise a role ValueError rather than KeyError.
    bad_lat = tmp_path / "dev_ref_no_arrays.h5"
    with h5py.File(bad_lat, "w") as f:
        f.attrs["role"] = "development_reference"
        f.attrs["pose_kind"] = POSE_KIND_DEFORM360
        f.attrs["uuid"] = "001-rope/episode_1"

    with pytest.raises(ValueError, match="development_reference"):
        write_segments_from_latents([bad_lat], tmp_path / "out_seg")

    seg_dir_bad = tmp_path / "bad_segs"
    seg_dir_bad.mkdir()
    bad_seg = seg_dir_bad / "segment_00000.h5"
    with h5py.File(bad_seg, "w") as f:
        f.attrs["role"] = "development_reference"
    with pytest.raises(ValueError, match="development_reference"):
        compute_action_norm_from_segments(seg_dir_bad)
    with pytest.raises(ValueError, match="development_reference"):
        verify_segment_batches(seg_dir_bad)

    with pytest.raises(ValueError, match="development_reference"):
        load_seed_latent_file(bad_lat)

    bad_ep = tmp_path / "dev_ref_ep.h5"
    with h5py.File(bad_ep, "w") as f:
        f.attrs["role"] = "development_reference"
    with pytest.raises(ValueError, match="development_reference"):
        load_seed_controls_file(bad_ep)

    # --true-history must refuse evaluation_fit and any non-empty case_id before array reads.
    eval_lat = tmp_path / "eval_fit_no_arrays.h5"
    with h5py.File(eval_lat, "w") as f:
        f.attrs["role"] = "evaluation_fit"
        f.attrs["case_id"] = "c20-03"
    stub_model = _DeterministicTrackingDynamics()
    with pytest.raises(ValueError, match="evaluation_fit"):
        run_true_history_from_file(
            eval_lat,
            model=stub_model,
            action_mean=np.zeros(23, np.float32),
            action_std=np.ones(23, np.float32),
        )

    eval_disguised = tmp_path / "disguised_case_id.h5"
    with h5py.File(eval_disguised, "w") as f:
        f.attrs["role"] = "development_reference"
        f.attrs["case_id"] = "c20-03"
    with pytest.raises(ValueError, match="case_id"):
        run_true_history_from_file(
            eval_disguised,
            model=stub_model,
            action_mean=np.zeros(23, np.float32),
            action_std=np.ones(23, np.float32),
        )


# ---------------------------------------------------------------------------
# 3. Real Deform360 action-metadata verification (6 rope train + 25 eval cases)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    not (DEFORM360_PROCESSED.is_dir() and ROSTER_DIR.is_dir()),
    reason="Local Deform360 processed dataset or rosters not available.",
)
def test_real_deform360_six_rope_train_and_25_evaluation_cases_from_action_metadata():
    # 1) Six rope training recordings: episodes 3, 4, 5, 7, 8, 9 -> 764 closed states, 674 starts.
    rope_frames = 0
    rope_starts = 0
    for ep in (3, 4, 5, 7, 8, 9):
        full_g = robot_actions(DEFORM360_PROCESSED, f"001-rope/episode_{ep}")
        raw_all = np.arange(len(full_g), dtype=np.int64)
        res = select_closed_segments(raw_all, pose_kind=POSE_KIND_DEFORM360, full_gripper=full_g)
        assert res.exception_applied is None
        rope_frames += res.strict_frames
        rope_starts += res.strict_starts
    assert rope_frames == 764
    assert rope_starts == 674

    # 2) All 25 evaluation prefixes from prescribed robot.npy actions only (zero object reads).
    twenty = json.loads((ROSTER_DIR / "deform360_twenty.json").read_text())["deform360_twenty_entries"]
    adv5 = json.loads((ROSTER_DIR / "deform360_adversarial_five.json").read_text())["deform360_adv5_entries"]
    entries = twenty + adv5
    assert len(entries) == 25

    strict_cases = 0
    strict_frames = 0
    effective_frames = 0
    by_case = {}
    for entry in entries:
        sc = entry["scope"]
        case_id = sc["case_id"]
        uuid = sc["episode_path"].removeprefix("processed/")
        s, b = int(sc["window_start"]), int(sc["window_boundary"])
        full_g = robot_actions(DEFORM360_PROCESSED, uuid)
        raw_fit = np.arange(s, b, dtype=np.int64)
        res = select_closed_segments(
            raw_fit, pose_kind=POSE_KIND_DEFORM360, full_gripper=full_g, case_id=case_id
        )
        by_case[case_id] = res
        if res.strict_frames > 0:
            strict_cases += 1
        strict_frames += res.strict_frames
        effective_frames += res.effective_frames

    assert strict_cases == 23
    assert strict_frames == 2067
    assert effective_frames == 2128

    # c20-05 survives full-timeline erosion with a 31-state qualifying run.
    c20_05 = by_case["c20-05"]
    assert c20_05.exception_applied is None
    assert len(c20_05.strict_segments) == 1
    assert c20_05.strict_segments[0].length == 31

    # c20-20 exception: 26-state eroded run [263, 289) -> 16 eleven-state starts.
    c20_20 = by_case["c20-20"]
    assert c20_20.strict_frames == 0
    assert c20_20.exception_applied == "c20-20_short_eroded_run"
    assert len(c20_20.effective_segments) == 1
    assert (c20_20.effective_segments[0].raw_start, c20_20.effective_segments[0].raw_stop) == (263, 289)
    assert c20_20.effective_frames == 26
    assert c20_20.effective_starts == 16

    # c20-07 exception: 35 contiguous fitting states [98, 133).
    c20_07 = by_case["c20-07"]
    assert c20_07.strict_frames == 0
    assert not c20_07.opening_detector_defined
    assert c20_07.exception_applied == "c20-07_sub_min_gap_contiguous_fit"
    assert len(c20_07.effective_segments) == 1
    assert (c20_07.effective_segments[0].raw_start, c20_07.effective_segments[0].raw_stop) == (98, 133)
    assert c20_07.effective_frames == 35


# ---------------------------------------------------------------------------
# 4. SpatialCoarse heatmaps, opening modulation, workspace binding, checkpoint selector
# ---------------------------------------------------------------------------


def test_spatial_action_four_heatmaps_opening_modulation_and_lab_workspace_binding():
    model = SpatialCoarse(width=16).eval()
    lo = np.array(BOUNDS[0], dtype=np.float32)
    hi = np.array(BOUNDS[1], dtype=np.float32)
    vs = (hi - lo) / GRID

    # Place arm 0 at exact cell center (x=10, y=15, z=20) with opening 0.05 m (0.5x of 0.1),
    # and arm 1 at exact cell center (x=22, y=7, z=11) with opening 0.08 m (0.8x of 0.1).
    act = np.zeros((1, 23), dtype=np.float32)
    p0 = lo + (np.array([10, 15, 20], dtype=np.float32) + 0.5) * vs
    p1 = lo + (np.array([22, 7, 11], dtype=np.float32) + 0.5) * vs
    act[0, 0:3] = p0
    act[0, 9] = 0.05
    act[0, 10:13] = p1
    act[0, 19] = 0.08
    act[0, 20:22] = [1.0, 1.0]
    act[0, 22] = 1.0

    # Verify with nontrivial normalization so de-normalization is exercised.
    amean = np.linspace(-0.02, 0.02, 23, dtype=np.float32)
    astd = np.linspace(0.5, 1.5, 23, dtype=np.float32)
    amean[22], astd[22] = 0.0, 1.0
    model.set_action_norm(amean, astd)
    norm_act = torch.from_numpy((act - amean) / astd)

    maps = model.spatial_action(norm_act)[0].numpy()  # (4, Z, Y, X)
    assert maps.shape == (4, GRID, GRID, GRID)
    # Channel 0: arm 0 heatmap peaks at (z=20, y=15, x=10) with value 1.0.
    assert np.isclose(maps[0, 20, 15, 10], 1.0, atol=1e-5)
    # Neighbor 1 voxel away has exp(-1 / (2 * SIGMA^2)).
    assert np.isclose(maps[0, 20, 15, 11], np.exp(-1.0 / (2.0 * SIGMA**2)), atol=1e-5)
    # Channel 1: arm 0 opening-modulated heatmap = heat * (0.05 / 0.1) = 0.5 * heat.
    np.testing.assert_allclose(maps[1], maps[0] * 0.5, atol=1e-6)
    # Channel 2 & 3: arm 1 peaks at (z=11, y=7, x=22) with opening modulation 0.8.
    assert np.isclose(maps[2, 11, 7, 22], 1.0, atol=1e-5)
    np.testing.assert_allclose(maps[3], maps[2] * 0.8, atol=1e-6)

    # Absent arm 1 -> channels 2 and 3 are identically zero.
    act_1arm = act.copy()
    act_1arm[0, 21] = 0.0
    maps_1arm = model.spatial_action(torch.from_numpy((act_1arm - amean) / astd))[0].numpy()
    np.testing.assert_allclose(maps_1arm[2:], 0.0, atol=1e-7)

    # Custom lab workspace binding shifts heatmap peak cleanly.
    lab_lo = np.array([-0.40, -0.30, 0.00], dtype=np.float32)
    lab_hi = np.array([0.40, 0.50, 0.48], dtype=np.float32)
    bind_workspace(model, lab_lo, lab_hi)
    lab_vs = (lab_hi - lab_lo) / GRID
    act_lab = np.zeros((1, 23), dtype=np.float32)
    act_lab[0, 0:3] = lab_lo + (np.array([5, 25, 12], dtype=np.float32) + 0.5) * lab_vs
    act_lab[0, 9] = 0.03
    act_lab[0, 20] = 1.0
    act_lab[0, 22] = 1.0
    maps_lab = model.spatial_action(torch.from_numpy((act_lab - amean) / astd))[0].numpy()
    assert np.isclose(maps_lab[0, 12, 25, 5], 1.0, atol=1e-5)
    assert np.isclose(maps_lab[1, 12, 25, 5], 0.3, atol=1e-5)


def test_final_stage_checkpoint_selector_rules():
    candidates = [
        CheckpointScore(path="checkpoints/best.pth", epoch=120, eval_horizon=6, val_loss=0.001, val_batches=20),
        CheckpointScore(path="checkpoints/latest.pth", epoch=239, eval_horizon=6, val_loss=0.002, val_batches=20),
        CheckpointScore(path="checkpoints/model_19.pth", epoch=19, eval_horizon=2, val_loss=0.005, val_batches=20),
        CheckpointScore(path="checkpoints/model_79.pth", epoch=79, eval_horizon=6, val_loss=0.006, val_batches=20),
        CheckpointScore(path="checkpoints/model_99.pth", epoch=99, eval_horizon=4, val_loss=0.007, val_batches=20),
        CheckpointScore(path="checkpoints/model_109.pth", epoch=109, eval_horizon=6, val_loss=0.004, val_batches=0),
        CheckpointScore(path="checkpoints/model_119.pth", epoch=119, eval_horizon=6, val_loss=0.025, val_batches=20),
        CheckpointScore(path="checkpoints/model_159.pth", epoch=159, eval_horizon=6, val_loss=0.021, val_batches=20),
        CheckpointScore(path="checkpoints/model_199.pth", epoch=199, eval_horizon=6, val_loss=0.021, val_batches=20),
    ]
    res = select_final_stage_checkpoint(candidates)
    # Low early-stage / rolling / empty-batch losses cannot defeat final-stage horizon-6 scores;
    # tie at 0.021 between epoch 159 and 199 breaks by earliest epoch (159).
    assert res.selected.path == "checkpoints/model_159.pth"
    assert res.selected.epoch == 159
    assert res.final_stage_start_epoch == 80
    assert res.required_horizon == 6
    assert len(res.eligible) == 3

    # Mixed validation populations must fail closed.
    mixed = [
        CheckpointScore(path="model_119.pth", epoch=119, eval_horizon=6, val_loss=0.02, val_batches=10, val_population_id="val_a"),
        CheckpointScore(path="model_129.pth", epoch=129, eval_horizon=6, val_loss=0.01, val_batches=10, val_population_id="val_b"),
    ]
    with pytest.raises(ValueError, match="different validation populations"):
        select_final_stage_checkpoint(mixed)


# ---------------------------------------------------------------------------
# 5. Rollout causality, perturbation tests, stationary control, and persistence
# ---------------------------------------------------------------------------


def test_normal_rollout_signature_has_no_reference_and_isolates_future_observations():
    sig = inspect.signature(run_open_loop_rollout)
    for forbidden in ("reference", "ref_path", "reference_path", "reference_latents", "development_reference"):
        assert forbidden not in sig.parameters

    rng = np.random.default_rng(7)
    s = 69
    U = 15  # 5 observed [69..73] + 10 predicted [74..83]
    ctrl_idx = np.arange(s, s + U, dtype=np.int64)
    grip = _make_synthetic_deform360_gripper(U, num_arms=2, closed_slice=slice(0, 10), seed=3)
    # Deliberately open gripper at frames 79..83 to confirm rollout never skips open targets.
    grip[10:, :, 4, 0] = 0.08
    ref_latents_a = rng.standard_normal((U, 8, GRID, GRID, GRID)).astype(np.float32)
    ref_latents_b = ref_latents_a.copy()
    ref_latents_b[5:] += 99.0  # Massive perturbation to later observations in separate reference.

    amean = np.zeros(23, dtype=np.float32)
    astd = np.ones(23, dtype=np.float32)
    model_a = _DeterministicTrackingDynamics()
    model_b = _DeterministicTrackingDynamics()

    res_a = run_open_loop_rollout(
        seed_latents=ref_latents_a[:5],
        seed_frame_indices=ctrl_idx[:5],
        controller_frame_indices=ctrl_idx,
        controller_gripper=grip,
        pose_kind=POSE_KIND_DEFORM360,
        model=model_a,
        action_mean=amean,
        action_std=astd,
        control_rule=CONTROL_RECORDED,
        device="cpu",
    )
    res_b = run_open_loop_rollout(
        seed_latents=ref_latents_b[:5],
        seed_frame_indices=ctrl_idx[:5],
        controller_frame_indices=ctrl_idx,
        controller_gripper=grip,
        pose_kind=POSE_KIND_DEFORM360,
        model=model_b,
        action_mean=amean,
        action_std=astd,
        control_rule=CONTROL_RECORDED,
        device="cpu",
    )

    assert len(res_a.trace) == 10
    assert res_a.trace[0].target_frame == s + 5  # predicts s+5 first
    assert res_a.trace[-1].target_frame == s + 14  # never skips open-gripper frames
    assert all(row.anchor_frame == s for row in res_a.trace)
    assert all(row.stride == 1 for row in res_a.trace)
    assert all(row.read_observation_frames == () for row in res_a.trace)
    assert res_a.statuses[:5] == (STATUS_OBSERVED_HISTORY,) * 5
    assert res_a.statuses[5:] == (STATUS_VALID,) * 10
    np.testing.assert_array_equal(res_a.latents, res_b.latents)

    # Verify noise vector passed to SpatialCoarse: [0.02]*5 + [1.0] on every step.
    for call in model_a.calls:
        np.testing.assert_allclose(call["noise_std"][0], [0.02, 0.02, 0.02, 0.02, 0.02, 1.0], atol=1e-6)
        np.testing.assert_allclose(call["actions"][0, :, 22], 1.0, atol=1e-6)
        np.testing.assert_allclose(call["anchor_action"][0, 0, 22], 1.0, atol=1e-6)

    # Perturbing target control at frame s+6 leaves s+5 identical and changes s+6.
    grip_pert = grip.copy()
    grip_pert[6, 0, 0, 0] += 0.15
    res_pert = run_open_loop_rollout(
        seed_latents=ref_latents_a[:5],
        seed_frame_indices=ctrl_idx[:5],
        controller_frame_indices=ctrl_idx,
        controller_gripper=grip_pert,
        pose_kind=POSE_KIND_DEFORM360,
        model=_DeterministicTrackingDynamics(),
        action_mean=amean,
        action_std=astd,
        control_rule=CONTROL_RECORDED,
        device="cpu",
    )
    np.testing.assert_allclose(res_pert.latents[5], res_a.latents[5], atol=1e-7)
    assert not np.allclose(res_pert.latents[6], res_a.latents[6])

    # Stationary control holds both pose and opening at s+4 after identical observed history.
    res_stat = run_open_loop_rollout(
        seed_latents=ref_latents_a[:5],
        seed_frame_indices=ctrl_idx[:5],
        controller_frame_indices=ctrl_idx,
        controller_gripper=grip,
        pose_kind=POSE_KIND_DEFORM360,
        model=_DeterministicTrackingDynamics(),
        action_mean=amean,
        action_std=astd,
        control_rule=CONTROL_STATIONARY,
        device="cpu",
    )
    expected_s4 = gripper_to_actions(grip[4:5], pose_kind=POSE_KIND_DEFORM360)[0]
    for row in res_stat.trace:
        assert row.action_source_frame == s + 4
        np.testing.assert_allclose(row.action_raw_22, expected_s4, atol=1e-6)
    assert not np.allclose(res_stat.latents[5:], res_a.latents[5:])

    # Four-frame seed or 5-frame-only controller must fail before rollout.
    with pytest.raises(ValueError, match="exactly 5"):
        run_open_loop_rollout(
            seed_latents=ref_latents_a[:4],
            seed_frame_indices=ctrl_idx[:4],
            controller_frame_indices=ctrl_idx,
            controller_gripper=grip,
            pose_kind=POSE_KIND_DEFORM360,
            model=_DeterministicTrackingDynamics(),
            action_mean=amean,
            action_std=astd,
        )
    with pytest.raises(ValueError, match="length >= 6"):
        run_open_loop_rollout(
            seed_latents=ref_latents_a[:5],
            seed_frame_indices=ctrl_idx[:5],
            controller_frame_indices=ctrl_idx[:5],
            controller_gripper=grip[:5],
            pose_kind=POSE_KIND_DEFORM360,
            model=_DeterministicTrackingDynamics(),
            action_mean=amean,
            action_std=astd,
        )


def test_true_history_diagnostic_causal_read_timing_and_perturbation():
    rng = np.random.default_rng(11)
    s = 40
    U = 12  # [40..51]; targets [45..51]
    ref_idx = np.arange(s, s + U, dtype=np.int64)
    grip = _make_synthetic_deform360_gripper(U, num_arms=1, closed_slice=slice(0, U), seed=4)
    z_base = rng.standard_normal((U, 8, GRID, GRID, GRID)).astype(np.float32)

    # Perturb observation t+1 = frame 46 (local index 6).
    # It must NOT be read before target 47 (t+2), predictions through 46 must stay identical,
    # and prediction 47 must change!
    z_pert = z_base.copy()
    z_pert[6] += 5.0

    reads_base: list[int] = []
    reads_pert: list[int] = []

    res_base = run_true_history_rollout(
        reference_frame_indices=ref_idx,
        read_reference_latent=lambda pos: (reads_base.append(int(ref_idx[pos])), z_base[pos])[1],
        controller_gripper=grip,
        pose_kind=POSE_KIND_DEFORM360,
        model=_DeterministicTrackingDynamics(),
        action_mean=np.zeros(23, np.float32),
        action_std=np.ones(23, np.float32),
        role="development_reference",
        device="cpu",
    )
    res_pert = run_true_history_rollout(
        reference_frame_indices=ref_idx,
        read_reference_latent=lambda pos: (reads_pert.append(int(ref_idx[pos])), z_pert[pos])[1],
        controller_gripper=grip,
        pose_kind=POSE_KIND_DEFORM360,
        model=_DeterministicTrackingDynamics(),
        action_mean=np.zeros(23, np.float32),
        action_std=np.ones(23, np.float32),
        role="development_reference",
        device="cpu",
    )

    assert res_base.control_rule == CONTROL_TRUE_HISTORY
    # Trace verification: target 45 reads nothing new (uses 40..44); target 46 reads 45;
    # target 47 first reads 46 (observation t+1)!
    by_target = {row.target_frame: row for row in res_base.trace}
    assert by_target[45].history_frames == (40, 41, 42, 43, 44)
    assert by_target[45].read_observation_frames == ()
    assert by_target[46].history_frames == (41, 42, 43, 44, 45)
    assert by_target[46].read_observation_frames == (45,)
    assert by_target[47].history_frames == (42, 43, 44, 45, 46)
    assert by_target[47].read_observation_frames == (46,)
    # Final target frame 51 is NEVER read as an observation.
    assert 51 not in reads_base
    assert reads_base == reads_pert

    # Predictions through t+1 (frames 45 and 46) are bit-for-bit identical; t+2 (frame 47) changes!
    np.testing.assert_array_equal(res_base.latents[5], res_pert.latents[5])
    np.testing.assert_array_equal(res_base.latents[6], res_pert.latents[6])
    assert not np.allclose(res_base.latents[7], res_pert.latents[7])


def test_decoded_persistence_holds_s_plus_4_across_all_predicted_endpoints():
    rng = np.random.default_rng(19)
    z_seed = rng.standard_normal((5, 8, GRID, GRID, GRID)).astype(np.float32)
    ctrl_idx = np.arange(10, 20, dtype=np.int64)

    def _stub_decode(z_t: torch.Tensor):
        v = float(z_t.mean().item())
        return {
            "xyz": np.array([[0.1 + 0.01 * v, -0.1, 0.05]], dtype=np.float32),
            "scale": np.array([[0.005, 0.008, 0.012]], dtype=np.float32),
            "quaternion_wxyz": np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32),
            "opacity": np.array([0.9], dtype=np.float32),
            "rgb": np.array([[0.0, 0.5, 1.0]], dtype=np.float32),
        }

    res = run_decoded_persistence(
        seed_latents=z_seed,
        seed_frame_indices=ctrl_idx[:5],
        controller_frame_indices=ctrl_idx,
        decode_fn=_stub_decode,
        pose_kind=POSE_KIND_DEFORM360,
    )
    assert res.control_rule == CONTROL_PERSISTENCE
    assert res.frames is not None and len(res.frames) == 10
    assert [f.status for f in res.frames[:5]] == [STATUS_OBSERVED_HISTORY] * 5
    assert [f.status for f in res.frames[5:]] == [STATUS_VALID] * 5
    for pred_f in res.frames[5:]:
        np.testing.assert_array_equal(pred_f.xyz, res.frames[4].xyz)
        np.testing.assert_array_equal(pred_f.rgb, np.array([[0.0, 0.5, 1.0]], dtype=np.float32))


# ---------------------------------------------------------------------------
# 6. Prediction filtering, rigid transform round-trip (orientation + sh1 + rgb), HDF5 I/O
# ---------------------------------------------------------------------------


def test_asymmetric_rotated_gaussian_survives_native_model_native_with_sh1_and_color(tmp_path: Path):
    from gsplat.cuda._torch_impl import _spherical_harmonics

    # Non-trivial model_T_world (Deform360 rotation + nonzero translation to test general SE(3)).
    model_T_world = np.eye(4, dtype=np.float64)
    model_T_world[:3, :3] = Y_UP_TO_Z_UP.astype(np.float64)
    model_T_world[:3, 3] = [0.07, -0.13, 0.21]

    xyz_native = np.array([[0.18, 0.09, -0.24]], dtype=np.float32)
    scale_native = np.array([[0.004, 0.011, 0.019]], dtype=np.float32)
    q_native = np.array([[0.5, -0.3, 0.6, 0.54772256]], dtype=np.float32)
    q_native /= np.linalg.norm(q_native, axis=-1, keepdims=True)
    opacity_native = np.array([0.85], dtype=np.float32)
    rgb_native = np.array([[0.0, 0.5, 1.0]], dtype=np.float32)
    sh1_native = np.array([[[0.12, -0.05, 0.08], [-0.04, 0.15, -0.09], [0.07, 0.03, -0.11]]], dtype=np.float32)

    # Native -> model forward transform.
    in_model = transform_gaussians_rigid(
        xyz=xyz_native,
        scale=scale_native,
        quaternion_wxyz=q_native,
        opacity=opacity_native,
        rgb=rgb_native,
        sh1=sh1_native,
        dst_T_src=model_T_world,
    )

    # Verify directional SH1 equivalence under gsplat between native and model frames.
    C0 = 0.28209479177387814
    rng = np.random.default_rng(42)
    dirs_w = rng.standard_normal((16, 3)).astype(np.float64)
    dirs_w /= np.linalg.norm(dirs_w, axis=-1, keepdims=True)
    dirs_m = dirs_w @ model_T_world[:3, :3].T

    sh0 = torch.from_numpy((rgb_native - 0.5) / C0).unsqueeze(1)  # (1, 1, 3)
    coeffs_w = torch.cat([sh0, torch.from_numpy(sh1_native)], dim=1).expand(16, -1, -1)
    coeffs_m = torch.cat([sh0, torch.from_numpy(in_model["sh1"])], dim=1).expand(16, -1, -1)
    color_w = _spherical_harmonics(1, torch.from_numpy(dirs_w.astype(np.float32)), coeffs_w)
    color_m = _spherical_harmonics(1, torch.from_numpy(dirs_m.astype(np.float32)), coeffs_m)
    np.testing.assert_allclose(color_w.numpy(), color_m.numpy(), atol=1e-5)

    # Model -> native via filter_and_transform_gaussians + HDF5 write/readback.
    frame = filter_and_transform_gaussians(
        in_model,
        frame_index=74,
        model_T_world=model_T_world,
        is_observed_history=False,
        signed_rgb=False,
    )
    assert frame.status == STATUS_VALID
    assert frame.raw_count == 1 and frame.kept_count == 1

    meta = PredictionMetadata(
        method="world_simulator_open_loop",
        trained_on="synthetic",
        recording_id="001-rope/episode_3",
        case_id="",
        source="deform360",
        start_rule="five_real_seed",
        control_rule="recorded",
        first_frame=69,
        split_frame=109,
        end_frame=109,
        source_start=69,
        checkpoint="frozen_untrained_test",
        run_id="unit_test",
    )
    pred_path = write_prediction(tmp_path / "pred.h5", meta, [frame])
    rec = read_prediction(pred_path)
    assert rec.metadata.format_version == PREDICTION_FORMAT_VERSION
    fr = rec.frames[0]

    np.testing.assert_allclose(fr.xyz, xyz_native, atol=1e-5)
    np.testing.assert_allclose(fr.scale, scale_native, atol=1e-6)
    np.testing.assert_allclose(fr.opacity, opacity_native, atol=1e-6)
    # Direct color (0, 0.5, 1) preserved without a second conversion.
    np.testing.assert_allclose(fr.rgb, [[0.0, 0.5, 1.0]], atol=1e-6)
    # Orientation matches native rotation matrix & anisotropic covariance.
    R_orig = quat_wxyz_to_rotmat(q_native)[0]
    R_back = quat_wxyz_to_rotmat(fr.quaternion_wxyz)[0]
    np.testing.assert_allclose(R_back, R_orig, atol=1e-5)
    cov_orig = R_orig @ np.diag(scale_native[0] ** 2) @ R_orig.T
    cov_back = R_back @ np.diag(fr.scale[0] ** 2) @ R_back.T
    np.testing.assert_allclose(cov_back, cov_orig, atol=1e-8)
    # SH1 round-trips identically.
    assert fr.sh1 is not None
    np.testing.assert_allclose(fr.sh1, sh1_native, atol=1e-5)


def test_decode_filter_cutoffs_prefilter_checks_and_double_filter_guard():
    T = np.eye(4, dtype=np.float64)
    raw = {
        "xyz": np.zeros((4, 3), dtype=np.float32),
        "scale": np.array(
            [
                [0.01, 0.01, MAX_GAUSSIAN_SCALE_M],  # exact 0.02 m -> KEEP
                [0.01, 0.01, MAX_GAUSSIAN_SCALE_M + 1e-4],  # > 0.02 m -> DROP
                [0.01, 0.01, 0.01],  # opacity == 0.003 -> DROP
                [0.01, 0.01, 0.01],  # opacity == 0.0031 -> KEEP
            ],
            dtype=np.float32,
        ),
        "quaternion_wxyz": np.tile([1.0, 0.0, 0.0, 0.0], (4, 1)).astype(np.float32),
        "opacity": np.array([0.5, 0.5, MIN_GAUSSIAN_OPACITY, MIN_GAUSSIAN_OPACITY + 1e-4], dtype=np.float32),
        "rgb": np.tile([0.0, 0.5, 1.0], (4, 1)).astype(np.float32),
    }
    fr = filter_and_transform_gaussians(raw, frame_index=5, model_T_world=T)
    assert fr.status == STATUS_VALID
    assert fr.raw_count == 4 and fr.kept_count == 2

    # Empty retained set -> explicit failure.
    raw_empty_ret = dict(raw)
    raw_empty_ret["opacity"] = np.full((4,), MIN_GAUSSIAN_OPACITY, dtype=np.float32)
    fr_er = filter_and_transform_gaussians(raw_empty_ret, frame_index=6, model_T_world=T)
    assert fr_er.status == STATUS_EMPTY_RETAINED and fr_er.raw_count == 4 and fr_er.kept_count == 0

    # Non-finite raw value caught BEFORE filtering (even if its opacity would have been dropped).
    raw_nan = dict(raw)
    raw_nan["xyz"] = raw["xyz"].copy()
    raw_nan["xyz"][2, 0] = np.nan
    fr_nan = filter_and_transform_gaussians(raw_nan, frame_index=7, model_T_world=T)
    assert fr_nan.status == STATUS_NONFINITE_RAW and fr_nan.raw_count == 4 and fr_nan.kept_count == 0

    # Non-positive scale caught BEFORE filtering.
    raw_zero_s = dict(raw)
    raw_zero_s["scale"] = raw["scale"].copy()
    raw_zero_s["scale"][1, 0] = 0.0
    fr_zs = filter_and_transform_gaussians(raw_zero_s, frame_index=8, model_T_world=T)
    assert fr_zs.status == STATUS_INVALID_SCALE and fr_zs.raw_count == 4 and fr_zs.kept_count == 0

    # Double-filtering refused explicitly.
    with pytest.raises(ValueError, match="twice"):
        filter_and_transform_gaussians(raw, frame_index=9, model_T_world=T, already_filtered=True)


# ---------------------------------------------------------------------------
# 7. Frozen SpatialCoarse forward pass and 10-step rollout interface check (no optimization)
# ---------------------------------------------------------------------------


def test_frozen_spatial_coarse_ten_step_rollout_interface_no_optimization(tmp_path: Path):
    torch.manual_seed(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    # Use full released width=176 on CUDA, smaller width on CPU-only audit environments.
    width = 176 if device == "cuda" else 16
    model, mean, std = load_frozen_dynamics(width=width, device=device)
    assert not model.training
    assert all(not p.requires_grad for p in model.parameters())
    param_snapshot = {k: v.detach().clone() for k, v in model.state_dict().items()}

    rng = np.random.default_rng(123)
    s = 69
    U = 15  # 5 seed + 10 predicted steps [74..83]
    ctrl_idx = np.arange(s, s + U, dtype=np.int64)
    grip = _make_synthetic_deform360_gripper(U, num_arms=2, closed_slice=slice(0, U), seed=9)
    z_seed = (rng.standard_normal((5, 8, GRID, GRID, GRID)) * 0.1).astype(np.float32)

    res = run_open_loop_rollout(
        seed_latents=z_seed,
        seed_frame_indices=ctrl_idx[:5],
        controller_frame_indices=ctrl_idx,
        controller_gripper=grip,
        pose_kind=POSE_KIND_DEFORM360,
        model=model,
        action_mean=mean,
        action_std=std,
        control_rule=CONTROL_RECORDED,
        device=device,
        bf16=(device == "cuda"),
    )

    assert res.latents.shape == (15, 8, GRID, GRID, GRID)
    assert np.isfinite(res.latents).all()
    assert len(res.trace) == 10
    assert res.trace[0].target_frame == 74
    assert res.trace[-1].target_frame == 83
    assert res.statuses == (STATUS_OBSERVED_HISTORY,) * 5 + (STATUS_VALID,) * 10

    # Confirm zero parameter updates occurred.
    for k, v_before in param_snapshot.items():
        assert torch.equal(v_before, model.state_dict()[k])

    trace_path = write_action_trace_tsv(tmp_path / "trace.tsv", res.trace)
    lines = trace_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 11  # header + 10 steps
