"""AegisWaveFormer v3.3 fizik kollari, Multi-K fuzyon, conformal ve non-oracle PCL birim testleri."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from passive_shield.benchmark.v3_training import (
    apply_physics_domain_randomization_gpu,
    asymmetric_defense_risk_loss,
    evidential_dirichlet_loss,
    generate_auxiliary_oe_batch_gpu,
    supervised_contrastive_loss,
)
from passive_shield.config import CitySimConfig, IQ_LENGTH, SIGNAL_CLASSES
from passive_shield.models.aegis_waveformer import AegisWaveFormer, FixedComplexSTFT1D, PhysicsHOCAndCycloBranch
from passive_shield.models.calibration import (
    ConformalCalibrator,
    CosinePrototypeOOD,
    TemporalEvidenceFuser,
    evidential_dirichlet_from_logits,
)
from passive_shield.simulation.pcl_radar import (
    PCLTargetEcho,
    anisotropic_deep_cfar_2d,
    compute_bistatic_kinematics,
    simulate_pcl_frame,
)
from passive_shield.simulation.signals import generate_iq_window, iq_to_dual_representation
from passive_shield.simulation.tracker import MultiSensorEKFTracker, solve_bistatic_velocity


def test_v3_multires_stft_and_physics_hoc_branch_edge_cases():
    stft32 = FixedComplexSTFT1D(n_fft=32, hop_length=16, out_frames=64)
    stft128 = FixedComplexSTFT1D(n_fft=128, hop_length=16, out_frames=64)
    phys = PhysicsHOCAndCycloBranch(out_dim=96)

    iq_normal = torch.randn(2, 2, IQ_LENGTH)
    iq_dc = torch.ones(1, 2, IQ_LENGTH)
    iq_spike = torch.zeros(1, 2, IQ_LENGTH)
    iq_spike[0, 0, 512] = 100.0
    iq_tiny = torch.randn(1, 2, IQ_LENGTH) * 1e-5
    iq_batch = torch.cat([iq_normal, iq_dc, iq_spike, iq_tiny], dim=0)

    out32 = stft32(iq_batch)
    out128 = stft128(iq_batch)
    feats = phys.compute_physics_features(iq_batch)
    emb_p = phys(iq_batch)

    assert out32.shape == (5, 2, 32, 64) and torch.all(torch.isfinite(out32))
    assert out128.shape == (5, 2, 128, 64) and torch.all(torch.isfinite(out128))
    assert feats.shape == (5, 62) and torch.all(torch.isfinite(feats))
    assert emb_p.shape == (5, 96) and torch.all(torch.isfinite(emb_p))

    rng = np.random.default_rng(77)
    iq_lfm = generate_iq_window("uav_sar_lfm_radar", snr_db=15.0, rng=rng)
    iq_noise = generate_iq_window("ambient_noise", snr_db=15.0, rng=rng)
    t_pair = torch.stack([
        torch.from_numpy(np.stack([iq_lfm.real, iq_lfm.imag], axis=0)),
        torch.from_numpy(np.stack([iq_noise.real, iq_noise.imag], axis=0)),
    ]).float()
    f_pair = phys.compute_physics_features(t_pair)
    assert float(f_pair[0, 23]) > float(f_pair[1, 23]) + 0.15


def test_temporal_evidence_fuser_snr_gain_and_vacuity_reduction():
    rng = np.random.default_rng(42)
    n_bursts, k_frames, n_classes = 400, 8, 6
    true_y = rng.integers(0, n_classes, size=n_bursts)
    logits_seq = rng.normal(0.0, 1.35, size=(n_bursts, k_frames, n_classes)).astype(np.float32)
    for i in range(n_bursts):
        logits_seq[i, :, true_y[i]] += 1.65
    ood_seq = rng.normal(0.0, 1.0, size=(n_bursts, k_frames)).astype(np.float32)

    r1 = TemporalEvidenceFuser.fuse_burst_logits(logits_seq[:, :1, :], temperature=1.0, ood_seq=ood_seq[:, :1])
    r4 = TemporalEvidenceFuser.fuse_burst_logits(logits_seq[:, :4, :], temperature=1.0, ood_seq=ood_seq[:, :4])
    r8 = TemporalEvidenceFuser.fuse_burst_logits(logits_seq[:, :8, :], temperature=1.0, ood_seq=ood_seq[:, :8])

    acc1 = float(np.mean(r1["preds"] == true_y))
    acc4 = float(np.mean(r4["preds"] == true_y))
    acc8 = float(np.mean(r8["preds"] == true_y))
    assert acc8 > acc4 > acc1, f"Expected monotonic multi-frame gain: K1={acc1:.3f}, K4={acc4:.3f}, K8={acc8:.3f}"
    assert acc8 > 0.92
    assert float(np.mean(r8["vacuity"])) < float(np.mean(r4["vacuity"])) < float(np.mean(r1["vacuity"]))
    assert float(np.std(r8["ood_score"])) < float(np.std(r1["ood_score"]))


def test_conformal_calibrator_coverage_and_selective_abstention():
    rng = np.random.default_rng(101)
    n_val, n_test, c = 1000, 2000, 6
    y_val = rng.integers(0, c, size=n_val)
    y_test = rng.integers(0, c, size=n_test)

    def _make_probs(y):
        lg = rng.normal(0.0, 1.2, size=(len(y), c))
        half = len(y) // 2
        lg[:half, :] *= 0.4
        lg[np.arange(half), y[:half]] += 4.5
        lg[np.arange(half, len(y)), y[half:]] += 0.9
        lg -= np.max(lg, axis=1, keepdims=True)
        p = np.exp(lg)
        return (p / p.sum(axis=1, keepdims=True)).astype(np.float32)

    p_val = _make_probs(y_val)
    p_test = _make_probs(y_test)
    cal = ConformalCalibrator(alpha=0.05).fit(p_val, y_val)
    res = cal.evaluate(p_test, y_test)
    assert res["empirical_set_coverage"] >= 0.93, f"Conformal coverage violated: {res}"
    base_acc = float(np.mean(np.argmax(p_test, axis=1) == y_test))
    assert res["selective_accuracy"] > base_acc + 0.05, f"Selective accuracy should exceed raw accuracy: {res}"
    restored = ConformalCalibrator.from_dict(cal.to_dict())
    assert abs(restored.q_hat - cal.q_hat) < 1e-9


def test_v3_ood_detector_and_v2_json_backward_compat():
    rng = np.random.default_rng(19)
    n = 300
    labels = np.repeat(np.arange(6), 50)
    embs_id = np.zeros((n, 24), dtype=np.float32)
    logits_id = np.full((n, 6), -1.2, dtype=np.float32)
    for i in range(n):
        embs_id[i, labels[i] * 3 : labels[i] * 3 + 3] = 2.0
        logits_id[i, labels[i]] = 4.5
    embs_id += rng.normal(0, 0.15, size=embs_id.shape).astype(np.float32)

    embs_ood = rng.normal(0, 0.5, size=(120, 24)).astype(np.float32)
    embs_ood[:, 20:] = 2.5
    logits_ood = rng.normal(-0.5, 0.4, size=(120, 6)).astype(np.float32)

    _, _, vac_id = evidential_dirichlet_from_logits(logits_id)
    _, _, vac_ood = evidential_dirichlet_from_logits(logits_ood)
    assert float(np.mean(vac_ood)) > float(np.mean(vac_id)) + 0.15

    det = CosinePrototypeOOD().fit(embs_id, labels, logits_id, temperature=1.0)
    d = det.to_dict()
    assert d["version"] == "v3"
    restored = CosinePrototypeOOD.from_dict(d)
    np.testing.assert_allclose(restored.score(embs_ood, logits_ood), det.score(embs_ood, logits_ood), atol=1e-5)

    v2_dict = {k: v for k, v in d.items() if k not in ("version", "c_mean", "c_std", "v_mean", "v_std", "weights")}
    v2_restored = CosinePrototypeOOD.from_dict(v2_dict)
    assert not v2_restored.v3_enabled
    s_v2 = v2_restored.score(embs_ood, logits_ood)
    assert s_v2.shape == (120,) and np.all(np.isfinite(s_v2))


def test_physics_domain_rand_oe_and_v3_losses():
    iq_b = torch.randn(32, 2, IQ_LENGTH)
    y_b = torch.randint(0, 6, (32,))
    snr_b = torch.linspace(-12.0, 15.0, 32)

    aug_c = apply_physics_domain_randomization_gpu(iq_b, y_b, noise_class_idx=0, strength=1.0)
    assert aug_c.shape == (32, IQ_LENGTH)
    assert torch.all(torch.isfinite(aug_c.real)) and torch.all(torch.isfinite(aug_c.imag))
    rms = torch.sqrt(torch.mean(aug_c.real.square() + aug_c.imag.square(), dim=-1))
    assert torch.allclose(rms, torch.ones_like(rms), atol=1e-3)

    oe_c = generate_auxiliary_oe_batch_gpu(aug_c, y_b, n_oe=16, snrs_id=snr_b)
    assert oe_c.shape == (16, IQ_LENGTH)
    assert torch.all(torch.isfinite(oe_c.real)) and torch.all(torch.isfinite(oe_c.imag))

    logits = torch.randn(32, 6, requires_grad=True)
    emb = torch.randn(32, 96, requires_grad=True)
    l_ev = evidential_dirichlet_loss(logits, y_b, num_classes=6, kl_weight=0.1)
    l_sc = supervised_contrastive_loss(emb, y_b)
    l_risk = asymmetric_defense_risk_loss(logits, y_b, snrs=snr_b)
    tot = l_ev + l_sc + l_risk
    tot.backward()
    assert torch.isfinite(tot) and logits.grad is not None and emb.grad is not None


def test_imm_kalman_turning_maneuver_and_bistatic_velocity_solver():
    cfg = CitySimConfig()
    rx1, rx2, rx3 = cfg.rx_positions_m[1], cfg.rx_positions_m[2], cfg.rx_positions_m[0]
    true_xy = (2250.0, 1850.0)
    true_vxy = (-28.5, 21.0)

    _, fd1 = compute_bistatic_kinematics(true_xy, true_vxy, cfg.ioo_position_m, rx1, cfg.ioo_carrier_hz)
    _, fd2 = compute_bistatic_kinematics(true_xy, true_vxy, cfg.ioo_position_m, rx2, cfg.ioo_carrier_hz)
    _, fd3 = compute_bistatic_kinematics(true_xy, true_vxy, cfg.ioo_position_m, rx3, cfg.ioo_carrier_hz)
    est_v = solve_bistatic_velocity(
        true_xy, cfg.ioo_position_m, [(rx1, fd1), (rx2, fd2), (rx3, fd3)], cfg.ioo_carrier_hz
    )
    assert est_v is not None
    assert np.hypot(est_v[0] - true_vxy[0], est_v[1] - true_vxy[1]) < 1e-3

    tracker = MultiSensorEKFTracker(dt_s=0.5, ioo_xy=cfg.ioo_position_m, pcl_rx_xy=rx1, carrier_hz=cfg.ioo_carrier_hz)
    p = np.array([1800.0, 1400.0])
    for step in range(24):
        ang = 0.20 * step
        v = np.array([30.0 * np.cos(ang), 30.0 * np.sin(ang)])
        tracker.predict()
        tracker.update_esm_tdoa([{"xy": tuple(p), "class_name": "fpv_fhss_control", "threat_score": 0.95, "std_m": 15.0}])
        confirmed = tracker.finalize_step()
        p = p + v * 0.5
    assert len(confirmed) == 1
    assert abs(float(np.sum(confirmed[0].mode_probs)) - 1.0) < 1e-6
    err = float(np.linalg.norm(confirmed[0].state[:2] - (p - v * 0.5)))
    assert err < 25.0, f"IMM-Kalman turning error too high: {err:.2f} m"


def test_anisotropic_deep_cfar_target_recovery_and_clutter_rejection():
    rdm = np.zeros((64, 128), dtype=np.float64)
    r_axis = np.arange(128, dtype=np.float64) * 37.5
    d_axis = np.fft.fftshift(np.fft.fftfreq(64, d=0.16 / 64.0))
    rdm[50, 45] = 24.0
    rdm[32, 10:90] = 28.0
    rdm[14:17, 20:80] = 16.0

    dets = anisotropic_deep_cfar_2d(rdm, r_axis, d_axis, threshold_db=11.8, min_doppler_notch_hz=7.0)
    bins = {(d.doppler_bin, d.range_bin) for d in dets}
    assert (50, 45) in bins, f"Anisotropic Deep-CFAR missed point target; got {bins}"
    assert all(d.doppler_bin != 32 for d in dets), "Zero-Doppler clutter leaked through!"


def test_gpu_stft_exact_parity_with_scipy_and_multiframe_calibrator():
    from passive_shield.benchmark.v3_training import gpu_iq_to_dual_tensors
    from passive_shield.models.calibration import MultiFrameEvidenceCalibrator

    rng = np.random.default_rng(77)
    iq_c = generate_iq_window("uav_sar_lfm_radar", snr_db=5.0, rng=rng)
    iq_ref, sp_ref = iq_to_dual_representation(iq_c)
    hann = torch.hann_window(64, periodic=True)
    iq_g, sp_g = gpu_iq_to_dual_tensors(torch.from_numpy(iq_c[None, :]), hann)
    assert float(np.max(np.abs(iq_ref - iq_g[0].numpy()))) < 1e-5
    assert float(np.max(np.abs(sp_ref - sp_g[0].numpy()))) < 1e-4

    from passive_shield.models.calibration import MultiFrameCalibratorBank

    n_b, k_f, n_c = 240, 8, 6
    y = rng.integers(0, n_c, size=n_b)
    lg = rng.normal(0.0, 1.4, size=(n_b, k_f, n_c)).astype(np.float32)
    lg[:, :, 0] += 0.9
    for i in range(n_b):
        lg[i, :, y[i]] += 1.5
    iq_dummy = rng.normal(0.0, 1.0, size=(n_b, k_f, 2, IQ_LENGTH)).astype(np.float32)
    cm = np.array([0.35, 0.13, 0.13, 0.13, 0.13, 0.13])
    cal4 = MultiFrameEvidenceCalibrator(c_reg=0.5, use_mlp=False).fit(
        lg[:120, :4], None, y[:120], base_temperature=1.0, class_marginals=cm, val_iq_bursts=iq_dummy[:120, :4]
    )
    cal8 = MultiFrameEvidenceCalibrator(c_reg=0.5, use_mlp=False).fit(
        lg[:120], None, y[:120], base_temperature=1.0, class_marginals=cm, val_iq_bursts=iq_dummy[:120]
    )
    res = cal8.predict(lg[120:], None, iq_bursts=iq_dummy[120:])
    assert float(np.mean(res["preds"] == y[120:])) > 0.85
    restored = MultiFrameEvidenceCalibrator.from_dict(cal8.to_dict())
    res2 = restored.predict(lg[120:], None, iq_bursts=iq_dummy[120:])
    np.testing.assert_allclose(res["probs"], res2["probs"], atol=1e-4)

    bank = MultiFrameCalibratorBank({4: cal4, 8: cal8}, base_temperature=1.0, class_marginals=cm)
    bank_rt = MultiFrameCalibratorBank.from_dict(bank.to_dict())
    r_k4 = bank_rt.predict(lg[120:, :4], None, iq_bursts=iq_dummy[120:, :4])
    r_k5 = bank_rt.predict(lg[120:, :5], None, iq_bursts=iq_dummy[120:, :5])
    r_k8 = bank_rt.predict(lg[120:, :8], None, iq_bursts=iq_dummy[120:, :8])
    assert r_k4["probs"].shape == (120, 6) and r_k5["probs"].shape == (120, 6) and r_k8["probs"].shape == (120, 6)
    np.testing.assert_allclose(r_k8["probs"], res["probs"], atol=1e-4)
    assert float(np.mean(r_k5["preds"] == y[120:])) > 0.75


def test_snr_aware_ood_gate_prevents_low_snr_id_false_triggers():
    rng = np.random.default_rng(31)
    n_op = 240
    y_op = np.repeat(np.arange(6), 40)
    emb_op = np.zeros((n_op, 24), dtype=np.float32)
    lg_op = np.full((n_op, 6), -1.2, dtype=np.float32)
    for i in range(n_op):
        emb_op[i, y_op[i] * 3 : y_op[i] * 3 + 3] = 2.5
        lg_op[i, y_op[i]] = 4.5
    emb_op += rng.normal(0.0, 0.12, size=emb_op.shape).astype(np.float32)

    emb_low = emb_op * 0.35 + rng.normal(0.0, 0.15, size=emb_op.shape).astype(np.float32)
    emb_low[:, 18] = 1.0
    lg_low = lg_op * 0.35
    emb_all = np.concatenate([emb_op, emb_low], axis=0)
    y_all = np.concatenate([y_op, y_op], axis=0)

    det = CosinePrototypeOOD(knn_k=8).fit(
        emb_op, y_op, lg_op, temperature=1.0, target_id_percentile=95.0,
        all_snr_embeddings=emb_all, all_snr_labels=y_all, all_snr_percentile=97.5,
    )
    det_rt = CosinePrototypeOOD.from_dict(det.to_dict())

    test_low = emb_low[:30] + rng.normal(0.0, 0.05, size=(30, 24)).astype(np.float32)
    flags_low, _ = det_rt.is_ood_snr_aware(test_low, lg_low[:30])
    assert float(np.mean(flags_low)) < 0.15, f"Too many low-SNR ID false OOD triggers: {np.mean(flags_low):.3f}"

    emb_ood = np.zeros((60, 24), dtype=np.float32)
    emb_ood[:, 20:24] = 3.0
    emb_ood += rng.normal(0.0, 0.12, size=emb_ood.shape).astype(np.float32)
    lg_ood = rng.normal(-0.5, 0.4, size=(60, 6)).astype(np.float32)
    flags_ood, _ = det_rt.is_ood_snr_aware(emb_ood, lg_ood)
    assert float(np.mean(flags_ood)) > 0.95, f"Failed to flag true OOD: {np.mean(flags_ood):.3f}"


def test_physics_dr_class_agnostic_colored_noise_no_shortcut():
    torch.manual_seed(2026)
    n = 256
    base_awgn = torch.randn(n, 2, IQ_LENGTH)
    y_noise = torch.zeros(n, dtype=torch.long)
    y_sig = torch.full((n,), 4, dtype=torch.long)

    torch.manual_seed(99)
    aug_noise = apply_physics_domain_randomization_gpu(base_awgn, y_noise, noise_class_idx=0, strength=1.0)
    torch.manual_seed(99)
    aug_sig = apply_physics_domain_randomization_gpu(base_awgn, y_sig, noise_class_idx=0, strength=1.0)

    def _lag1_corr(xc: torch.Tensor) -> float:
        num = (xc[:, 1:] * torch.conj(xc[:, :-1])).mean(dim=-1).abs()
        den = (xc.real.square() + xc.imag.square()).mean(dim=-1) + 1e-8
        return float((num / den).mean().item())

    c_noise = _lag1_corr(aug_noise)
    c_sig = _lag1_corr(aug_sig)
    assert c_noise > 0.08, f"Expected AR(1) coloring on noise class, got {c_noise:.4f}"
    assert c_sig > 0.08, f"Expected AR(1) coloring on signal class (no class-0 shortcut!), got {c_sig:.4f}"


def test_multiframe_calibrator_bank_k_invariance_and_fallback():
    from passive_shield.models.calibration import MultiFrameCalibratorBank, MultiFrameEvidenceCalibrator

    rng = np.random.default_rng(314)
    n_b, max_k, n_c, emb_d = 240, 8, 6, 16
    y = rng.integers(0, n_c, size=n_b)
    lg = rng.normal(0.0, 1.3, size=(n_b, max_k, n_c)).astype(np.float32)
    emb = rng.normal(0.0, 0.5, size=(n_b, max_k, emb_d)).astype(np.float32)
    for i in range(n_b):
        lg[i, :, y[i]] += 1.6
        emb[i, :, (y[i] * 2) % emb_d : (y[i] * 2) % emb_d + 2] += 1.2
    iq_dummy = rng.normal(0.0, 1.0, size=(n_b, max_k, 2, IQ_LENGTH)).astype(np.float32)
    marg = np.full(n_c, 1.0 / n_c, dtype=np.float64)

    cals = {}
    for kf in (2, 4, 8):
        cals[kf] = MultiFrameEvidenceCalibrator(c_reg=0.5, use_mlp=False).fit(
            lg[:120, :kf, :], emb[:120, :kf, :], y[:120], base_temperature=1.0,
            class_marginals=marg, val_iq_bursts=iq_dummy[:120, :kf, :, :],
        )
    bank = MultiFrameCalibratorBank(cals, base_temperature=1.0, class_marginals=marg)
    restored = MultiFrameCalibratorBank.from_dict(bank.to_dict())

    for kf in (2, 4, 8):
        r1 = bank.predict(lg[120:, :kf, :], emb[120:, :kf, :], iq_bursts=iq_dummy[120:, :kf, :, :])
        r2 = restored.predict(lg[120:, :kf, :], emb[120:, :kf, :], iq_bursts=iq_dummy[120:, :kf, :, :])
        np.testing.assert_allclose(r1["probs"], r2["probs"], atol=1e-4)
        assert float(np.mean(r1["preds"] == y[120:])) > 0.70

    r5 = restored.predict(lg[120:, :5, :], emb[120:, :5, :], iq_bursts=iq_dummy[120:, :5, :, :])
    assert r5["probs"].shape == (120, n_c)
    assert float(np.mean(r5["preds"] == y[120:])) > 0.85


def test_snr_aware_ood_gate_preserves_low_snr_id_and_flags_ood():
    rng = np.random.default_rng(55)
    n_op, n_low, n_ood, d = 300, 300, 120, 24
    y_op = np.repeat(np.arange(6), n_op // 6)
    y_low = np.repeat(np.arange(6), n_low // 6)

    emb_op = np.zeros((n_op, d), dtype=np.float32)
    lg_op = np.full((n_op, 6), -1.0, dtype=np.float32)
    for i in range(n_op):
        emb_op[i, y_op[i] * 3 : y_op[i] * 3 + 3] = 3.0
        lg_op[i, y_op[i]] = 4.5
    emb_op += rng.normal(0.0, 0.12, size=emb_op.shape).astype(np.float32)

    emb_low = np.zeros((n_low, d), dtype=np.float32)
    lg_low = np.full((n_low, 6), -0.3, dtype=np.float32)
    for i in range(n_low):
        emb_low[i, 0:3] = 1.5
        emb_low[i, y_low[i] * 3 : y_low[i] * 3 + 3] += 1.2
        lg_low[i, y_low[i]] = 1.4
    emb_low += rng.normal(0.0, 0.18, size=emb_low.shape).astype(np.float32)

    emb_all = np.concatenate([emb_op, emb_low], axis=0)
    y_all = np.concatenate([y_op, y_low], axis=0)

    emb_ood = rng.normal(0.0, 0.2, size=(n_ood, d)).astype(np.float32)
    emb_ood[:, 18:24] = 3.0
    lg_ood = rng.normal(-0.5, 0.3, size=(n_ood, 6)).astype(np.float32)

    det = CosinePrototypeOOD(knn_k=10).fit(
        emb_op, y_op, lg_op, temperature=1.0, target_id_percentile=95.0,
        all_snr_embeddings=emb_all, all_snr_labels=y_all, all_snr_percentile=97.5,
    )
    restored = CosinePrototypeOOD.from_dict(det.to_dict())
    assert restored.all_snr_knn_bank is not None and restored.all_snr_knn_threshold is not None

    emb_low_test = emb_low[:60] + rng.normal(0.0, 0.10, size=(60, d)).astype(np.float32)
    flags_low, _ = restored.is_ood_snr_aware(emb_low_test, lg_low[:60])
    flags_ood, _ = restored.is_ood_snr_aware(emb_ood, lg_ood)
    assert float(np.mean(flags_low)) < 0.10, f"Low-SNR ID false OOD too high: {np.mean(flags_low):.3f}"
    assert float(np.mean(flags_ood)) > 0.95, f"True OOD recall too low: {np.mean(flags_ood):.3f}"


def test_tracker_pcl_xy_init_prevents_stealth_stealing_and_duplicates():
    from passive_shield.simulation.tracker import triangulate_two_bistatic_ranges

    cfg = CitySimConfig()
    rx1, rx2, rx3 = cfg.rx_positions_m[1], cfg.rx_positions_m[2], cfg.rx_positions_m[0]
    tracker = MultiSensorEKFTracker(dt_s=0.5, ioo_xy=cfg.ioo_position_m, pcl_rx_xy=rx1, carrier_hz=cfg.ioo_carrier_hz)

    p_sar = np.array([1220.0, 1600.0])
    v_sar = np.array([30.0, 15.0])
    p_stl = np.array([1620.0, 1580.0])
    v_stl = np.array([20.0, -16.0])

    for _ in range(16):
        tracker.predict()
        tracker.update_esm_tdoa([{"xy": tuple(p_sar), "class_name": "uav_sar_lfm_radar", "threat_score": 0.96, "std_m": 25.0}])

        dets_rx1, dets_rx2, dets_rx3 = [], [], []
        for pos, vel in [(p_sar, v_sar), (p_stl, v_stl)]:
            rb1, fd1 = compute_bistatic_kinematics(tuple(pos), tuple(vel), cfg.ioo_position_m, rx1, cfg.ioo_carrier_hz)
            rb2, fd2 = compute_bistatic_kinematics(tuple(pos), tuple(vel), cfg.ioo_position_m, rx2, cfg.ioo_carrier_hz)
            rb3, fd3 = compute_bistatic_kinematics(tuple(pos), tuple(vel), cfg.ioo_position_m, rx3, cfg.ioo_carrier_hz)
            xy_i = triangulate_two_bistatic_ranges(cfg.ioo_position_m, rx1, rx2, rb1, rb2, cfg.city_size_m, extra_rx_rb=[(rx3, rb3)])
            vxy_i = solve_bistatic_velocity(xy_i, cfg.ioo_position_m, [(rx1, fd1), (rx2, fd2), (rx3, fd3)], cfg.ioo_carrier_hz) if xy_i else None
            dets_rx1.append({"bistatic_range_m": rb1, "bistatic_doppler_hz": fd1, "xy_init": xy_i, "vxy_init": vxy_i})
            dets_rx2.append({"bistatic_range_m": rb2, "bistatic_doppler_hz": fd2, "xy_init": None})
            dets_rx3.append({"bistatic_range_m": rb3, "bistatic_doppler_hz": fd3, "xy_init": None})

        tracker.update_pcl_bistatic(dets_rx1, rx_xy_override=rx1)
        tracker.update_pcl_bistatic(dets_rx2, rx_xy_override=rx2)
        tracker.update_pcl_bistatic(dets_rx3, rx_xy_override=rx3)
        confirmed = tracker.finalize_step()
        p_sar = p_sar + v_sar * 0.5
        p_stl = p_stl + v_stl * 0.5

    assert len(confirmed) == 2, f"Expected exactly 2 tracks (SAR + Stealth, no stealing/duplicates), got {len(confirmed)}"
    d_sar = min(float(np.linalg.norm(tr.state[:2] - (p_sar - v_sar * 0.5))) for tr in confirmed)
    d_stl = min(float(np.linalg.norm(tr.state[:2] - (p_stl - v_stl * 0.5))) for tr in confirmed)
    assert d_sar < 25.0 and d_stl < 25.0, f"Tracking error too high: SAR={d_sar:.1f}m, Stealth={d_stl:.1f}m"
