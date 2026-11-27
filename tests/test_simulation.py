"""Sinyal uretimi, PCL radar, TDOA, takipci ve sehir senaryosu birim testleri."""

from __future__ import annotations

import numpy as np
import pytest

from passive_shield.config import CitySimConfig, IQ_LENGTH, OOD_CLASS_NAME, SIGNAL_CLASSES
from passive_shield.simulation.city_scenario import run_city_shield_simulation
from passive_shield.simulation.esm_tdoa import (
    _fractional_delay,
    gcc_phat_delay_samples,
    simulate_tdoa_measurement,
    solve_tdoa_position,
)
from passive_shield.simulation.pcl_radar import (
    PCLTargetEcho,
    ca_cfar_2d,
    compute_bistatic_kinematics,
    eca_b_clutter_cancel,
    simulate_pcl_frame,
)
from passive_shield.simulation.signals import (
    extract_rf_handcrafted_features,
    generate_iq_window,
    iq_to_dual_representation,
)
from passive_shield.simulation.tracker import MultiSensorEKFTracker, triangulate_two_bistatic_ranges


def test_all_signal_classes_unit_rms_and_shapes():
    rng = np.random.default_rng(7)
    for cls in SIGNAL_CLASSES + [OOD_CLASS_NAME]:
        iq = generate_iq_window(cls, snr_db=5.0, rng=rng)
        assert iq.shape == (IQ_LENGTH,)
        assert np.iscomplexobj(iq)
        assert np.all(np.isfinite(iq))
        rms = float(np.sqrt(np.mean(np.abs(iq) ** 2)))
        assert abs(rms - 1.0) < 1e-3, f"Class {cls} not unit-RMS normalized: {rms}"

        iq2, sp2 = iq_to_dual_representation(iq)
        assert iq2.shape == (2, IQ_LENGTH)
        assert sp2.shape == (2, 64, 64)
        assert np.all(np.isfinite(iq2)) and np.all(np.isfinite(sp2))

        feats = extract_rf_handcrafted_features(iq)
        assert feats.shape == (32,)
        assert np.all(np.isfinite(feats))


def test_signal_determinism_and_unknown_class():
    iq1 = generate_iq_window("uav_sar_lfm_radar", snr_db=0.0, rng=np.random.default_rng(123))
    iq2 = generate_iq_window("uav_sar_lfm_radar", snr_db=0.0, rng=np.random.default_rng(123))
    np.testing.assert_allclose(iq1, iq2, atol=1e-6)

    with pytest.raises(ValueError):
        generate_iq_window("nonexistent_waveform", snr_db=5.0, rng=np.random.default_rng(1))


def test_tdoa_geolocation_accuracy_and_validation():
    cfg = CitySimConfig()
    rng = np.random.default_rng(55)
    base_sig = generate_iq_window("uav_sar_lfm_radar", snr_db=20.0, rng=rng)
    true_xy = (1850.0, 2300.0)
    res = simulate_tdoa_measurement(
        emitter_xy_m=true_xy,
        rx_positions_m=cfg.rx_positions_m,
        base_signal=base_sig,
        fs_hz=40_000_000.0,
        snr_db=12.0,
        rng=rng,
        timing_jitter_ns=10.0,
    )
    err_m = float(np.hypot(res.estimated_xy_m[0] - true_xy[0], res.estimated_xy_m[1] - true_xy[1]))
    assert res.converged
    assert err_m < 60.0, f"TDOA error too large: {err_m:.2f} m"
    assert 0.2 < res.gdop < 10.0

    with pytest.raises(ValueError):
        solve_tdoa_position(np.array([[0.0, 0.0], [100.0, 0.0]]), np.array([10.0]))


def test_pcl_eca_clutter_cancellation_and_target_recovery():
    cfg = CitySimConfig()
    rng = np.random.default_rng(88)
    rx_xy = cfg.rx_positions_m[cfg.pcl_rx_index]
    tgt = PCLTargetEcho(
        target_id="TEST-STEALTH-UAV",
        position_m=(2100.0, 1800.0),
        velocity_mps=(-30.0, 25.0),
        rcs_dbsm=1.0,
        rotor_blade_hz=50.0,
    )
    true_rb, true_fd = compute_bistatic_kinematics(
        tgt.position_m, tgt.velocity_mps, cfg.ioo_position_m, rx_xy, cfg.ioo_carrier_hz
    )
    frame = simulate_pcl_frame(
        targets=[tgt],
        ioo_xy=cfg.ioo_position_m,
        rx_xy=rx_xy,
        carrier_hz=cfg.ioo_carrier_hz,
        rng=rng,
        dsi_power_db=42.0,
        clutter_power_db=28.0,
    )
    assert frame.dsi_suppression_db > 28.0, f"ECA-B suppression too weak: {frame.dsi_suppression_db:.2f} dB"
    assert len(frame.detections) >= 1, "CA-CFAR failed to detect moving UAV after ECA-B!"
    matched = any(
        abs(d.bistatic_range_m - true_rb) < 160.0 and abs(d.bistatic_doppler_hz - true_fd) < 16.0
        for d in frame.detections
    )
    assert matched, f"No CFAR peak near true (Rb={true_rb:.1f}m, fd={true_fd:.1f}Hz); got {frame.detections[:3]}"


def test_bistatic_triangulation_and_ekf_outlier_gating():
    cfg = CitySimConfig()
    rx1 = cfg.rx_positions_m[1]
    rx2 = cfg.rx_positions_m[2]
    true_xy = (2400.0, 1600.0)
    rb1, _ = compute_bistatic_kinematics(true_xy, (0.0, 0.0), cfg.ioo_position_m, rx1, cfg.ioo_carrier_hz)
    rb2, _ = compute_bistatic_kinematics(true_xy, (0.0, 0.0), cfg.ioo_position_m, rx2, cfg.ioo_carrier_hz)
    est = triangulate_two_bistatic_ranges(cfg.ioo_position_m, rx1, rx2, rb1, rb2, cfg.city_size_m)
    assert est is not None
    assert np.hypot(est[0] - true_xy[0], est[1] - true_xy[1]) < 30.0

    tracker = MultiSensorEKFTracker(dt_s=0.5, ioo_xy=cfg.ioo_position_m, pcl_rx_xy=rx1, carrier_hz=cfg.ioo_carrier_hz)
    p = np.array([1500.0, 1500.0])
    v = np.array([25.0, 15.0])
    for step in range(10):
        tracker.predict()
        tracker.update_esm_tdoa([{"xy": tuple(p), "class_name": "uav_sar_lfm_radar", "threat_score": 0.95}])
        rb, fd = compute_bistatic_kinematics(tuple(p), tuple(v), cfg.ioo_position_m, rx1, cfg.ioo_carrier_hz)
        tracker.update_pcl_bistatic(
            [
                {"bistatic_range_m": rb, "bistatic_doppler_hz": fd},
                {"bistatic_range_m": rb + 1800.0, "bistatic_doppler_hz": fd - 120.0},
            ]
        )
        confirmed = tracker.finalize_step()
        p = p + v * 0.5

    assert len(confirmed) == 1
    assert tracker.rejected_outliers >= 5
    final_err = float(np.linalg.norm(confirmed[0].state[:2] - (p - v * 0.5)))
    assert final_err < 35.0
    assert {"ESM_TDOA", "PCL_PASSIVE_RADAR"}.issubset(confirmed[0].sensor_modes)


def test_full_city_simulation_end_to_end():
    report = run_city_shield_simulation(cfg=CitySimConfig(num_steps=35, seed=202), classifier_fn=None)
    assert report.false_alarm_tracks == 0
    assert report.overall_position_rmse_m < 65.0
    assert report.avg_dsi_suppression_db > 25.0
    assert report.detection_continuity["STEALTH-UAV-02"] > 0.70
    assert report.detection_continuity["UAV-SAR-01"] > 0.75


def test_gcc_phat_complex_baseband_phase_invariance():
    rng = np.random.default_rng(17)
    sig = generate_iq_window("uav_sar_lfm_radar", snr_db=18.0, rng=rng)
    true_lag = 17.35
    base_delayed = _fractional_delay(sig, true_lag)
    for phi in (0.0, np.pi / 2.0, np.pi, -3.0 * np.pi / 4.0):
        est = gcc_phat_delay_samples(sig, base_delayed * np.exp(1j * phi))
        assert abs(est - true_lag) < 0.35, f"GCC-PHAT failed at phase {phi:.2f}: got {est:.3f} vs {true_lag}"


def test_ca_cfar_detects_high_doppler_edge_targets():
    rdm = np.zeros((64, 128), dtype=np.float64)
    r_axis = np.arange(128, dtype=np.float64) * 37.5
    d_axis = np.fft.fftshift(np.fft.fftfreq(64, d=0.16 / 64.0))
    rdm[2, 40] = 25.0
    rdm[61, 60] = 25.0
    rdm[50, 45] = 25.0
    dets = ca_cfar_2d(rdm, r_axis, d_axis, guard_d=2, guard_r=2, train_d=3, train_r=3, threshold_db=12.0)
    det_bins = {(d.doppler_bin, d.range_bin) for d in dets}
    assert (2, 40) in det_bins, f"Missed negative-edge Doppler peak; got {det_bins}"
    assert (61, 60) in det_bins, f"Missed positive-edge Doppler peak; got {det_bins}"
    assert (50, 45) in det_bins


def test_city_simulation_ood_jammer_forwarding_and_short_fhss_window():
    short_fhss = generate_iq_window("fpv_fhss_control", snr_db=5.0, rng=np.random.default_rng(3), length=256)
    assert short_fhss.shape == (256,) and np.all(np.isfinite(short_fhss))

    report = run_city_shield_simulation(
        cfg=CitySimConfig(num_steps=35, seed=303),
        classifier_fn=None,
        ood_threshold=1.65,
        include_ood_jammer=True,
    )
    assert report.false_alarm_tracks == 0
    assert report.detection_continuity["OOD-JAMMER-04"] > 0.70
    ood_tracks = [t for t in report.confirmed_tracks if t["emitter_class"] == OOD_CLASS_NAME]
    assert len(ood_tracks) >= 1 and ood_tracks[0]["ood_score"] >= 1.65


def test_ekf_true_mn_scan_confirmation_and_tentative_pruning():
    cfg = CitySimConfig()
    rx1 = cfg.rx_positions_m[1]
    tracker = MultiSensorEKFTracker(
        dt_s=0.5,
        ioo_xy=cfg.ioo_position_m,
        pcl_rx_xy=rx1,
        carrier_hz=cfg.ioo_carrier_hz,
        confirm_hits=3,
        max_misses=6,
        tentative_max_misses=2,
    )
    for step in range(10):
        tracker.predict()
        if step in (0, 4, 8):
            tracker.update_esm_tdoa([{"xy": (2100.0, 1950.0), "class_name": "unknown_fmcw_jammer_lpi", "threat_score": 0.8}])
        confirmed = tracker.finalize_step()
        assert len(confirmed) == 0, f"Sparse noise spikes falsely confirmed at step {step}!"
