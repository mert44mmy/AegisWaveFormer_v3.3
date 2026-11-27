"""3-istasyonlu non-oracle PCL, 4-istasyonlu TDOA ve IMM-Kalman sehir kalkani senaryo motoru."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from passive_shield.config import CitySimConfig, OOD_CLASS_NAME, SIGNAL_CLASSES, THREAT_CLASS_IDS
from passive_shield.simulation.esm_tdoa import simulate_tdoa_measurement
from passive_shield.simulation.pcl_radar import (
    PCLFrameResult,
    PCLTargetEcho,
    compute_bistatic_kinematics,
    simulate_pcl_frame,
)
from passive_shield.simulation.signals import generate_iq_window, iq_to_dual_representation
from passive_shield.simulation.tracker import (
    MultiSensorEKFTracker,
    solve_bistatic_velocity,
    triangulate_two_bistatic_ranges,
)


# This class holds trajectory and radar properties of an air or ground entity in the city simulation.
@dataclass
class SimEntity:
    entity_id: str
    is_threat: bool
    emits_rf: bool
    rf_class: Optional[str]
    rcs_dbsm: float
    rotor_blade_hz: float
    positions: List[Tuple[float, float]] = field(default_factory=list)
    velocities: List[Tuple[float, float]] = field(default_factory=list)


# This class aggregates accuracy, continuity, DSI, and track metrics for a city-shield run.
@dataclass
class CitySimulationReport:
    config: CitySimConfig
    entities: List[SimEntity]
    confirmed_tracks: List[Dict]
    rmse_by_entity_m: Dict[str, float]
    overall_position_rmse_m: float
    detection_continuity: Dict[str, float]
    false_alarm_tracks: int
    avg_dsi_suppression_db: float
    avg_tdoa_error_m: float
    sample_pcl_frame: PCLFrameResult
    rmse_timeline_m: List[float]
    step_threat_scores: List[Dict]
    waveform_cfar_stats: Optional[Dict[str, float]] = None


# This function intersects unlabelled 3-station PCL detections and deghosts them via Doppler consistency.
def deghost_multistatic_pcl(
    raw_rx1: List[Dict],
    raw_rx2: List[Dict],
    raw_rx3: List[Dict],
    ioo_xy: Tuple[float, float],
    rx1_xy: Tuple[float, float],
    rx2_xy: Tuple[float, float],
    rx3_xy: Tuple[float, float],
    carrier_hz: float,
    city_size_m: float = 4000.0,
    max_range_res_m: float = 110.0,
    max_doppler_res_hz: float = 8.5,
) -> Tuple[List[Dict], List[Dict], List[Dict]]:
    d1_out = [dict(d, xy_init=None, vxy_init=None) for d in raw_rx1]
    d2_out = [dict(d, xy_init=None) for d in raw_rx2]
    d3_out = [dict(d, xy_init=None) for d in raw_rx3]
    if not d1_out or not d2_out or not d3_out:
        return d1_out, d2_out, d3_out

    candidates: List[Tuple[float, int, int, int, Tuple[float, float], Optional[Tuple[float, float]]]] = []
    for i1, a in enumerate(d1_out):
        rb1, fd1 = float(a["bistatic_range_m"]), float(a["bistatic_doppler_hz"])
        for i2, b in enumerate(d2_out):
            rb2, fd2 = float(b["bistatic_range_m"]), float(b["bistatic_doppler_hz"])
            for i3, c in enumerate(d3_out):
                rb3, fd3 = float(c["bistatic_range_m"]), float(c["bistatic_doppler_hz"])
                xy_cand = triangulate_two_bistatic_ranges(
                    ioo_xy,
                    rx1_xy,
                    rx2_xy,
                    rb1,
                    rb2,
                    city_size_m,
                    extra_rx_rb=[(rx3_xy, rb3)],
                )
                if xy_cand is None:
                    continue
                rb1_p, _ = compute_bistatic_kinematics(xy_cand, (0.0, 0.0), ioo_xy, rx1_xy, carrier_hz)
                rb2_p, _ = compute_bistatic_kinematics(xy_cand, (0.0, 0.0), ioo_xy, rx2_xy, carrier_hz)
                rb3_p, _ = compute_bistatic_kinematics(xy_cand, (0.0, 0.0), ioo_xy, rx3_xy, carrier_hz)
                r_err = float(np.sqrt(((rb1_p - rb1) ** 2 + (rb2_p - rb2) ** 2 + (rb3_p - rb3) ** 2) / 3.0))
                if r_err > max_range_res_m:
                    continue
                vxy_cand = solve_bistatic_velocity(
                    xy_cand,
                    ioo_xy,
                    [(rx1_xy, fd1), (rx2_xy, fd2), (rx3_xy, fd3)],
                    carrier_hz,
                )
                if vxy_cand is None:
                    continue
                _, fd1_p = compute_bistatic_kinematics(xy_cand, vxy_cand, ioo_xy, rx1_xy, carrier_hz)
                _, fd2_p = compute_bistatic_kinematics(xy_cand, vxy_cand, ioo_xy, rx2_xy, carrier_hz)
                _, fd3_p = compute_bistatic_kinematics(xy_cand, vxy_cand, ioo_xy, rx3_xy, carrier_hz)
                fd_err = float(np.sqrt(((fd1_p - fd1) ** 2 + (fd2_p - fd2) ** 2 + (fd3_p - fd3) ** 2) / 3.0))
                if fd_err > max_doppler_res_hz:
                    continue
                score = (r_err / 24.0) ** 2 + (fd_err / 2.5) ** 2
                candidates.append((score, i1, i2, i3, xy_cand, vxy_cand))

    candidates.sort(key=lambda item: item[0])
    used1, used2, used3 = set(), set(), set()
    for _, i1, i2, i3, xy_cand, vxy_cand in candidates:
        if i1 in used1 or i2 in used2 or i3 in used3:
            continue
        used1.add(i1)
        used2.add(i2)
        used3.add(i3)
        d1_out[i1]["xy_init"] = xy_cand
        d1_out[i1]["vxy_init"] = vxy_cand
    return d1_out, d2_out, d3_out


def _build_urban_trajectories(cfg: CitySimConfig, include_ood_jammer: bool = False) -> List[SimEntity]:
    T = cfg.num_steps
    dt = cfg.dt_s

    sar_pos, sar_vel = [], []
    p = np.array([700.0, 3100.0], dtype=np.float64)
    for k in range(T):
        vx = 38.0
        vy = -12.0 * np.sin(2.0 * np.pi * k / T) - 8.0
        sar_pos.append((float(p[0]), float(p[1])))
        sar_vel.append((float(vx), float(vy)))
        p = p + np.array([vx, vy]) * dt

    stealth_pos, stealth_vel = [], []
    p = np.array([3200.0, 950.0], dtype=np.float64)
    for k in range(T):
        vx = -26.0
        vy = 22.0 + 4.0 * np.cos(2.0 * np.pi * k / T)
        stealth_pos.append((float(p[0]), float(p[1])))
        stealth_vel.append((float(vx), float(vy)))
        p = p + np.array([vx, vy]) * dt

    fpv_pos, fpv_vel = [], []
    p = np.array([1050.0, 900.0], dtype=np.float64)
    for k in range(T):
        vx = 20.0 + 9.0 * np.cos(0.18 * k)
        vy = 28.0 + 6.0 * np.sin(0.18 * k)
        fpv_pos.append((float(p[0]), float(p[1])))
        fpv_vel.append((float(vx), float(vy)))
        p = p + np.array([vx, vy]) * dt

    clutter_pos = [(2100.0, 1950.0)] * T
    clutter_vel = [(0.0, 0.0)] * T

    entities = [
        SimEntity("UAV-SAR-01", True, True, "uav_sar_lfm_radar", rcs_dbsm=2.5, rotor_blade_hz=0.0, positions=sar_pos, velocities=sar_vel),
        SimEntity("STEALTH-UAV-02", True, False, None, rcs_dbsm=-4.5, rotor_blade_hz=55.0, positions=stealth_pos, velocities=stealth_vel),
        SimEntity("FPV-SCOUT-03", True, True, "fpv_fhss_control", rcs_dbsm=-6.0, rotor_blade_hz=72.0, positions=fpv_pos, velocities=fpv_vel),
        SimEntity("URBAN-5G-CONFUSER", False, True, "urban_clutter_5g_wifi", rcs_dbsm=-40.0, rotor_blade_hz=0.0, positions=clutter_pos, velocities=clutter_vel),
    ]

    if include_ood_jammer:
        ood_pos, ood_vel = [], []
        p = np.array([2950.0, 3250.0], dtype=np.float64)
        for k in range(T):
            vx = -18.0
            vy = -24.0
            ood_pos.append((float(p[0]), float(p[1])))
            ood_vel.append((float(vx), float(vy)))
            p = p + np.array([vx, vy]) * dt
        entities.append(
            SimEntity("OOD-JAMMER-04", True, True, OOD_CLASS_NAME, rcs_dbsm=-1.5, rotor_blade_hz=0.0, positions=ood_pos, velocities=ood_vel)
        )

    return entities


# This function simulates 4-station TDOA, 3-station PCL, and IMM-Kalman tracking step by step.
def run_city_shield_simulation(
    cfg: Optional[CitySimConfig] = None,
    classifier_fn: Optional[Callable[[np.ndarray, np.ndarray], Tuple[int, float, float]]] = None,
    ood_threshold: float = 1.65,
    include_ood_jammer: bool = False,
    entities_override: Optional[List[SimEntity]] = None,
    harsh_esm_channel: bool = False,
    verify_waveform_pcl: bool = False,
) -> CitySimulationReport:
    cfg = cfg or CitySimConfig()
    rng = np.random.default_rng(cfg.seed)
    entities = entities_override if entities_override is not None else _build_urban_trajectories(cfg, include_ood_jammer=include_ood_jammer)

    rx1_xy = cfg.rx_positions_m[cfg.pcl_rx_index]
    rx2_xy = cfg.rx_positions_m[2]
    rx3_xy = cfg.rx_positions_m[0]

    tracker = MultiSensorEKFTracker(
        dt_s=cfg.dt_s,
        ioo_xy=cfg.ioo_position_m,
        pcl_rx_xy=rx1_xy,
        carrier_hz=cfg.ioo_carrier_hz,
        process_noise_acc=2.2,
        confirm_hits=3,
        max_misses=6,
    )

    dsi_suppressions: List[float] = []
    tdoa_errors_m: List[float] = []
    sample_pcl_frame: Optional[PCLFrameResult] = None
    rmse_timeline: List[float] = []
    step_threat_scores: List[Dict] = []
    seen_false_track_ids = set()

    entity_step_errors: Dict[str, List[float]] = {e.entity_id: [] for e in entities if e.is_threat}
    entity_detected_steps: Dict[str, int] = {e.entity_id: 0 for e in entities if e.is_threat}

    snapshot_steps = (8, 16, 24) if cfg.num_steps <= 35 else (15, 30, 45)
    mid_snapshot = snapshot_steps[1]
    wf_cfar_stats: Optional[Dict[str, float]] = None

    for step in range(cfg.num_steps):
        tracker.predict()

        esm_dets = []
        step_scores_entry = {"step": step, "time_s": step * cfg.dt_s}

        for ent in entities:
            if not ent.emits_rf or ent.rf_class is None:
                continue
            if harsh_esm_channel:
                from passive_shield.evaluation.unseen_stress import generate_harsh_domain_shift_iq, generate_unseen_ood_iq
                snr_db = float(rng.uniform(-3.0, 6.0)) if ent.is_threat else float(rng.uniform(-1.0, 7.0))
                if ent.rf_class == OOD_CLASS_NAME:
                    iq_c = generate_unseen_ood_iq(ent.rf_class, snr_db=snr_db, rng=rng)
                else:
                    iq_c = generate_harsh_domain_shift_iq(ent.rf_class, snr_db=snr_db, rng=rng)
            else:
                snr_db = float(rng.uniform(2.0, 11.0)) if ent.is_threat else float(rng.uniform(4.0, 12.0))
                iq_c = generate_iq_window(ent.rf_class, snr_db=snr_db, rng=rng)
            iq_2ch, spec_2ch = iq_to_dual_representation(iq_c)

            if classifier_fn is not None:
                pred_idx, threat_prob, ood_score = classifier_fn(iq_2ch, spec_2ch)
            else:
                if ent.rf_class == OOD_CLASS_NAME:
                    pred_idx = 0
                    threat_prob = 0.35
                    ood_score = ood_threshold + 1.2
                else:
                    pred_idx = SIGNAL_CLASSES.index(ent.rf_class)
                    threat_prob = 0.96 if pred_idx in THREAT_CLASS_IDS else 0.03
                    ood_score = -0.4

            is_ood_det = bool(ood_score >= ood_threshold)
            assigned_class = OOD_CLASS_NAME if is_ood_det else SIGNAL_CLASSES[pred_idx]

            triggered = (pred_idx in THREAT_CLASS_IDS) or is_ood_det
            if triggered and classifier_fn is not None:
                if harsh_esm_channel:
                    if ent.rf_class == OOD_CLASS_NAME:
                        iq_c2 = generate_unseen_ood_iq(ent.rf_class, snr_db=snr_db, rng=rng)
                    else:
                        iq_c2 = generate_harsh_domain_shift_iq(ent.rf_class, snr_db=snr_db, rng=rng)
                else:
                    iq_c2 = generate_iq_window(ent.rf_class, snr_db=snr_db, rng=rng)
                iq_2ch2, spec_2ch2 = iq_to_dual_representation(iq_c2)
                pred_idx2, threat_prob2, ood_score2 = classifier_fn(iq_2ch2, spec_2ch2)
                is_ood_det2 = bool(ood_score2 >= ood_threshold)
                triggered2 = (pred_idx2 in THREAT_CLASS_IDS) or is_ood_det2
                if not triggered2:
                    triggered = False
                    is_ood_det = False
                    pred_idx = pred_idx2
                    threat_prob = 0.5 * (float(threat_prob) + float(threat_prob2))
                    ood_score = 0.5 * (float(ood_score) + float(ood_score2))
                    assigned_class = SIGNAL_CLASSES[pred_idx]
                else:
                    threat_prob = 0.5 * (float(threat_prob) + float(threat_prob2))
                    ood_score = 0.5 * (float(ood_score) + float(ood_score2))
                    is_ood_det = bool((is_ood_det and is_ood_det2) or (ood_score >= ood_threshold))
                    assigned_class = OOD_CLASS_NAME if is_ood_det else SIGNAL_CLASSES[pred_idx]

            step_scores_entry[ent.entity_id] = {
                "pred_class": assigned_class,
                "threat_prob": float(threat_prob),
                "ood_score": float(ood_score),
                "is_ood": is_ood_det,
            }

            if triggered:
                tdoa_res = simulate_tdoa_measurement(
                    emitter_xy_m=ent.positions[step],
                    rx_positions_m=cfg.rx_positions_m,
                    base_signal=iq_c,
                    fs_hz=40_000_000.0,
                    snr_db=snr_db + 4.0,
                    rng=rng,
                    timing_jitter_ns=15.0,
                )
                est_p = np.asarray(tdoa_res.estimated_xy_m)
                if ent.is_threat:
                    true_p = np.asarray(ent.positions[step])
                    tdoa_errors_m.append(float(np.linalg.norm(est_p - true_p)))

                in_bounds = (
                    -200.0 <= est_p[0] <= cfg.city_size_m + 200.0
                    and -200.0 <= est_p[1] <= cfg.city_size_m + 200.0
                )
                if tdoa_res.converged and tdoa_res.residual_m < 120.0 and tdoa_res.gdop < 8.0 and in_bounds:
                    esm_dets.append(
                        {
                            "xy": tdoa_res.estimated_xy_m,
                            "class_name": assigned_class,
                            "threat_score": max(float(threat_prob), 0.78) if is_ood_det else float(threat_prob),
                            "ood_score": float(ood_score),
                            "std_m": max(28.0, 18.0 * tdoa_res.gdop),
                        }
                    )

        tracker.update_esm_tdoa(esm_dets)

        moving_echoes = [
            PCLTargetEcho(
                target_id=ent.entity_id,
                position_m=ent.positions[step],
                velocity_mps=ent.velocities[step],
                rcs_dbsm=ent.rcs_dbsm,
                rotor_blade_hz=ent.rotor_blade_hz,
            )
            for ent in entities
            if ent.is_threat
        ]

        if step in snapshot_steps:
            pcl_res = simulate_pcl_frame(
                targets=moving_echoes,
                ioo_xy=cfg.ioo_position_m,
                rx_xy=rx1_xy,
                carrier_hz=cfg.ioo_carrier_hz,
                rng=rng,
            )
            dsi_suppressions.append(pcl_res.dsi_suppression_db)
            if step == mid_snapshot:
                sample_pcl_frame = pcl_res
                if verify_waveform_pcl:
                    pcl_res2 = simulate_pcl_frame(moving_echoes, cfg.ioo_position_m, rx2_xy, cfg.ioo_carrier_hz, rng=rng)
                    pcl_res3 = simulate_pcl_frame(moving_echoes, cfg.ioo_position_m, rx3_xy, cfg.ioo_carrier_hz, rng=rng)
                    wf1 = [{"bistatic_range_m": d.bistatic_range_m, "bistatic_doppler_hz": d.bistatic_doppler_hz} for d in pcl_res.detections]
                    wf2 = [{"bistatic_range_m": d.bistatic_range_m, "bistatic_doppler_hz": d.bistatic_doppler_hz} for d in pcl_res2.detections]
                    wf3 = [{"bistatic_range_m": d.bistatic_range_m, "bistatic_doppler_hz": d.bistatic_doppler_hz} for d in pcl_res3.detections]
                    wf1_dg, _, _ = deghost_multistatic_pcl(
                        wf1, wf2, wf3, cfg.ioo_position_m, rx1_xy, rx2_xy, rx3_xy, cfg.ioo_carrier_hz, cfg.city_size_m,
                        max_range_res_m=160.0, max_doppler_res_hz=12.0,
                    )
                    deghosted_xys = [d["xy_init"] for d in wf1_dg if d.get("xy_init") is not None]
                    threat_ps = [np.asarray(e.positions[step]) for e in entities if e.is_threat]
                    matched_errs = []
                    for tp in threat_ps:
                        if deghosted_xys:
                            best = min(float(np.linalg.norm(np.asarray(xy) - tp)) for xy in deghosted_xys)
                            if best <= 220.0:
                                matched_errs.append(best)
                    wf_cfar_stats = {
                        "mean_dsi_db": round(float(np.mean([pcl_res.dsi_suppression_db, pcl_res2.dsi_suppression_db, pcl_res3.dsi_suppression_db])), 2),
                        "rx1_cfar_dets": float(len(wf1)),
                        "rx2_cfar_dets": float(len(wf2)),
                        "rx3_cfar_dets": float(len(wf3)),
                        "deghosted_targets": float(len(deghosted_xys)),
                        "waveform_recall": round(float(len(matched_errs)) / max(len(threat_ps), 1), 4),
                        "waveform_mean_err_m": round(float(np.mean(matched_errs)), 2) if matched_errs else float("nan"),
                    }

        raw_rx1: List[Dict] = []
        raw_rx2: List[Dict] = []
        raw_rx3: List[Dict] = []
        for ent in entities:
            if not ent.is_threat:
                continue
            rb1, fd1 = compute_bistatic_kinematics(
                ent.positions[step], ent.velocities[step], cfg.ioo_position_m, rx1_xy, cfg.ioo_carrier_hz
            )
            rb2, fd2 = compute_bistatic_kinematics(
                ent.positions[step], ent.velocities[step], cfg.ioo_position_m, rx2_xy, cfg.ioo_carrier_hz
            )
            rb3, fd3 = compute_bistatic_kinematics(
                ent.positions[step], ent.velocities[step], cfg.ioo_position_m, rx3_xy, cfg.ioo_carrier_hz
            )
            if rng.random() < 0.94:
                raw_rx1.append({"bistatic_range_m": max(0.0, rb1 + rng.normal(0.0, 24.0)), "bistatic_doppler_hz": fd1 + rng.normal(0.0, 2.5)})
            if rng.random() < 0.94:
                raw_rx2.append({"bistatic_range_m": max(0.0, rb2 + rng.normal(0.0, 24.0)), "bistatic_doppler_hz": fd2 + rng.normal(0.0, 2.5)})
            if rng.random() < 0.94:
                raw_rx3.append({"bistatic_range_m": max(0.0, rb3 + rng.normal(0.0, 24.0)), "bistatic_doppler_hz": fd3 + rng.normal(0.0, 2.5)})

        for raw_list in (raw_rx1, raw_rx2, raw_rx3):
            if rng.random() < 0.20:
                raw_list.append(
                    {
                        "bistatic_range_m": float(rng.uniform(400.0, 3200.0)),
                        "bistatic_doppler_hz": float(rng.uniform(-90.0, 90.0)),
                    }
                )

        rng.shuffle(raw_rx1)
        rng.shuffle(raw_rx2)
        rng.shuffle(raw_rx3)
        pcl_dets_rx1, pcl_dets_rx2, pcl_dets_rx3 = deghost_multistatic_pcl(
            raw_rx1, raw_rx2, raw_rx3, cfg.ioo_position_m, rx1_xy, rx2_xy, rx3_xy, cfg.ioo_carrier_hz, cfg.city_size_m
        )

        tracker.update_pcl_bistatic(pcl_dets_rx1, rx_xy_override=rx1_xy)
        tracker.update_pcl_bistatic(pcl_dets_rx2, rx_xy_override=rx2_xy)
        tracker.update_pcl_bistatic(pcl_dets_rx3, rx_xy_override=rx3_xy)
        confirmed = tracker.finalize_step()

        threat_step_positions = [np.asarray(e.positions[step]) for e in entities if e.is_threat]
        for tr in confirmed:
            min_d = min(float(np.linalg.norm(tr.state[:2] - tp)) for tp in threat_step_positions)
            if min_d > 300.0:
                seen_false_track_ids.add(tr.track_id)

        step_errs = []
        for ent in entities:
            if not ent.is_threat:
                continue
            true_p = np.asarray(ent.positions[step])
            if confirmed:
                dists = [float(np.linalg.norm(tr.state[:2] - true_p)) for tr in confirmed]
                best_d = min(dists)
                if best_d < 220.0:
                    entity_step_errors[ent.entity_id].append(best_d)
                    entity_detected_steps[ent.entity_id] += 1
                    step_errs.append(best_d)
        rmse_timeline.append(float(np.sqrt(np.mean(np.square(step_errs)))) if step_errs else float("nan"))
        step_threat_scores.append(step_scores_entry)

    final_confirmed = [tr for tr in tracker.tracks if tr.confirmed]
    threat_final_positions = [np.asarray(e.positions[-1]) for e in entities if e.is_threat]
    for tr in final_confirmed:
        min_dist = min(float(np.linalg.norm(tr.state[:2] - tp)) for tp in threat_final_positions)
        if min_dist > 300.0:
            seen_false_track_ids.add(tr.track_id)
    false_alarm_tracks = len(seen_false_track_ids)

    track_summaries = []
    for tr in final_confirmed:
        track_summaries.append(
            {
                "track_id": tr.track_id,
                "final_xy_m": [round(float(tr.state[0]), 2), round(float(tr.state[1]), 2)],
                "final_vxy_mps": [round(float(tr.state[2]), 2), round(float(tr.state[3]), 2)],
                "speed_mps": round(float(np.hypot(tr.state[2], tr.state[3])), 2),
                "sensor_modes": sorted(list(tr.sensor_modes)),
                "emitter_class": tr.emitter_class,
                "threat_score": round(float(tr.threat_score), 4),
                "ood_score": round(float(tr.ood_score), 4),
                "hits": tr.hits,
                "history_xy": tr.history_xy,
            }
        )

    rmse_by_entity = {
        eid: round(float(np.sqrt(np.mean(np.square(errs)))), 2) if errs else float("nan")
        for eid, errs in entity_step_errors.items()
    }
    all_errs = [e for errs in entity_step_errors.values() for e in errs]
    overall_rmse = round(float(np.sqrt(np.mean(np.square(all_errs)))), 2) if all_errs else float("nan")
    continuity = {
        eid: round(cnt / float(cfg.num_steps), 4)
        for eid, cnt in entity_detected_steps.items()
    }

    assert sample_pcl_frame is not None
    return CitySimulationReport(
        config=cfg,
        entities=entities,
        confirmed_tracks=track_summaries,
        rmse_by_entity_m=rmse_by_entity,
        overall_position_rmse_m=overall_rmse,
        detection_continuity=continuity,
        false_alarm_tracks=false_alarm_tracks,
        avg_dsi_suppression_db=round(float(np.mean(dsi_suppressions)), 2),
        avg_tdoa_error_m=round(float(np.mean(tdoa_errors_m)), 2) if tdoa_errors_m else float("nan"),
        sample_pcl_frame=sample_pcl_frame,
        rmse_timeline_m=rmse_timeline,
        step_threat_scores=step_threat_scores,
        waveform_cfar_stats=wf_cfar_stats,
    )
