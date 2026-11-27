"""Tek basina ONNX AegisWaveFormer v3.3 cikarim, Multi-K fuzyon, conformal ve OOD CLI betigi."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import onnxruntime as ort
from scipy import signal as sp_signal

SIGNAL_CLASSES = [
    "ambient_noise",
    "urban_clutter_5g_wifi",
    "commercial_uav_ofdm",
    "fpv_fhss_control",
    "uav_sar_lfm_radar",
    "aircraft_pulse_doppler",
]
THREAT_CLASS_IDS = {2, 3, 4, 5}
IQ_LENGTH = 1024


def _softplus(x: np.ndarray) -> np.ndarray:
    x64 = np.asarray(x, dtype=np.float64)
    return np.where(x64 > 30.0, x64, np.log1p(np.exp(np.clip(x64, -50.0, 30.0))))


def _noncoherent_iq_burst_stats(iq_burst: np.ndarray, dim: int = 44) -> np.ndarray:
    k_f, _, length = iq_burst.shape
    sqrt_k = float(np.sqrt(max(k_f, 1)))
    x = iq_burst[:, 0, :].astype(np.float64) + 1j * iq_burst[:, 1, :].astype(np.float64)
    win = np.hanning(length)[None, :]
    psd = np.abs(np.fft.fftshift(np.fft.fft(x * win, axis=-1), axes=-1)) ** 2
    psd_avg = np.mean(psd, axis=0) + 1e-12
    psd_norm = psd_avg / float(np.sum(psd_avg))
    mu_p = float(np.mean(psd_avg))
    sd_p = float(np.std(psd_avg))

    sb16_sorted = np.sort(np.sum(psd_norm.reshape(16, length // 16), axis=1))
    spec_cv = (sd_p / mu_p) * sqrt_k
    spec_max_z = (float(np.max(psd_avg)) / mu_p - 1.0) * sqrt_k
    spec_p95_z = (float(np.percentile(psd_avg, 95)) / mu_p - 1.0) * sqrt_k
    spec_ent = float(-np.sum(psd_norm * np.log(psd_norm + 1e-12)) / np.log(length))
    spec_flat = float(np.exp(np.mean(np.log(psd_avg))) / mu_p)
    occ_bw = float(np.mean(psd_avg > (1.0 + 1.2 / sqrt_k) * mu_p))

    p_sort = np.sort(psd_avg)
    top4_z = (float(np.mean(p_sort[-4:])) / mu_p - 1.0) * sqrt_k
    top16_z = (float(np.mean(p_sort[-16:])) / mu_p - 1.0) * sqrt_k
    top64_z = (float(np.mean(p_sort[-64:])) / mu_p - 1.0) * sqrt_k
    bot256_z = (float(np.mean(p_sort[:256])) / mu_p - 1.0) * sqrt_k
    spec_rough = float(np.std(np.diff(psd_avg / mu_p))) * sqrt_k
    r1 = np.mean(x[:, 1:] * np.conj(x[:, :-1]), axis=-1)
    r1_coh = float(np.abs(np.mean(r1))) * sqrt_k
    q4 = length // 4
    center_bw = float(np.mean(psd_avg[q4 : 3 * q4]))
    outer_bw = 0.5 * (float(np.mean(psd_avg[:q4])) + float(np.mean(psd_avg[3 * q4 :])))
    spec_bw_ratio = float(np.log((center_bw + 1e-12) / (outer_bw + 1e-12))) * sqrt_k

    ac_k = np.fft.ifft(np.abs(np.fft.fft(x, n=2 * length, axis=-1)) ** 2, axis=-1)[:, :240]
    ac_k = ac_k / (np.abs(ac_k[:, :1]) + 1e-12)
    ac_sq = np.mean(np.abs(ac_k) ** 2, axis=0)
    ac_coh = np.abs(np.mean(ac_k, axis=0)) * sqrt_k
    ac_32 = float(np.max(ac_sq[31:34]))
    ac_64 = float(np.max(ac_sq[63:66]))
    ac_32_64_ratio = float(np.log((ac_32 + 1e-6) / (ac_64 + 1e-6)))

    pow_t = x.real**2 + x.imag**2
    env_c = pow_t - np.mean(pow_t, axis=-1, keepdims=True)
    eac_k = np.fft.ifft(np.abs(np.fft.fft(env_c, n=2 * length, axis=-1)) ** 2, axis=-1).real[:, :240]
    eac_k = eac_k / (np.abs(eac_k[:, :1]) + 1e-12)
    eac_avg = np.mean(eac_k, axis=0) * sqrt_k
    eac_sq = np.mean(eac_k**2, axis=0)

    papr_avg = float(np.log1p(np.mean(np.max(pow_t, axis=-1) / (np.mean(pow_t, axis=-1) + 1e-12))))
    kurt_avg = float(np.log1p(np.mean(np.mean((pow_t / (np.mean(pow_t, axis=-1, keepdims=True) + 1e-12)) ** 2, axis=-1))))
    burstiness = float(np.mean(np.std(np.mean(pow_t.reshape(k_f, 16, length // 16), axis=-1), axis=-1)))

    base36 = np.concatenate(
        [
            sb16_sorted,
            np.array(
                [
                    spec_cv, spec_max_z, spec_p95_z, spec_ent, spec_flat, occ_bw,
                    float(np.max(ac_sq[1:16])), float(np.max(ac_coh[1:16])),
                    float(np.max(ac_sq[28:70])), ac_32, ac_64,
                    float(np.max(ac_sq[70:140])), float(np.max(ac_sq[140:235])),
                    float(np.max(eac_avg[28:70])), float(np.max(eac_avg[55:135])),
                    float(np.max(eac_avg[135:235])), float(np.max(eac_sq[55:235])),
                    papr_avg, kurt_avg, burstiness,
                ],
                dtype=np.float64,
            ),
        ]
    )
    if dim == 36:
        return np.nan_to_num(base36, nan=0.0, posinf=20.0, neginf=-20.0)
    extra8 = np.array([top4_z, top16_z, top64_z, bot256_z, spec_rough, r1_coh, spec_bw_ratio, ac_32_64_ratio], dtype=np.float64)
    return np.nan_to_num(np.concatenate([base36, extra8]), nan=0.0, posinf=20.0, neginf=-20.0)


# This function converts a complex I/Q window into 2-channel I/Q and 64x64 STFT tensors.
def iq_to_dual_representation(iq: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    iq_c = np.asarray(iq, dtype=np.complex64).ravel()
    if iq_c.shape[0] != IQ_LENGTH:
        raise ValueError(f"Expected {IQ_LENGTH} complex I/Q samples, got {iq_c.shape[0]}")
    rms = float(np.sqrt(np.mean(np.abs(iq_c) ** 2))) + 1e-12
    iq_c = (iq_c / rms).astype(np.complex64)
    iq_2ch = np.stack([iq_c.real, iq_c.imag], axis=0).astype(np.float32)

    _, _, zxx = sp_signal.stft(
        iq_c,
        fs=1.0,
        window="hann",
        nperseg=64,
        noverlap=48,
        nfft=64,
        return_onesided=False,
        boundary="zeros",
        padded=True,
    )
    zxx = np.fft.fftshift(zxx, axes=0)[:, :64]
    mag = np.abs(zxx)
    log_pow = np.log1p((mag**2) * 25.0)
    log_pow = (log_pow - np.mean(log_pow)) / (np.std(log_pow) + 1e-6)

    phase_diff = np.zeros_like(mag, dtype=np.float32)
    cross = zxx[:, 1:] * np.conj(zxx[:, :-1])
    weight = mag[:, 1:] / (np.max(mag) + 1e-6)
    phase_diff[:, 1:] = np.sin(np.angle(cross)) * weight
    phase_diff = (phase_diff - np.mean(phase_diff)) / (np.std(phase_diff) + 1e-6)

    spec_2ch = np.stack([log_pow, phase_diff], axis=0).astype(np.float32)
    return iq_2ch, spec_2ch


# This class provides standalone ONNX, OOD, conformal, and multi-K inference without PyTorch.
class AegisWaveFormerStandalone:

    # This method loads the ONNX session, OOD thresholds, conformal quantile, and multi-K bank.
    def __init__(
        self,
        onnx_path: Path,
        ood_json_path: Path,
        conformal_json_path: Optional[Path] = None,
        multiframe_json_path: Optional[Path] = None,
    ) -> None:
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])

        ood_cfg = json.loads(ood_json_path.read_text(encoding="utf-8"))
        self.means = np.asarray(ood_cfg["means"], dtype=np.float64)
        self.unit_means = self.means / (np.linalg.norm(self.means, axis=1, keepdims=True) + 1e-12)
        self.precision = np.asarray(ood_cfg["precision"], dtype=np.float64)
        self.class_precisions = (
            np.asarray(ood_cfg["class_precisions"], dtype=np.float64) if "class_precisions" in ood_cfg else None
        )
        self.knn_bank = np.asarray(ood_cfg["knn_bank"], dtype=np.float32) if "knn_bank" in ood_cfg else None
        self.all_snr_knn_bank = (
            np.asarray(ood_cfg["all_snr_knn_bank"], dtype=np.float32) if "all_snr_knn_bank" in ood_cfg else None
        )
        self.all_snr_knn_threshold = (
            float(ood_cfg["all_snr_knn_threshold"]) if "all_snr_knn_threshold" in ood_cfg else None
        )
        self.knn_k = int(ood_cfg.get("knn_k", 12))
        self.e_mean = float(ood_cfg["e_mean"])
        self.e_std = float(ood_cfg["e_std"])
        self.m_mean = float(ood_cfg["m_mean"])
        self.m_std = float(ood_cfg["m_std"])
        self.v3_enabled = "c_mean" in ood_cfg and "v_mean" in ood_cfg
        if self.v3_enabled:
            self.c_mean = float(ood_cfg["c_mean"])
            self.c_std = float(ood_cfg["c_std"])
            self.v_mean = float(ood_cfg["v_mean"])
            self.v_std = float(ood_cfg["v_std"])
            w = ood_cfg.get("weights", [0.10, 0.45, 0.30, 0.15])
            self.weights = (float(w[0]), float(w[1]), float(w[2]), float(w[3]))
        else:
            self.weights = (0.20, 0.80, 0.0, 0.0)
        self.temperature = float(ood_cfg.get("temperature", 1.0))
        self.threshold = float(ood_cfg.get("threshold", 1.65))

        self.conformal_q_hat: Optional[float] = None
        if conformal_json_path is not None and conformal_json_path.exists():
            cc = json.loads(conformal_json_path.read_text(encoding="utf-8"))
            self.conformal_q_hat = float(cc.get("all_snr", {}).get("q_hat", 0.95))

        self.mf_bank: Optional[Dict[str, Any]] = None
        if multiframe_json_path is not None and multiframe_json_path.exists():
            raw_mf = json.loads(multiframe_json_path.read_text(encoding="utf-8"))
            if raw_mf.get("format") == "multi_k_v3_2" and "calibrators" in raw_mf:
                self.mf_bank = raw_mf
            else:
                k_leg = str(int(raw_mf.get("k_frames", 8)))
                self.mf_bank = {
                    "format": "legacy_single_k",
                    "base_temperature": float(raw_mf.get("base_temperature", self.temperature)),
                    "class_marginals": raw_mf.get("class_marginals"),
                    "calibrators": {k_leg: raw_mf},
                }

    def _knn_dist(self, emb64: np.ndarray, bank: np.ndarray) -> np.ndarray:
        emb_u = (emb64 / (np.linalg.norm(emb64, axis=1, keepdims=True) + 1e-12)).astype(np.float32)
        k = min(self.knn_k, len(bank) - 2)
        sims = emb_u @ bank.T
        part = np.partition(sims, sims.shape[1] - k, axis=1)[:, -k:]
        return (1.0 - np.mean(part, axis=1)).astype(np.float64)

    # This method computes probabilities, vacuity, and SNR-aware OOD flags from logits and embeddings.
    def _score_batch(self, logits: np.ndarray, emb: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        t = max(self.temperature, 1e-4)
        z = logits.astype(np.float64) / t
        z_shift = z - np.max(z, axis=1, keepdims=True)
        e_z = np.exp(z_shift)
        probs = (e_z / (np.sum(e_z, axis=1, keepdims=True) + 1e-12)).astype(np.float32)

        lse = np.max(z, axis=1) + np.log(np.sum(np.exp(z_shift), axis=1) + 1e-12)
        free_energy = -t * lse

        alpha = _softplus(z) + 1.0
        vacuity = (float(z.shape[1]) / (np.sum(alpha, axis=1) + 1e-12)).astype(np.float32)

        emb64 = emb.astype(np.float64)
        m_dists = []
        for c, mu in enumerate(self.means):
            diff = emb64 - mu[None, :]
            prec = self.class_precisions[c] if self.class_precisions is not None else self.precision
            d2 = np.sum((diff @ prec) * diff, axis=1)
            m_dists.append(np.sqrt(np.maximum(d2, 0.0)))
        m_min = np.min(np.stack(m_dists, axis=1), axis=1)

        ez = (free_energy - self.e_mean) / self.e_std
        mz = (m_min - self.m_mean) / self.m_std
        if not self.v3_enabled:
            ood_s = (0.20 * ez + 0.80 * mz).astype(np.float32)
        else:
            if self.knn_bank is not None and len(self.knn_bank) >= self.knn_k:
                c_min = self._knn_dist(emb64, self.knn_bank)
            else:
                emb_u = emb64 / (np.linalg.norm(emb64, axis=1, keepdims=True) + 1e-12)
                c_min = 1.0 - np.max(emb_u @ self.unit_means.T, axis=1)
            cz = (c_min - self.c_mean) / self.c_std
            vz = (vacuity.astype(np.float64) - self.v_mean) / self.v_std
            we, wm, wc, wv = self.weights
            ood_s = (we * ez + wm * mz + wc * cz + wv * vz).astype(np.float32)

        is_ood = ood_s >= self.threshold
        if self.all_snr_knn_bank is not None and self.all_snr_knn_threshold is not None:
            d_all = self._knn_dist(emb64, self.all_snr_knn_bank)
            is_ood = is_ood & (d_all >= self.all_snr_knn_threshold)
        return probs, vacuity, ood_s, is_ood

    def _format_result(
        self,
        probs: np.ndarray,
        vacuity: float,
        ood_score: float,
        is_ood: bool,
        latency_ms: float,
        n_frames: int,
    ) -> Dict[str, Any]:
        pred_idx = int(np.argmax(probs))
        conformal_set = None
        abstain = bool(is_ood)
        if self.conformal_q_hat is not None:
            mask = (1.0 - probs) <= (self.conformal_q_hat + 1e-12)
            conformal_set = [SIGNAL_CLASSES[i] for i in range(len(SIGNAL_CLASSES)) if mask[i]]
            abstain = bool(is_ood or len(conformal_set) != 1)
        return {
            "predicted_class": "UNKNOWN_OOD_THREAT" if is_ood else SIGNAL_CLASSES[pred_idx],
            "closed_set_class": SIGNAL_CLASSES[pred_idx],
            "n_frames_fused": n_frames,
            "confidence": round(float(probs[pred_idx]), 4),
            "evidential_vacuity": round(float(vacuity), 4),
            "threat_probability": round(float(sum(probs[i] for i in THREAT_CLASS_IDS)), 4),
            "ood_score": round(float(ood_score), 4),
            "ood_threshold": round(self.threshold, 4),
            "is_ood_anomaly": bool(is_ood),
            "conformal_set": conformal_set,
            "abstain_recommended": abstain,
            "onnx_latency_ms": round(latency_ms, 3),
            "probabilities": {cls: round(float(p), 4) for cls, p in zip(SIGNAL_CLASSES, probs)},
        }

    # This method runs full single-window classification and OOD prediction on 1024 I/Q samples.
    def predict(self, iq_complex: np.ndarray) -> Dict[str, Any]:
        iq_2ch, spec_2ch = iq_to_dual_representation(iq_complex)
        feed = {"iq": iq_2ch[None, ...], "spec": spec_2ch[None, ...]}
        t0 = time.perf_counter()
        logits, emb = self.session.run(["logits", "embedding"], feed)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        probs, vac, ood_s, is_ood = self._score_batch(logits, emb)
        return self._format_result(probs[0], float(vac[0]), float(ood_s[0]), bool(is_ood[0]), latency_ms, n_frames=1)

    # This method fuses K consecutive windows via Bayesian + pure-NumPy MLP calibration.
    def predict_burst(self, iq_windows: List[np.ndarray]) -> Dict[str, Any]:
        k = len(iq_windows)
        if k == 1:
            return self.predict(iq_windows[0])
        iq_list, sp_list = [], []
        for w in iq_windows:
            i2, s2 = iq_to_dual_representation(w)
            iq_list.append(i2)
            sp_list.append(s2)
        iq_b = np.stack(iq_list, axis=0)
        feed = {"iq": iq_b, "spec": np.stack(sp_list, axis=0)}
        t0 = time.perf_counter()
        logits, emb = self.session.run(["logits", "embedding"], feed)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        probs_k, vac_k, ood_k, is_ood_k = self._score_batch(logits, emb)
        w_k = np.clip(1.0 - 0.75 * vac_k, 0.25, 1.0)
        w_k = w_k / (float(np.mean(w_k)) + 1e-8)
        log_p = np.sum(np.log(np.clip(probs_k, 1e-8, 1.0)) * w_k[:, None], axis=0)

        cal_cfg: Optional[Dict[str, Any]] = None
        marg_raw = None
        if self.mf_bank is not None:
            marg_raw = self.mf_bank.get("class_marginals")
            cal_cfg = self.mf_bank.get("calibrators", {}).get(str(k))
            if cal_cfg is not None and cal_cfg.get("class_marginals") is not None:
                marg_raw = cal_cfg["class_marginals"]

        if marg_raw is not None:
            marg = np.clip(np.asarray(marg_raw, dtype=np.float64), 1e-4, 1.0)
            marg = marg / float(np.sum(marg))
            log_p = log_p - float(k - 1) * np.log(marg)
        log_p -= float(np.max(log_p))
        e_p = np.exp(log_p)
        bayes_probs = (e_p / (float(np.sum(e_p)) + 1e-12)).astype(np.float32)
        mean_max_p = float(np.mean(np.max(probs_k, axis=1)))

        if cal_cfg is not None:
            bayes_logp = np.log(np.clip(bayes_probs, 1e-6, 1.0))
            mean_lg = np.mean(logits, axis=0)
            max_lg = np.max(logits, axis=0)
            std_lg = np.std(logits, axis=0)
            mean_p = np.mean(probs_k, axis=0)
            max_p = np.max(probs_k, axis=0)
            log_mean_p = np.log(np.clip(mean_p, 1e-4, 1.0))
            mean_vac = np.array([float(np.mean(vac_k))], dtype=np.float64)
            parts: List[np.ndarray] = [bayes_logp, mean_lg, max_lg, std_lg, mean_p, max_p, log_mean_p, mean_vac]
            if cal_cfg.get("uses_emb", False):
                parts.append(np.mean(emb.astype(np.float64), axis=0))
            mu = np.asarray(cal_cfg["scaler_mean"], dtype=np.float64)
            sd = np.asarray(cal_cfg["scaler_std"], dtype=np.float64)
            cur_dim = sum(len(p) for p in parts)
            if len(mu) == cur_dim + 44:
                parts.append(_noncoherent_iq_burst_stats(iq_b, dim=44))
            elif len(mu) == cur_dim + 36:
                parts.append(_noncoherent_iq_burst_stats(iq_b, dim=36))
            feat = np.concatenate(parts).astype(np.float64)
            if len(feat) == len(mu):
                xs = (feat - mu) / sd
                if cal_cfg.get("model_type") == "mlp_bag" and "bag_nets" in cal_cfg:
                    z_acc = None
                    for net in cal_cfg["bag_nets"]:
                        h = xs
                        for l_i, layer in enumerate(net):
                            h = h @ np.asarray(layer["w"], dtype=np.float64) + np.asarray(layer["b"], dtype=np.float64)
                            if l_i < len(net) - 1:
                                h = np.maximum(0.0, h)
                        z_acc = h if z_acc is None else (z_acc + h)
                    z_f = z_acc / float(len(cal_cfg["bag_nets"]))
                elif cal_cfg.get("model_type") == "mlp" and "w1" in cal_cfg:
                    w1 = np.asarray(cal_cfg["w1"], dtype=np.float64)
                    b1 = np.asarray(cal_cfg["b1"], dtype=np.float64)
                    w2 = np.asarray(cal_cfg["w2"], dtype=np.float64)
                    b2 = np.asarray(cal_cfg["b2"], dtype=np.float64)
                    h = np.maximum(0.0, xs @ w1 + b1)
                    z_f = h @ w2 + b2
                else:
                    coef = np.asarray(cal_cfg["coef"], dtype=np.float64)
                    bias = np.asarray(cal_cfg["intercept"], dtype=np.float64)
                    z_f = xs @ coef.T + bias
                out_t = max(float(cal_cfg.get("out_temperature", 1.0)), 1e-4)
                z_f = z_f / out_t
                z_f -= float(np.max(z_f))
                e_f = np.exp(z_f)
                cal_probs = (e_f / (float(np.sum(e_f)) + 1e-12)).astype(np.float32)
                if float(np.max(bayes_probs)) >= 0.98 and mean_max_p >= 0.72:
                    fused_probs = (0.90 * bayes_probs + 0.10 * cal_probs).astype(np.float32)
                else:
                    fused_probs = cal_probs
            else:
                fused_probs = bayes_probs
        else:
            fused_probs = bayes_probs

        ev_k = _softplus(logits.astype(np.float64) / max(self.temperature, 1e-4))
        alpha_f = 1.0 + np.sum(ev_k, axis=0)
        fused_vac = float(len(SIGNAL_CLASSES) / (np.sum(alpha_f) + 1e-12))
        fused_ood = float(0.75 * np.mean(ood_k) + 0.25 * np.max(ood_k))
        if self.all_snr_knn_bank is not None and self.all_snr_knn_threshold is not None:
            fused_is_ood = bool((fused_ood >= self.threshold) and (float(np.mean(is_ood_k)) >= 0.5))
        else:
            fused_is_ood = bool(fused_ood >= self.threshold)
        return self._format_result(fused_probs, fused_vac, fused_ood, fused_is_ood, latency_ms, n_frames=k)


def _load_predictor(base_dir: Path, model_variant: str = "fp32") -> Tuple[AegisWaveFormerStandalone, str]:
    name_map = {
        "fp32": "AegisWaveFormer.onnx",
        "int8": "AegisWaveFormer_int8.onnx",
        "ens2": "AegisWaveFormer_ens2.onnx",
    }
    onnx_name = name_map[model_variant]
    ood_name = (
        "ood_detector_ens2.json"
        if (model_variant == "ens2" and (base_dir / "models" / "ood_detector_ens2.json").exists())
        else "ood_detector.json"
    )
    conf_p = base_dir / "models" / "conformal_calibrator.json"
    mf_p = base_dir / "models" / "multiframe_calibrator.json"
    predictor = AegisWaveFormerStandalone(
        base_dir / "models" / onnx_name,
        base_dir / "models" / ood_name,
        conformal_json_path=conf_p if conf_p.exists() else None,
        multiframe_json_path=mf_p if mf_p.exists() else None,
    )
    return predictor, onnx_name


# This function loads and validates I/Q windows from an external .npy or .npz file.
def _load_iq_input(input_path: Path) -> List[np.ndarray]:
    if input_path.suffix.lower() == ".npz":
        with np.load(input_path) as data:
            key = "iq" if "iq" in data.files else data.files[0]
            arr = np.asarray(data[key])
    else:
        arr = np.asarray(np.load(input_path))

    if np.iscomplexobj(arr):
        if arr.ndim == 1 and arr.shape[0] == IQ_LENGTH:
            return [arr.astype(np.complex64)]
        if arr.ndim == 2 and arr.shape[1] == IQ_LENGTH:
            return [arr[i].astype(np.complex64) for i in range(arr.shape[0])]
    else:
        if arr.ndim == 2 and arr.shape == (2, IQ_LENGTH):
            return [(arr[0] + 1j * arr[1]).astype(np.complex64)]
        if arr.ndim == 3 and arr.shape[1:] == (2, IQ_LENGTH):
            return [(arr[i, 0] + 1j * arr[i, 1]).astype(np.complex64) for i in range(arr.shape[0])]
    raise ValueError(
        f"Unsupported IQ shape/dtype {arr.shape} ({arr.dtype}); expected complex ({IQ_LENGTH},)/(K,{IQ_LENGTH}) "
        f"or real (2,{IQ_LENGTH})/(K,2,{IQ_LENGTH})."
    )


def _self_test(base_dir: Path, model_variant: str = "fp32", n_frames: int = 8) -> None:
    predictor, onnx_name = _load_predictor(base_dir, model_variant=model_variant)
    rng = np.random.default_rng(2026)
    t = np.arange(IQ_LENGTH, dtype=np.float64)

    def _make_pulsed_sar(snr_db: float) -> np.ndarray:
        pri, pw = 160, 64
        tp = np.arange(pw, dtype=np.float64) - (pw - 1) / 2.0
        win = sp_signal.windows.tukey(pw, alpha=0.25)
        pulse = win * np.exp(1j * 2.0 * np.pi * (0.04 * tp + 0.5 * (0.34 / pw) * (tp**2)))
        clean = np.zeros(IQ_LENGTH, dtype=np.complex128)
        pos = int(rng.integers(0, pri))
        p_idx = 0
        while pos < IQ_LENGTH:
            end = min(IQ_LENGTH, pos + pw)
            clean[pos:end] += pulse[: end - pos] * np.exp(1j * 0.12 * p_idx)
            pos += pri
            p_idx += 1
        clean /= np.sqrt(np.mean(np.abs(clean) ** 2)) + 1e-12
        noise = (rng.standard_normal(IQ_LENGTH) + 1j * rng.standard_normal(IQ_LENGTH)) / np.sqrt(2.0)
        return (clean * np.sqrt(10.0 ** (snr_db / 10.0)) + noise).astype(np.complex64)

    sar_hi = _make_pulsed_sar(6.0)
    sar_low_burst = [_make_pulsed_sar(-10.0) for _ in range(n_frames)]
    inst_f = 0.28 * np.sin(2.0 * np.pi * t / 140.0)
    jammer = np.exp(1j * 2.0 * np.pi * np.cumsum(inst_f))
    noise2 = (rng.standard_normal(IQ_LENGTH) + 1j * rng.standard_normal(IQ_LENGTH)) / np.sqrt(2.0)
    ood_sig = (jammer * np.sqrt(10**0.8) + noise2).astype(np.complex64)

    _ = predictor.predict(sar_hi)
    res_sar = predictor.predict(sar_hi)
    res_low_k1 = predictor.predict(sar_low_burst[0])
    res_low_kn = predictor.predict_burst(sar_low_burst)
    res_ood = predictor.predict(ood_sig)
    print(f"[Standalone v3.3 Self-Test ({onnx_name})]")
    print("  1) LFM SAR (+6 dB, K=1)    :", json.dumps(res_sar, ensure_ascii=False))
    print("  2) LFM SAR (-10 dB, K=1)   :", json.dumps(res_low_k1, ensure_ascii=False))
    print(f"  3) LFM SAR (-10 dB, K={n_frames})   :", json.dumps(res_low_kn, ensure_ascii=False))
    print("  4) Unseen FMCW (+8 dB, OOD):", json.dumps(res_ood, ensure_ascii=False))


def main() -> None:
    parser = argparse.ArgumentParser(description="Standalone AegisWaveFormer v3.3 ONNX Inference")
    parser.add_argument("--int8", action="store_true", help="Use AegisWaveFormer_int8.onnx")
    parser.add_argument("--ensemble", action="store_true", help="Use AegisWaveFormer_ens2.onnx lightweight 2-seed ensemble")
    parser.add_argument("--multiframe", type=int, default=8, help="Number of consecutive frames for low-SNR fusion test")
    parser.add_argument(
        "--input",
        type=Path,
        default=None,
        help="Optional .npy/.npz file with complex (1024,)/(K,1024) or 2-channel (2,1024)/(K,2,1024) IQ data",
    )
    args = parser.parse_args()
    base_dir = Path(__file__).resolve().parent
    variant = "ens2" if args.ensemble else ("int8" if args.int8 else "fp32")
    if args.input is not None:
        predictor, _ = _load_predictor(base_dir, model_variant=variant)
        windows = _load_iq_input(args.input)
        res = predictor.predict(windows[0]) if len(windows) == 1 else predictor.predict_burst(windows)
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return
    _self_test(base_dir, model_variant=variant, n_frames=max(1, args.multiframe))


if __name__ == "__main__":
    main()
