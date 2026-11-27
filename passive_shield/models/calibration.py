"""Sicaklik olcekleme, Split Conformal, SNR-duyarli k-NN/Mahalanobis OOD ve Multi-K saf-NumPy MLP fuzyon modulu."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score, roc_curve

from passive_shield.config import (
    BENIGN_CLASS_IDS,
    CRITICAL_RADAR_THREAT_IDS,
    EVAL_SNR_LEVELS_DB,
    SIGNAL_CLASSES,
    THREAT_CLASS_IDS,
)


def softmax_np(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    z = logits / max(float(temperature), 1e-4)
    z = z - np.max(z, axis=1, keepdims=True)
    e = np.exp(z)
    return e / (np.sum(e, axis=1, keepdims=True) + 1e-12)


def softplus_np(x: np.ndarray) -> np.ndarray:
    x64 = np.asarray(x, dtype=np.float64)
    return np.where(x64 > 30.0, x64, np.log1p(np.exp(np.clip(x64, -50.0, 30.0))))


def evidential_dirichlet_from_logits(
    logits: np.ndarray,
    temperature: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    z = np.asarray(logits, dtype=np.float64) / max(float(temperature), 1e-4)
    evidence = softplus_np(z)
    alpha = evidence + 1.0
    strength = np.sum(alpha, axis=1, keepdims=True) + 1e-12
    probs = (alpha / strength).astype(np.float32)
    vacuity = (float(z.shape[1]) / strength.squeeze(1)).astype(np.float32)
    return alpha.astype(np.float32), probs, vacuity


# This function finds the scalar temperature that minimizes validation NLL loss.
def fit_temperature(val_logits: np.ndarray, val_labels: np.ndarray) -> float:

    def nll(t: float) -> float:
        probs = softmax_np(val_logits, temperature=t)
        p_true = np.clip(probs[np.arange(len(val_labels)), val_labels], 1e-12, 1.0)
        return float(-np.mean(np.log(p_true)))

    res = minimize_scalar(nll, bounds=(0.2, 6.0), method="bounded")
    return float(res.x)


# This function computes Expected Calibration Error (ECE) across 15 confidence bins.
def compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> float:
    conf = np.max(probs, axis=1)
    preds = np.argmax(probs, axis=1)
    acc = (preds == labels).astype(np.float64)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = float(len(labels))
    for i in range(n_bins):
        mask = (conf > bins[i]) & (conf <= bins[i + 1]) if i > 0 else (conf >= bins[i]) & (conf <= bins[i + 1])
        cnt = int(np.sum(mask))
        if cnt > 0:
            ece += (cnt / n) * abs(float(np.mean(acc[mask])) - float(np.mean(conf[mask])))
    return float(ece)


# This function computes Helmholtz free-energy OOD scores from model logits.
def free_energy_ood_score(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    t = max(float(temperature), 1e-4)
    z = logits / t
    m = np.max(z, axis=1, keepdims=True)
    lse = m.squeeze(1) + np.log(np.sum(np.exp(z - m), axis=1) + 1e-12)
    return (-t * lse).astype(np.float32)


# This class implements a 4-signal (Energy, Mahalanobis, k-NN, Vacuity) SNR-aware OOD detector.
class CosinePrototypeOOD:

    def __init__(
        self,
        shrink: float = 0.08,
        weights: Optional[Tuple[float, float, float, float]] = None,
        knn_k: int = 12,
    ) -> None:
        self.shrink = shrink
        self.knn_k = int(knn_k)
        self.weights: Tuple[float, float, float, float] = weights if weights is not None else (0.10, 0.45, 0.30, 0.15)
        self.means: Optional[np.ndarray] = None
        self.unit_means: Optional[np.ndarray] = None
        self.precision: Optional[np.ndarray] = None
        self.class_precisions: Optional[np.ndarray] = None
        self.knn_bank: Optional[np.ndarray] = None
        self.all_snr_knn_bank: Optional[np.ndarray] = None
        self.all_snr_knn_threshold: Optional[float] = None
        self.e_mean: float = 0.0
        self.e_std: float = 1.0
        self.m_mean: float = 0.0
        self.m_std: float = 1.0
        self.c_mean: float = 0.0
        self.c_std: float = 1.0
        self.v_mean: float = 0.0
        self.v_std: float = 1.0
        self.v3_enabled: bool = True
        self.temperature: float = 1.0
        self.threshold: float = 1.65

    # This method fits class means, covariances, k-NN banks, and z-score thresholds.
    def fit(
        self,
        embeddings: np.ndarray,
        labels: np.ndarray,
        logits: np.ndarray,
        temperature: float = 1.0,
        target_id_percentile: float = 95.0,
        all_snr_embeddings: Optional[np.ndarray] = None,
        all_snr_labels: Optional[np.ndarray] = None,
        all_snr_percentile: float = 97.5,
    ) -> "CosinePrototypeOOD":
        emb = np.asarray(embeddings, dtype=np.float64)
        self.temperature = float(temperature)
        self.v3_enabled = True
        classes = sorted(np.unique(labels).tolist())
        means = []
        centered_parts = []
        per_class_pts = []
        for c in classes:
            pts = emb[labels == c]
            mu = np.mean(pts, axis=0)
            means.append(mu)
            centered_parts.append(pts - mu[None, :])
            per_class_pts.append(pts - mu[None, :])
        self.means = np.stack(means, axis=0)
        norms = np.linalg.norm(self.means, axis=1, keepdims=True) + 1e-12
        self.unit_means = self.means / norms

        centered = np.concatenate(centered_parts, axis=0)
        cov_tied = (centered.T @ centered) / max(float(len(centered)), 1.0)
        diag_scale = float(np.trace(cov_tied) / max(cov_tied.shape[0], 1))
        eye = np.eye(cov_tied.shape[0], dtype=np.float64)
        cov_reg = (1.0 - self.shrink) * cov_tied + self.shrink * max(diag_scale, 1e-4) * eye
        self.precision = np.linalg.inv(cov_reg)

        cls_precs = []
        for pts_c in per_class_pts:
            if len(pts_c) >= max(16, cov_tied.shape[0] // 2):
                cov_c = (pts_c.T @ pts_c) / float(len(pts_c))
                cov_c_reg = 0.55 * cov_c + 0.35 * cov_tied + 0.10 * max(diag_scale, 1e-4) * eye
                cls_precs.append(np.linalg.inv(cov_c_reg))
            else:
                cls_precs.append(self.precision.copy())
        self.class_precisions = np.stack(cls_precs, axis=0)

        bank_parts = []
        per_cls_cap = max(10, 600 // max(len(classes), 1))
        for c in classes:
            pts = emb[labels == c]
            if len(pts) > per_cls_cap:
                step = max(1, len(pts) // per_cls_cap)
                pts = pts[::step][:per_cls_cap]
            bank_parts.append(pts)
        bank_raw = np.concatenate(bank_parts, axis=0)
        self.knn_bank = (bank_raw / (np.linalg.norm(bank_raw, axis=1, keepdims=True) + 1e-12)).astype(np.float32)

        if all_snr_embeddings is not None and all_snr_labels is not None and len(all_snr_embeddings) >= self.knn_k * 2:
            emb_all = np.asarray(all_snr_embeddings, dtype=np.float64)
            all_parts = []
            per_cls_all = max(16, 720 // max(len(classes), 1))
            for c in classes:
                pts_a = emb_all[all_snr_labels == c]
                if len(pts_a) > per_cls_all:
                    step = max(1, len(pts_a) // per_cls_all)
                    pts_a = pts_a[::step][:per_cls_all]
                if len(pts_a) > 0:
                    all_parts.append(pts_a)
            bank_all = np.concatenate(all_parts, axis=0)
            self.all_snr_knn_bank = (
                bank_all / (np.linalg.norm(bank_all, axis=1, keepdims=True) + 1e-12)
            ).astype(np.float32)
            d_all = self._knn_dist_against_bank(emb_all, self.all_snr_knn_bank, skip_self=True)
            self.all_snr_knn_threshold = float(np.percentile(d_all, all_snr_percentile))
        else:
            self.all_snr_knn_bank = None
            self.all_snr_knn_threshold = None

        e_scores = free_energy_ood_score(logits, temperature=self.temperature)
        m_scores = self._mahalanobis_min(emb)
        c_scores = self._knn_or_cosine_dist(emb)
        _, _, v_scores = evidential_dirichlet_from_logits(logits, temperature=self.temperature)

        self.e_mean, self.e_std = float(np.mean(e_scores)), float(np.std(e_scores) + 1e-6)
        self.m_mean, self.m_std = float(np.mean(m_scores)), float(np.std(m_scores) + 1e-6)
        self.c_mean, self.c_std = float(np.mean(c_scores)), float(np.std(c_scores) + 1e-6)
        self.v_mean, self.v_std = float(np.mean(v_scores)), float(np.std(v_scores) + 1e-6)

        fit_combined = self.score(emb, logits, temperature=self.temperature)
        if len(fit_combined) >= 20:
            self.threshold = float(np.percentile(fit_combined, target_id_percentile))
        else:
            self.threshold = 1.65
        return self

    def _mahalanobis_min(self, emb: np.ndarray) -> np.ndarray:
        assert self.means is not None and self.precision is not None
        dists = []
        for c in range(self.means.shape[0]):
            diff = emb - self.means[c][None, :]
            prec = self.class_precisions[c] if self.class_precisions is not None else self.precision
            d2 = np.sum((diff @ prec) * diff, axis=1)
            dists.append(np.sqrt(np.maximum(d2, 0.0)))
        return np.min(np.stack(dists, axis=1), axis=1).astype(np.float32)

    def _knn_dist_against_bank(self, emb: np.ndarray, bank: np.ndarray, skip_self: bool = False) -> np.ndarray:
        emb_u = (emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-12)).astype(np.float32)
        k = min(self.knn_k, len(bank) - 2)
        k_eff = k + 1 if skip_self and len(bank) > k + 1 else k
        out = np.empty(len(emb_u), dtype=np.float32)
        bank_t = bank.T
        for s in range(0, len(emb_u), 2048):
            sims = emb_u[s : s + 2048] @ bank_t
            part = np.partition(sims, sims.shape[1] - k_eff, axis=1)[:, -k_eff:]
            if skip_self and k_eff > k:
                part = np.sort(part, axis=1)[:, :-1]
            out[s : s + 2048] = 1.0 - np.mean(part, axis=1)
        return out

    def _knn_or_cosine_dist(self, emb: np.ndarray) -> np.ndarray:
        assert self.means is not None
        if self.knn_bank is not None and len(self.knn_bank) >= self.knn_k:
            return self._knn_dist_against_bank(emb, self.knn_bank, skip_self=False)
        emb_u = (emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-12)).astype(np.float64)
        if self.unit_means is None:
            self.unit_means = self.means / (np.linalg.norm(self.means, axis=1, keepdims=True) + 1e-12)
        sims = emb_u @ self.unit_means.T
        return (1.0 - np.max(sims, axis=1)).astype(np.float32)

    # This method computes cosine distance against the all-SNR in-distribution embedding bank.
    def all_snr_knn_distance(self, embeddings: np.ndarray) -> Optional[np.ndarray]:
        if self.all_snr_knn_bank is None or len(self.all_snr_knn_bank) < self.knn_k:
            return None
        return self._knn_dist_against_bank(np.asarray(embeddings, dtype=np.float64), self.all_snr_knn_bank, skip_self=False)

    # This method applies a dual-threshold SNR-aware OOD gate to curb low-SNR false alarms.
    def is_ood_snr_aware(
        self,
        embeddings: np.ndarray,
        logits: np.ndarray,
        temperature: Optional[float] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        scores = self.score(embeddings, logits, temperature=temperature)
        flags = scores >= self.threshold
        if self.all_snr_knn_bank is not None and self.all_snr_knn_threshold is not None:
            d_all = self.all_snr_knn_distance(embeddings)
            if d_all is not None:
                flags = flags & (d_all >= self.all_snr_knn_threshold)
        return flags, scores

    # This method returns the weighted z-score composite OOD anomaly score across 4 signals.
    def score(self, embeddings: np.ndarray, logits: np.ndarray, temperature: Optional[float] = None) -> np.ndarray:
        t = self.temperature if temperature is None else float(temperature)
        emb = np.asarray(embeddings, dtype=np.float64)
        e_z = (free_energy_ood_score(logits, t) - self.e_mean) / self.e_std
        m_z = (self._mahalanobis_min(emb) - self.m_mean) / self.m_std
        if not self.v3_enabled:
            return (0.20 * e_z + 0.80 * m_z).astype(np.float32)
        c_z = (self._knn_or_cosine_dist(emb) - self.c_mean) / self.c_std
        _, _, vac = evidential_dirichlet_from_logits(logits, temperature=t)
        v_z = (vac - self.v_mean) / self.v_std
        we, wm, wc, wv = self.weights
        return (we * e_z + wm * m_z + wc * c_z + wv * v_z).astype(np.float32)

    def to_dict(self) -> Dict[str, Any]:
        assert self.means is not None and self.precision is not None
        out: Dict[str, Any] = {
            "version": "v3" if self.v3_enabled else "v2",
            "shrink": float(self.shrink),
            "knn_k": int(self.knn_k),
            "weights": [float(w) for w in self.weights],
            "means": self.means.tolist(),
            "precision": self.precision.tolist(),
            "e_mean": float(self.e_mean),
            "e_std": float(self.e_std),
            "m_mean": float(self.m_mean),
            "m_std": float(self.m_std),
            "c_mean": float(self.c_mean),
            "c_std": float(self.c_std),
            "v_mean": float(self.v_mean),
            "v_std": float(self.v_std),
            "temperature": float(self.temperature),
            "threshold": float(self.threshold),
        }
        if self.class_precisions is not None:
            out["class_precisions"] = np.round(self.class_precisions, 5).tolist()
        if self.knn_bank is not None:
            out["knn_bank"] = np.round(self.knn_bank, 4).tolist()
        if self.all_snr_knn_bank is not None and self.all_snr_knn_threshold is not None:
            out["all_snr_knn_bank"] = np.round(self.all_snr_knn_bank, 4).tolist()
            out["all_snr_knn_threshold"] = float(self.all_snr_knn_threshold)
        return out

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "CosinePrototypeOOD":
        has_v3 = "c_mean" in data and "v_mean" in data
        w_raw = data.get("weights", [0.10, 0.45, 0.30, 0.15])
        obj = cls(
            shrink=float(data.get("shrink", 0.08)),
            weights=(float(w_raw[0]), float(w_raw[1]), float(w_raw[2]), float(w_raw[3])),
            knn_k=int(data.get("knn_k", 12)),
        )
        obj.means = np.asarray(data["means"], dtype=np.float64)
        obj.unit_means = obj.means / (np.linalg.norm(obj.means, axis=1, keepdims=True) + 1e-12)
        obj.precision = np.asarray(data["precision"], dtype=np.float64)
        if "class_precisions" in data:
            obj.class_precisions = np.asarray(data["class_precisions"], dtype=np.float64)
        if "knn_bank" in data:
            obj.knn_bank = np.asarray(data["knn_bank"], dtype=np.float32)
        if "all_snr_knn_bank" in data and "all_snr_knn_threshold" in data:
            obj.all_snr_knn_bank = np.asarray(data["all_snr_knn_bank"], dtype=np.float32)
            obj.all_snr_knn_threshold = float(data["all_snr_knn_threshold"])
        obj.e_mean = float(data["e_mean"])
        obj.e_std = float(data["e_std"])
        obj.m_mean = float(data["m_mean"])
        obj.m_std = float(data["m_std"])
        obj.v3_enabled = has_v3
        if has_v3:
            obj.c_mean = float(data["c_mean"])
            obj.c_std = float(data["c_std"])
            obj.v_mean = float(data["v_mean"])
            obj.v_std = float(data["v_std"])
        obj.temperature = float(data.get("temperature", 1.0))
        obj.threshold = float(data.get("threshold", 1.65))
        return obj

    def save(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), separators=(",", ":")), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: Path) -> "CosinePrototypeOOD":
        return cls.from_dict(json.loads(path.read_text(encoding="utf-8")))


# This class fuses logits across K consecutive windows via uncertainty-weighted Bayesian pooling.
class TemporalEvidenceFuser:

    # This method combines evidence from K frames into a single burst probability distribution.
    @staticmethod
    def fuse_burst_logits(
        logits_seq: np.ndarray,
        temperature: float = 1.0,
        ood_seq: Optional[np.ndarray] = None,
        use_vacuity_weighting: bool = True,
        class_marginals: Optional[np.ndarray] = None,
    ) -> Dict[str, np.ndarray]:
        n_bursts, k_frames, n_classes = logits_seq.shape
        flat_logits = logits_seq.reshape(n_bursts * k_frames, n_classes)
        frame_probs = softmax_np(flat_logits, temperature=temperature).reshape(n_bursts, k_frames, n_classes)
        alpha_flat, _, vac_flat = evidential_dirichlet_from_logits(flat_logits, temperature=temperature)
        vac = vac_flat.reshape(n_bursts, k_frames)
        ev = (alpha_flat - 1.0).reshape(n_bursts, k_frames, n_classes)

        log_p = np.log(np.clip(frame_probs, 1e-8, 1.0))
        if use_vacuity_weighting:
            w = np.clip(1.0 - 0.75 * vac, 0.25, 1.0)
            w = w / (np.mean(w, axis=1, keepdims=True) + 1e-8)
            fused_log = np.sum(log_p * w[:, :, None], axis=1)
        else:
            fused_log = np.sum(log_p, axis=1)

        if k_frames > 1 and class_marginals is not None:
            marg = np.clip(np.asarray(class_marginals, dtype=np.float64), 1e-4, 1.0)
            marg = marg / np.sum(marg)
            fused_log = fused_log - float(k_frames - 1) * np.log(marg)[None, :]

        fused_log = fused_log - np.max(fused_log, axis=1, keepdims=True)
        out_t = max(float(getattr(TemporalEvidenceFuser, "_temp_override", 1.0)), 1e-4)
        e_f = np.exp(fused_log / out_t)
        fused_probs = (e_f / (np.sum(e_f, axis=1, keepdims=True) + 1e-12)).astype(np.float32)

        alpha_fused = 1.0 + np.sum(ev, axis=1)
        fused_vacuity = (float(n_classes) / (np.sum(alpha_fused, axis=1) + 1e-12)).astype(np.float32)

        out: Dict[str, np.ndarray] = {
            "logits": fused_log.astype(np.float32),
            "probs": fused_probs,
            "preds": np.argmax(fused_probs, axis=1).astype(np.int64),
            "vacuity": fused_vacuity,
        }
        if ood_seq is not None:
            out["ood_score"] = (0.75 * np.mean(ood_seq, axis=1) + 0.25 * np.max(ood_seq, axis=1)).astype(np.float32)
        return out


# This class calibrates Bayesian summaries, embeddings, and PSD stats with an MLP for a given K.
class MultiFrameEvidenceCalibrator:

    def __init__(self, c_reg: float = 0.25, hidden_dim: int = 64, use_mlp: bool = True) -> None:
        self.c_reg = float(c_reg)
        self.hidden_dim = int(hidden_dim)
        self.use_mlp = bool(use_mlp)
        self.k_frames: int = 8
        self.uses_emb: bool = False
        self.base_temperature: float = 1.0
        self.class_marginals: Optional[np.ndarray] = None
        self.scaler_mean: Optional[np.ndarray] = None
        self.scaler_std: Optional[np.ndarray] = None
        self.coef: Optional[np.ndarray] = None
        self.intercept: Optional[np.ndarray] = None
        self.w1: Optional[np.ndarray] = None
        self.b1: Optional[np.ndarray] = None
        self.w2: Optional[np.ndarray] = None
        self.b2: Optional[np.ndarray] = None
        self.bag_nets: Optional[List[List[Tuple[np.ndarray, np.ndarray]]]] = None
        self.model_type: str = "linear"
        self.out_temperature: float = 1.0

    # This method extracts 44 non-coherent Welch PSD and autocorrelation stats from K frames.
    @staticmethod
    def noncoherent_iq_burst_stats(iq_bursts: np.ndarray) -> np.ndarray:
        n_b, k_f, _, length = iq_bursts.shape
        sqrt_k = float(np.sqrt(max(k_f, 1)))
        x = iq_bursts[:, :, 0, :].astype(np.float64) + 1j * iq_bursts[:, :, 1, :].astype(np.float64)
        win = np.hanning(length)[None, None, :]
        psd = np.abs(np.fft.fftshift(np.fft.fft(x * win, axis=-1), axes=-1)) ** 2
        psd_avg = np.mean(psd, axis=1) + 1e-12
        psd_norm = psd_avg / np.sum(psd_avg, axis=1, keepdims=True)
        mu_p = np.mean(psd_avg, axis=1, keepdims=True)
        sd_p = np.std(psd_avg, axis=1, keepdims=True)

        sb16_sorted = np.sort(np.sum(psd_norm.reshape(n_b, 16, length // 16), axis=2), axis=1)
        spec_cv = (sd_p / mu_p) * sqrt_k
        spec_max_z = (np.max(psd_avg, axis=1, keepdims=True) / mu_p - 1.0) * sqrt_k
        spec_p95_z = (np.percentile(psd_avg, 95, axis=1, keepdims=True) / mu_p - 1.0) * sqrt_k
        spec_ent = -np.sum(psd_norm * np.log(psd_norm + 1e-12), axis=1, keepdims=True) / np.log(length)
        spec_flat = np.exp(np.mean(np.log(psd_avg), axis=1, keepdims=True)) / mu_p
        occ_bw = np.mean(psd_avg > (1.0 + 1.2 / sqrt_k) * mu_p, axis=1, keepdims=True)

        p_sort = np.sort(psd_avg, axis=1)
        top4_z = (np.mean(p_sort[:, -4:], axis=1, keepdims=True) / mu_p - 1.0) * sqrt_k
        top16_z = (np.mean(p_sort[:, -16:], axis=1, keepdims=True) / mu_p - 1.0) * sqrt_k
        top64_z = (np.mean(p_sort[:, -64:], axis=1, keepdims=True) / mu_p - 1.0) * sqrt_k
        bot256_z = (np.mean(p_sort[:, :256], axis=1, keepdims=True) / mu_p - 1.0) * sqrt_k
        spec_rough = np.std(np.diff(psd_avg / mu_p, axis=1), axis=1, keepdims=True) * sqrt_k
        r1 = np.mean(x[:, :, 1:] * np.conj(x[:, :, :-1]), axis=-1)
        r1_coh = np.abs(np.mean(r1, axis=1, keepdims=True)) * sqrt_k
        q4 = length // 4
        center_bw = np.mean(psd_avg[:, q4 : 3 * q4], axis=1, keepdims=True)
        outer_bw = 0.5 * (np.mean(psd_avg[:, :q4], axis=1, keepdims=True) + np.mean(psd_avg[:, 3 * q4 :], axis=1, keepdims=True))
        spec_bw_ratio = np.log((center_bw + 1e-12) / (outer_bw + 1e-12)) * sqrt_k

        ac_k = np.fft.ifft(np.abs(np.fft.fft(x, n=2 * length, axis=-1)) ** 2, axis=-1)[:, :, :240]
        ac_k = ac_k / (np.abs(ac_k[:, :, :1]) + 1e-12)
        ac_sq = np.mean(np.abs(ac_k) ** 2, axis=1)
        ac_coh = np.abs(np.mean(ac_k, axis=1)) * sqrt_k
        ac_32 = np.max(ac_sq[:, 31:34], axis=1, keepdims=True)
        ac_64 = np.max(ac_sq[:, 63:66], axis=1, keepdims=True)
        ac_32_64_ratio = np.log((ac_32 + 1e-6) / (ac_64 + 1e-6))

        pow_t = x.real**2 + x.imag**2
        env_c = pow_t - np.mean(pow_t, axis=-1, keepdims=True)
        eac_k = np.fft.ifft(np.abs(np.fft.fft(env_c, n=2 * length, axis=-1)) ** 2, axis=-1).real[:, :, :240]
        eac_k = eac_k / (np.abs(eac_k[:, :, :1]) + 1e-12)
        eac_avg = np.mean(eac_k, axis=1) * sqrt_k
        eac_sq = np.mean(eac_k**2, axis=1)

        papr_avg = np.log1p(np.mean(np.max(pow_t, axis=-1) / (np.mean(pow_t, axis=-1) + 1e-12), axis=1, keepdims=True))
        kurt_avg = np.log1p(np.mean(np.mean((pow_t / (np.mean(pow_t, axis=-1, keepdims=True) + 1e-12)) ** 2, axis=-1), axis=1, keepdims=True))
        burstiness = np.mean(np.std(np.mean(pow_t.reshape(n_b, k_f, 16, length // 16), axis=-1), axis=-1), axis=1, keepdims=True)

        feats = np.hstack([
            sb16_sorted,
            spec_cv, spec_max_z, spec_p95_z, spec_ent, spec_flat, occ_bw,
            np.max(ac_sq[:, 1:16], axis=1, keepdims=True),
            np.max(ac_coh[:, 1:16], axis=1, keepdims=True),
            np.max(ac_sq[:, 28:70], axis=1, keepdims=True),
            ac_32,
            ac_64,
            np.max(ac_sq[:, 70:140], axis=1, keepdims=True),
            np.max(ac_sq[:, 140:235], axis=1, keepdims=True),
            np.max(eac_avg[:, 28:70], axis=1, keepdims=True),
            np.max(eac_avg[:, 55:135], axis=1, keepdims=True),
            np.max(eac_avg[:, 135:235], axis=1, keepdims=True),
            np.max(eac_sq[:, 55:235], axis=1, keepdims=True),
            papr_avg, kurt_avg, burstiness,
            top4_z, top16_z, top64_z, bot256_z, spec_rough, r1_coh, spec_bw_ratio, ac_32_64_ratio,
        ])
        return np.nan_to_num(feats, nan=0.0, posinf=20.0, neginf=-20.0)

    # This method assembles the full multi-frame feature vector for calibrator training and inference.
    @staticmethod
    def build_burst_features(
        logits_seq: np.ndarray,
        emb_seq: Optional[np.ndarray],
        temperature: float = 1.0,
        class_marginals: Optional[np.ndarray] = None,
        iq_bursts: Optional[np.ndarray] = None,
        include_emb: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        n_b, k_f, n_c = logits_seq.shape
        flat_lg = logits_seq.reshape(n_b * k_f, n_c)
        probs = softmax_np(flat_lg, temperature=temperature).reshape(n_b, k_f, n_c)
        _, _, vac = evidential_dirichlet_from_logits(flat_lg, temperature=temperature)
        vac = vac.reshape(n_b, k_f)

        bayes = TemporalEvidenceFuser.fuse_burst_logits(
            logits_seq, temperature=temperature, use_vacuity_weighting=True, class_marginals=class_marginals
        )
        bayes_probs = bayes["probs"]
        bayes_logp = np.log(np.clip(bayes_probs, 1e-6, 1.0))
        mean_max_p = np.mean(np.max(probs, axis=2), axis=1)

        mean_lg = np.mean(logits_seq, axis=1)
        max_lg = np.max(logits_seq, axis=1)
        std_lg = np.std(logits_seq, axis=1)
        mean_p = np.mean(probs, axis=1)
        max_p = np.max(probs, axis=1)
        log_mean_p = np.log(np.clip(mean_p, 1e-4, 1.0))
        mean_vac = np.mean(vac, axis=1, keepdims=True)
        parts = [bayes_logp, mean_lg, max_lg, std_lg, mean_p, max_p, log_mean_p, mean_vac]
        if include_emb and emb_seq is not None:
            parts.append(np.mean(emb_seq.astype(np.float64), axis=1))
        if iq_bursts is not None:
            parts.append(MultiFrameEvidenceCalibrator.noncoherent_iq_burst_stats(iq_bursts))
        return np.concatenate(parts, axis=1).astype(np.float64), bayes_probs, mean_max_p

    # This method fits a 3-seed bagged MLP or logistic regression fusion head.
    def fit(
        self,
        val_logits_seq: np.ndarray,
        val_emb_seq: Optional[np.ndarray],
        val_labels: np.ndarray,
        base_temperature: float = 1.0,
        class_marginals: Optional[np.ndarray] = None,
        val_iq_bursts: Optional[np.ndarray] = None,
    ) -> "MultiFrameEvidenceCalibrator":
        from sklearn.linear_model import LogisticRegression
        from sklearn.neural_network import MLPClassifier

        self.k_frames = int(val_logits_seq.shape[1])
        self.uses_emb = val_emb_seq is not None
        self.base_temperature = float(base_temperature)
        self.class_marginals = None if class_marginals is None else np.asarray(class_marginals, dtype=np.float64)
        X, _, _ = self.build_burst_features(
            val_logits_seq,
            val_emb_seq,
            temperature=self.base_temperature,
            class_marginals=self.class_marginals,
            iq_bursts=val_iq_bursts,
            include_emb=self.uses_emb,
        )
        self.scaler_mean = np.mean(X, axis=0)
        self.scaler_std = np.std(X, axis=0) + 1e-6
        Xs = (X - self.scaler_mean[None, :]) / self.scaler_std[None, :]

        if self.use_mlp and len(val_labels) >= 500:
            cal_mask = (np.arange(len(val_labels)) % 5) == 0
            fit_mask = ~cal_mask
            h_tuple = (max(self.hidden_dim, 96), max(self.hidden_dim // 2, 48))

            def _fit_bag(X_tr: np.ndarray, y_tr: np.ndarray) -> List[List[Tuple[np.ndarray, np.ndarray]]]:
                nets: List[List[Tuple[np.ndarray, np.ndarray]]] = []
                for seed_off in (11, 29, 53):
                    mlp = MLPClassifier(
                        hidden_layer_sizes=h_tuple,
                        activation="relu",
                        alpha=0.25,
                        batch_size=min(256, max(32, len(y_tr) // 8)),
                        learning_rate_init=1.2e-3,
                        max_iter=400,
                        early_stopping=True,
                        validation_fraction=0.15,
                        n_iter_no_change=20,
                        random_state=seed_off + self.k_frames,
                    )
                    mlp.fit(X_tr, y_tr)
                    nets.append([(w.astype(np.float64), b.astype(np.float64)) for w, b in zip(mlp.coefs_, mlp.intercepts_)])
                return nets

            self.bag_nets = _fit_bag(Xs[fit_mask], val_labels[fit_mask])
            self.model_type = "mlp_bag"
            oof_logits = self._forward_logits(Xs[cal_mask])
            self.out_temperature = float(np.clip(fit_temperature(oof_logits, val_labels[cal_mask]), 0.5, 4.0))

            self.bag_nets = _fit_bag(Xs, val_labels)
            self.w1 = self.b1 = self.w2 = self.b2 = None
            self.coef = self.intercept = None
        else:
            clf = LogisticRegression(C=self.c_reg, max_iter=800)
            clf.fit(Xs, val_labels)
            self.coef = clf.coef_.astype(np.float64)
            self.intercept = clf.intercept_.astype(np.float64)
            self.w1 = self.b1 = self.w2 = self.b2 = None
            self.bag_nets = None
            self.model_type = "linear"
            self.out_temperature = 1.0
        return self

    def _forward_logits(self, Xs: np.ndarray) -> np.ndarray:
        if self.model_type == "mlp_bag" and self.bag_nets:
            logits_acc = None
            for layers in self.bag_nets:
                h = Xs
                for idx_l, (w, b) in enumerate(layers):
                    h = h @ w + b[None, :]
                    if idx_l < len(layers) - 1:
                        h = np.maximum(0.0, h)
                logits_acc = h if logits_acc is None else (logits_acc + h)
            return (logits_acc / float(len(self.bag_nets))).astype(np.float32)
        if self.model_type == "mlp" and self.w1 is not None and self.b1 is not None and self.w2 is not None and self.b2 is not None:
            h = np.maximum(0.0, Xs @ self.w1 + self.b1[None, :])
            return (h @ self.w2 + self.b2[None, :]).astype(np.float32)
        assert self.coef is not None and self.intercept is not None
        return (Xs @ self.coef.T + self.intercept[None, :]).astype(np.float32)

    # This method predicts calibrated burst probabilities and fused OOD scores for K frames.
    def predict(
        self,
        logits_seq: np.ndarray,
        emb_seq: Optional[np.ndarray],
        ood_seq: Optional[np.ndarray] = None,
        iq_bursts: Optional[np.ndarray] = None,
    ) -> Dict[str, np.ndarray]:
        assert self.scaler_mean is not None and self.scaler_std is not None
        X, bayes_probs, mean_max_p = self.build_burst_features(
            logits_seq,
            emb_seq if self.uses_emb else None,
            temperature=self.base_temperature,
            class_marginals=self.class_marginals,
            iq_bursts=iq_bursts,
            include_emb=self.uses_emb,
        )
        Xs = (X - self.scaler_mean[None, :]) / self.scaler_std[None, :]
        fused_logits = self._forward_logits(Xs)
        cal_probs = softmax_np(fused_logits, temperature=self.out_temperature).astype(np.float32)

        bayes_pred = np.argmax(bayes_probs, axis=1)
        bayes_benign_p = np.sum(bayes_probs[:, list(BENIGN_CLASS_IDS)], axis=1)
        hi_snr_mask = ((np.max(bayes_probs, axis=1) >= 0.90) & (mean_max_p >= 0.62)) | (
            np.isin(bayes_pred, BENIGN_CLASS_IDS) & (bayes_benign_p >= 0.85) & (mean_max_p >= 0.55)
        )
        probs = cal_probs.copy()
        if np.any(hi_snr_mask):
            probs[hi_snr_mask] = (0.96 * bayes_probs[hi_snr_mask] + 0.04 * cal_probs[hi_snr_mask]).astype(np.float32)

        n_b, k_f, n_c = logits_seq.shape
        alpha_flat, _, _ = evidential_dirichlet_from_logits(logits_seq.reshape(n_b * k_f, n_c), temperature=self.base_temperature)
        ev = (alpha_flat - 1.0).reshape(n_b, k_f, n_c)
        vacuity = (float(n_c) / (np.sum(1.0 + np.sum(ev, axis=1), axis=1) + 1e-12)).astype(np.float32)
        out: Dict[str, np.ndarray] = {
            "logits": fused_logits,
            "probs": probs,
            "preds": np.argmax(probs, axis=1).astype(np.int64),
            "vacuity": vacuity,
        }
        if ood_seq is not None:
            out["ood_score"] = (0.75 * np.mean(ood_seq, axis=1) + 0.25 * np.max(ood_seq, axis=1)).astype(np.float32)
        return out

    def to_dict(self) -> Dict[str, Any]:
        assert self.scaler_mean is not None and self.scaler_std is not None
        out: Dict[str, Any] = {
            "model_type": self.model_type,
            "k_frames": int(self.k_frames),
            "uses_emb": bool(self.uses_emb),
            "base_temperature": float(self.base_temperature),
            "out_temperature": float(self.out_temperature),
            "class_marginals": None if self.class_marginals is None else self.class_marginals.tolist(),
            "scaler_mean": self.scaler_mean.tolist(),
            "scaler_std": self.scaler_std.tolist(),
        }
        if self.model_type == "mlp_bag" and self.bag_nets:
            out["bag_nets"] = [
                [{"w": np.round(w, 5).tolist(), "b": np.round(b, 5).tolist()} for w, b in layers]
                for layers in self.bag_nets
            ]
        elif self.model_type == "mlp" and self.w1 is not None and self.b1 is not None and self.w2 is not None and self.b2 is not None:
            out["w1"] = np.round(self.w1, 6).tolist()
            out["b1"] = np.round(self.b1, 6).tolist()
            out["w2"] = np.round(self.w2, 6).tolist()
            out["b2"] = np.round(self.b2, 6).tolist()
        else:
            assert self.coef is not None and self.intercept is not None
            out["coef"] = self.coef.tolist()
            out["intercept"] = self.intercept.tolist()
        return out

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "MultiFrameEvidenceCalibrator":
        obj = cls()
        obj.model_type = str(data.get("model_type", "linear"))
        obj.k_frames = int(data.get("k_frames", 8))
        obj.uses_emb = bool(data.get("uses_emb", False))
        obj.base_temperature = float(data.get("base_temperature", 1.0))
        obj.out_temperature = float(data.get("out_temperature", 1.0))
        cm = data.get("class_marginals")
        obj.class_marginals = None if cm is None else np.asarray(cm, dtype=np.float64)
        obj.scaler_mean = np.asarray(data["scaler_mean"], dtype=np.float64)
        obj.scaler_std = np.asarray(data["scaler_std"], dtype=np.float64)
        if obj.model_type == "mlp_bag" and "bag_nets" in data:
            obj.bag_nets = [
                [(np.asarray(layer["w"], dtype=np.float64), np.asarray(layer["b"], dtype=np.float64)) for layer in net]
                for net in data["bag_nets"]
            ]
        elif obj.model_type == "mlp" and "w1" in data:
            obj.w1 = np.asarray(data["w1"], dtype=np.float64)
            obj.b1 = np.asarray(data["b1"], dtype=np.float64)
            obj.w2 = np.asarray(data["w2"], dtype=np.float64)
            obj.b2 = np.asarray(data["b2"], dtype=np.float64)
        else:
            obj.model_type = "linear"
            obj.coef = np.asarray(data["coef"], dtype=np.float64)
            obj.intercept = np.asarray(data["intercept"], dtype=np.float64)
        return obj

    def save(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), separators=(",", ":")), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: Path) -> "MultiFrameEvidenceCalibrator":
        return cls.from_dict(json.loads(path.read_text(encoding="utf-8")))


# This class stores calibrators for K=2,4,8,16 and routes incoming bursts by frame count.
class MultiFrameCalibratorBank:

    def __init__(
        self,
        calibrators: Dict[int, MultiFrameEvidenceCalibrator],
        base_temperature: float = 1.0,
        class_marginals: Optional[np.ndarray] = None,
    ) -> None:
        self.calibrators: Dict[int, MultiFrameEvidenceCalibrator] = {int(k): v for k, v in calibrators.items()}
        self.base_temperature = float(base_temperature)
        self.class_marginals = None if class_marginals is None else np.asarray(class_marginals, dtype=np.float64)

    # This method runs the matching K calibrator or falls back to Bayesian evidence fusion.
    def predict(
        self,
        logits_seq: np.ndarray,
        emb_seq: Optional[np.ndarray],
        ood_seq: Optional[np.ndarray] = None,
        iq_bursts: Optional[np.ndarray] = None,
    ) -> Dict[str, np.ndarray]:
        k_f = int(logits_seq.shape[1])
        if k_f in self.calibrators:
            return self.calibrators[k_f].predict(logits_seq, emb_seq, ood_seq=ood_seq, iq_bursts=iq_bursts)
        return TemporalEvidenceFuser.fuse_burst_logits(
            logits_seq,
            temperature=self.base_temperature,
            ood_seq=ood_seq,
            use_vacuity_weighting=True,
            class_marginals=self.class_marginals,
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "format": "multi_k_v3_2",
            "base_temperature": float(self.base_temperature),
            "class_marginals": None if self.class_marginals is None else np.round(self.class_marginals, 6).tolist(),
            "calibrators": {str(k): cal.to_dict() for k, cal in sorted(self.calibrators.items())},
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "MultiFrameCalibratorBank":
        if data.get("format") == "multi_k_v3_2" and "calibrators" in data:
            cals = {int(k): MultiFrameEvidenceCalibrator.from_dict(v) for k, v in data["calibrators"].items()}
            cm = data.get("class_marginals")
            return cls(
                calibrators=cals,
                base_temperature=float(data.get("base_temperature", 1.0)),
                class_marginals=None if cm is None else np.asarray(cm, dtype=np.float64),
            )
        single = MultiFrameEvidenceCalibrator.from_dict(data)
        return cls(
            calibrators={single.k_frames: single},
            base_temperature=single.base_temperature,
            class_marginals=single.class_marginals,
        )

    # This method serializes the entire multi-K calibrator bank to a JSON file.
    def save(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), separators=(",", ":")), encoding="utf-8")
        return path

    # This method loads a serialized multi-K calibrator bank from a JSON file.
    @classmethod
    def load(cls, path: Path) -> "MultiFrameCalibratorBank":
        return cls.from_dict(json.loads(path.read_text(encoding="utf-8")))


# This class provides distribution-free Split Conformal prediction sets and an abstention gate.
class ConformalCalibrator:

    def __init__(self, alpha: float = 0.05) -> None:
        self.alpha = float(alpha)
        self.q_hat: float = 0.95
        self.n_cal: int = 0

    # This method computes the (1-alpha) coverage threshold q_hat from validation probabilities.
    def fit(self, val_probs: np.ndarray, val_labels: np.ndarray) -> "ConformalCalibrator":
        n = len(val_labels)
        self.n_cal = int(n)
        p_true = np.clip(val_probs[np.arange(n), val_labels], 0.0, 1.0)
        nonconf = 1.0 - p_true
        level = min(1.0, float(np.ceil((n + 1) * (1.0 - self.alpha))) / max(float(n), 1.0))
        self.q_hat = float(np.quantile(nonconf, level, method="higher"))
        return self

    # This method returns a boolean mask of candidate classes inside each prediction set.
    def predict_sets(self, probs: np.ndarray) -> np.ndarray:
        return (1.0 - probs) <= (self.q_hat + 1e-12)

    # This method evaluates conformal coverage, mean set size, and selective accuracy metrics.
    def evaluate(
        self,
        probs: np.ndarray,
        labels: np.ndarray,
        ood_scores: Optional[np.ndarray] = None,
        ood_threshold: Optional[float] = None,
    ) -> Dict[str, float]:
        csets = self.predict_sets(probs)
        set_sizes = np.sum(csets, axis=1)
        empirical_cov = float(np.mean(csets[np.arange(len(labels)), labels]))
        singleton_mask = set_sizes == 1
        if ood_scores is not None and ood_threshold is not None:
            accept_mask = singleton_mask & (ood_scores < float(ood_threshold))
        else:
            accept_mask = singleton_mask

        preds = np.argmax(probs, axis=1)
        coverage = float(np.mean(accept_mask))
        sel_acc = float(np.mean(preds[accept_mask] == labels[accept_mask])) if np.any(accept_mask) else 0.0
        is_true_benign = np.isin(labels, BENIGN_CLASS_IDS)
        is_pred_threat = np.isin(preds, THREAT_CLASS_IDS)
        sel_far = (
            float(np.mean(is_pred_threat[accept_mask & is_true_benign]))
            if np.any(accept_mask & is_true_benign)
            else 0.0
        )
        return {
            "alpha": round(self.alpha, 4),
            "q_hat": round(self.q_hat, 4),
            "empirical_set_coverage": round(empirical_cov, 4),
            "mean_set_size": round(float(np.mean(set_sizes)), 3),
            "selective_coverage": round(coverage, 4),
            "selective_accuracy": round(sel_acc, 4),
            "selective_far": round(sel_far, 4),
        }

    def to_dict(self) -> Dict[str, Any]:
        return {"alpha": self.alpha, "q_hat": self.q_hat, "n_cal": self.n_cal}

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ConformalCalibrator":
        obj = cls(alpha=float(data.get("alpha", 0.05)))
        obj.q_hat = float(data.get("q_hat", 0.95))
        obj.n_cal = int(data.get("n_cal", 0))
        return obj


# This function computes AUROC and FPR@95 between in-distribution and OOD anomaly scores.
def evaluate_ood_detection(id_scores: np.ndarray, ood_scores: np.ndarray) -> Dict[str, float]:
    y_true = np.concatenate([np.zeros(len(id_scores), dtype=np.int64), np.ones(len(ood_scores), dtype=np.int64)])
    scores = np.concatenate([id_scores, ood_scores])
    auroc = float(roc_auc_score(y_true, scores))
    fpr, tpr, _ = roc_curve(y_true, scores)
    idx = int(np.searchsorted(tpr, 0.95))
    fpr95 = float(fpr[min(idx, len(fpr) - 1)])
    return {"ood_auroc": round(auroc, 4), "ood_fpr95": round(fpr95, 4)}


# This function reports accuracy, F1, threat miss rate, FAR, ECE, and OOD metrics together.
def compute_defense_metrics(
    probs: np.ndarray,
    labels: np.ndarray,
    snrs: np.ndarray,
    id_ood_scores: np.ndarray,
    ood_test_scores: np.ndarray,
    ood_snrs: Optional[np.ndarray] = None,
) -> Dict:
    preds = np.argmax(probs, axis=1)
    overall_acc = float(accuracy_score(labels, preds))
    macro_f1 = float(f1_score(labels, preds, average="macro"))
    ece = compute_ece(probs, labels)

    is_true_threat = np.isin(labels, THREAT_CLASS_IDS)
    is_pred_threat = np.isin(preds, THREAT_CLASS_IDS)
    is_true_benign = np.isin(labels, BENIGN_CLASS_IDS)
    is_true_radar = np.isin(labels, CRITICAL_RADAR_THREAT_IDS)

    threat_miss_rate = float(np.mean(~is_pred_threat[is_true_threat])) if np.any(is_true_threat) else 0.0
    radar_miss_rate = float(np.mean(~is_pred_threat[is_true_radar])) if np.any(is_true_radar) else 0.0
    false_alarm_rate = float(np.mean(is_pred_threat[is_true_benign])) if np.any(is_true_benign) else 0.0
    clutter_mask = labels == 1
    clutter_far = float(np.mean(is_pred_threat[clutter_mask])) if np.any(clutter_mask) else 0.0

    op_mask = snrs >= 0.0
    op_acc = float(accuracy_score(labels[op_mask], preds[op_mask])) if np.any(op_mask) else 0.0
    op_threat_miss = (
        float(np.mean(~is_pred_threat[is_true_threat & op_mask]))
        if np.any(is_true_threat & op_mask)
        else 0.0
    )
    op_far = (
        float(np.mean(is_pred_threat[is_true_benign & op_mask]))
        if np.any(is_true_benign & op_mask)
        else 0.0
    )

    low_mask = snrs <= -5.0
    low_snr_acc = float(accuracy_score(labels[low_mask], preds[low_mask])) if np.any(low_mask) else 0.0

    snr_curve: Dict[str, float] = {}
    for s in EVAL_SNR_LEVELS_DB:
        m = np.isclose(snrs, s, atol=0.5)
        if np.any(m):
            snr_curve[f"{int(s)}dB"] = round(float(accuracy_score(labels[m], preds[m])), 4)

    ood_metrics = evaluate_ood_detection(id_ood_scores, ood_test_scores)
    if ood_snrs is not None and np.any(op_mask) and np.any(ood_snrs >= 0.0):
        ood_op = evaluate_ood_detection(id_ood_scores[op_mask], ood_test_scores[ood_snrs >= 0.0])
    else:
        ood_op = ood_metrics
    cm = confusion_matrix(labels, preds, labels=list(range(len(SIGNAL_CLASSES)))).tolist()

    return {
        "overall_accuracy": round(overall_acc, 4),
        "macro_f1": round(macro_f1, 4),
        "operational_snr0_accuracy": round(op_acc, 4),
        "low_snr_accuracy": round(low_snr_acc, 4),
        "threat_miss_rate_all_snr": round(threat_miss_rate, 4),
        "radar_miss_rate_all_snr": round(radar_miss_rate, 4),
        "false_alarm_rate_all_snr": round(false_alarm_rate, 4),
        "clutter_5g_far_all_snr": round(clutter_far, 4),
        "operational_threat_miss_rate": round(op_threat_miss, 4),
        "operational_false_alarm_rate": round(op_far, 4),
        "ece": round(ece, 4),
        "ood_auroc": ood_metrics["ood_auroc"],
        "ood_fpr95": ood_metrics["ood_fpr95"],
        "ood_auroc_operational": ood_op["ood_auroc"],
        "ood_fpr95_operational": ood_op["ood_fpr95"],
        "snr_curve": snr_curve,
        "confusion_matrix": cm,
    }
