"""5 tohumlu, 4 taban modelli, 6 ablasyonlu, ONNX ve Monte Carlo arsiv degerlendirme betigi."""

from __future__ import annotations

import copy
import gc
import json
import os
import platform
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
from scipy.stats import chi2
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from passive_shield.benchmark.onnx_pipeline import export_model_to_onnx
from passive_shield.benchmark.v3_training import (
    apply_physics_domain_randomization_gpu,
    gpu_iq_to_dual_tensors,
    predict_waveformer_gpu,
    train_model_v3_recipe,
)
from passive_shield.config import (
    ARTIFACTS_DIR,
    BENIGN_CLASS_IDS,
    CHECKPOINTS_DIR,
    CRITICAL_RADAR_THREAT_IDS,
    EVAL_SNR_LEVELS_DB,
    IQ_LENGTH,
    ONNX_DIR,
    SIGNAL_CLASSES,
    THREAT_CLASS_IDS,
)
from passive_shield.evaluation.real_datasets import (
    batch_complex_to_dual,
    batch_resample_unit_rms_1024,
    download_and_load_ti_iwr1642,
    load_heterosignal_amc2018a,
    load_heterosignal_rwc,
    load_radioml2016_10a,
)
from passive_shield.evaluation.unseen_stress import (
    HARSH_OFFGRID_SNRS_DB,
    OOD_FAMILIES,
    generate_unseen_multiframe_bursts,
    iter_out_of_support_chunks,
    iter_unseen_harsh_chunks,
    iter_unseen_ood_chunks,
    iter_unseen_standard_chunks,
)
from passive_shield.models.aegis_waveformer import AegisWaveFormer
from passive_shield.models.baselines import CNN_GRU_Baseline
from passive_shield.models.calibration import (
    ConformalCalibrator,
    CosinePrototypeOOD,
    MultiFrameCalibratorBank,
    MultiFrameEvidenceCalibrator,
    TemporalEvidenceFuser,
    compute_ece,
    evaluate_ood_detection,
    fit_temperature,
    softmax_np,
)
from passive_shield.models.modern_nets import MCLDNN, ResNet1D_SE, SpectroViT_Tiny
from passive_shield.simulation.signals import build_split

OUT_DIR = ARTIFACTS_DIR / "v3_3_archival"
REPORT_PATH = OUT_DIR / "archival_benchmark_report.json"
PKG_DIR = ROOT


# This class wraps two independently seeded AegisWaveFormer models as one ONNX ensemble.
class _Ens2ExportWrapper(nn.Module):
    def __init__(self, m1: AegisWaveFormer, m2: AegisWaveFormer) -> None:
        super().__init__()
        self.m1 = m1
        self.m2 = m2

    # This method returns averaged logits and embeddings across both models.
    def forward(self, iq: torch.Tensor, spec: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        e1 = self.m1.extract_embedding(iq, spec)
        z1 = self.m1.head(e1)
        e2 = self.m2.extract_embedding(iq, spec)
        z2 = self.m2.head(e2)
        return 0.5 * (z1 + z2), 0.5 * (e1 + e2)


def _save_report(rep: Dict[str, Any]) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(rep, indent=2), encoding="utf-8")


# This function measures statistical significance between two models via McNemar's test.
def _mcnemar_test(preds_ref: np.ndarray, preds_other: np.ndarray, labels: np.ndarray) -> Dict[str, float]:
    c_a = preds_ref == labels
    c_b = preds_other == labels
    n10 = int(np.sum(c_a & (~c_b)))
    n01 = int(np.sum((~c_a) & c_b))
    denom = n10 + n01
    if denom == 0:
        return {"n_a_right_b_wrong": 0, "n_a_wrong_b_right": 0, "chi2": 0.0, "p_value": 1.0}
    stat = float(((abs(n10 - n01) - 1.0) ** 2) / float(denom))
    pval = float(chi2.sf(stat, df=1))
    return {
        "n_a_right_b_wrong": n10,
        "n_a_wrong_b_right": n01,
        "chi2": round(stat, 2),
        "p_value": float(f"{pval:.3e}") if pval > 0.0 else 0.0,
    }


def _summarize_metrics(
    probs: np.ndarray,
    labels: np.ndarray,
    snrs: np.ndarray,
    snr_levels: List[float],
) -> Dict[str, Any]:
    preds = np.argmax(probs, axis=1)
    is_true_threat = np.isin(labels, THREAT_CLASS_IDS)
    is_pred_threat = np.isin(preds, THREAT_CLASS_IDS)
    is_true_benign = np.isin(labels, BENIGN_CLASS_IDS)
    is_true_radar = np.isin(labels, CRITICAL_RADAR_THREAT_IDS)
    op_mask = snrs >= 0.0
    low_mask = snrs <= -5.0
    snr_curve = {}
    for s in snr_levels:
        m = np.isclose(snrs, s, atol=0.5)
        if np.any(m):
            snr_curve[f"{int(s)}dB"] = round(float(accuracy_score(labels[m], preds[m])), 4)
    return {
        "overall_accuracy": round(float(accuracy_score(labels, preds)), 4),
        "macro_f1": round(float(f1_score(labels, preds, average="macro")), 4),
        "operational_snr0_accuracy": round(float(accuracy_score(labels[op_mask], preds[op_mask])), 4) if np.any(op_mask) else 0.0,
        "low_snr_accuracy": round(float(accuracy_score(labels[low_mask], preds[low_mask])), 4) if np.any(low_mask) else 0.0,
        "operational_threat_miss_rate": round(float(np.mean(~is_pred_threat[is_true_threat & op_mask])), 4)
        if np.any(is_true_threat & op_mask)
        else 0.0,
        "radar_miss_rate_all_snr": round(float(np.mean(~is_pred_threat[is_true_radar])), 4) if np.any(is_true_radar) else 0.0,
        "operational_false_alarm_rate": round(float(np.mean(is_pred_threat[is_true_benign & op_mask])), 4)
        if np.any(is_true_benign & op_mask)
        else 0.0,
        "ece": round(compute_ece(probs, labels), 4),
        "snr_curve": snr_curve,
    }


def _build_lowsnr_train_split(samples_per_class: int = 4000, seed: int = 42):
    from passive_shield.simulation.signals import RFDatasetSplit, generate_iq_window, iq_to_dual_representation

    rng = np.random.default_rng(seed)
    n_classes = len(SIGNAL_CLASSES)
    total = n_classes * samples_per_class
    iq_arr = np.empty((total, 2, IQ_LENGTH), dtype=np.float32)
    spec_arr = np.empty((total, 2, 64, 64), dtype=np.float32)
    labels = np.empty(total, dtype=np.int64)
    snrs = np.empty(total, dtype=np.float32)

    idx = 0
    for c_idx, cname in enumerate(SIGNAL_CLASSES):
        for _ in range(samples_per_class):
            snr_db = float(rng.uniform(-15.5, -2.5)) if rng.random() < 0.55 else float(rng.uniform(-2.5, 18.0))
            iq_c = generate_iq_window(cname, snr_db=snr_db, rng=rng)
            i2, s2 = iq_to_dual_representation(iq_c)
            iq_arr[idx] = i2
            spec_arr[idx] = s2
            labels[idx] = c_idx
            snrs[idx] = snr_db
            idx += 1

    perm = rng.permutation(total)
    return RFDatasetSplit(
        iq=iq_arr[perm],
        spec=spec_arr[perm],
        features=np.empty((0, 32), dtype=np.float32),
        labels=labels[perm],
        snrs=snrs[perm],
    )


def _eval_models_single_pass(
    model_specs: List[Dict[str, Any]],
    chunk_iter,
    device: torch.device,
    is_ood_stream: bool = False,
    ensemble_pair: Optional[Tuple[int, int, CosinePrototypeOOD, float]] = None,
) -> Tuple[Dict[str, Dict[str, np.ndarray]], np.ndarray, np.ndarray, Optional[np.ndarray]]:
    store: Dict[str, Dict[str, List[np.ndarray]]] = {
        sp["name"]: {"probs": [], "ood_scores": [], "flags_gated": [], "flags_ungated": []}
        for sp in model_specs
    }
    if ensemble_pair is not None:
        store["Ens2"] = {"probs": [], "ood_scores": [], "flags_gated": [], "flags_ungated": []}

    labels_l: List[np.ndarray] = []
    snrs_l: List[np.ndarray] = []
    fams_l: List[np.ndarray] = []

    for item in chunk_iter:
        if is_ood_stream:
            ch, fids = item
            fams_l.append(fids)
        else:
            ch = item
        labels_l.append(ch.labels)
        snrs_l.append(ch.snrs)

        ens_lg_parts: List[np.ndarray] = []
        ens_e_parts: List[np.ndarray] = []
        idx_a, idx_b, ood_ens, temp_ens = ensemble_pair if ensemble_pair is not None else (-1, -1, None, 1.0)

        for idx, sp in enumerate(model_specs):
            lg, emb = predict_waveformer_gpu(sp["model"], ch.iq, ch.spec, device, batch_size=512)
            probs = softmax_np(lg, temperature=sp["temperature"])
            flags_g, scores = sp["ood"].is_ood_snr_aware(emb, lg, temperature=sp["ood"].temperature)
            flags_u = scores >= float(sp["ood"].threshold)
            store[sp["name"]]["probs"].append(probs.astype(np.float32))
            store[sp["name"]]["ood_scores"].append(scores.astype(np.float32))
            store[sp["name"]]["flags_gated"].append(flags_g.astype(bool))
            store[sp["name"]]["flags_ungated"].append(flags_u.astype(bool))

            if ensemble_pair is not None and idx in (idx_a, idx_b):
                ens_lg_parts.append(lg)
                ens_e_parts.append(emb)

        if ensemble_pair is not None and len(ens_lg_parts) == 2 and ood_ens is not None:
            lge = 0.5 * (ens_lg_parts[0] + ens_lg_parts[1])
            ee = 0.5 * (ens_e_parts[0] + ens_e_parts[1])
            pe = softmax_np(lge, temperature=temp_ens)
            fe, se = ood_ens.is_ood_snr_aware(ee, lge, temperature=ood_ens.temperature)
            fue = se >= float(ood_ens.threshold)
            store["Ens2"]["probs"].append(pe.astype(np.float32))
            store["Ens2"]["ood_scores"].append(se.astype(np.float32))
            store["Ens2"]["flags_gated"].append(fe.astype(bool))
            store["Ens2"]["flags_ungated"].append(fue.astype(bool))

    out: Dict[str, Dict[str, np.ndarray]] = {}
    for name, d in store.items():
        out[name] = {k: np.concatenate(v, axis=0) for k, v in d.items()}
    return (
        out,
        np.concatenate(labels_l, axis=0),
        np.concatenate(snrs_l, axis=0),
        np.concatenate(fams_l, axis=0) if fams_l else None,
    )


def _aggregate_seed_dicts(dicts: List[Dict[str, Any]]) -> Dict[str, Any]:
    agg: Dict[str, Any] = {}
    float_keys = [k for k, v in dicts[0].items() if isinstance(v, (int, float))]
    for k in float_keys:
        vals = [float(d[k]) for d in dicts]
        agg[k] = {"mean": round(float(np.mean(vals)), 4), "std": round(float(np.std(vals)), 4)}
    if "snr_curve" in dicts[0]:
        sc: Dict[str, Any] = {}
        for sk in dicts[0]["snr_curve"]:
            vals = [float(d["snr_curve"][sk]) for d in dicts]
            sc[sk] = {"mean": round(float(np.mean(vals)), 4), "std": round(float(np.std(vals)), 4)}
        agg["snr_curve"] = sc
    return agg


# This function evaluates a group of models on Standard, Harsh, 7-Tap OOS, and OOD streams.
def _evaluate_model_group(
    model_specs: List[Dict[str, Any]],
    device: torch.device,
    ensemble_pair: Optional[Tuple[int, int, CosinePrototypeOOD, float]] = None,
) -> Tuple[Dict[str, Any], Dict[str, Dict[str, np.ndarray]]]:
    res_std, y_std, snr_std, _ = _eval_models_single_pass(
        model_specs, iter_unseen_standard_chunks(14000, 4200, 900_000, False), device, False, ensemble_pair
    )
    res_har, y_har, snr_har, _ = _eval_models_single_pass(
        model_specs, iter_unseen_harsh_chunks(3500, 4200, 950_000, False), device, False, ensemble_pair
    )
    res_oos, y_oos, snr_oos, _ = _eval_models_single_pass(
        model_specs, iter_out_of_support_chunks(2100, 4200, 960_000, False), device, False, ensemble_pair
    )
    res_ood, _, snr_ood, fam_ood = _eval_models_single_pass(
        model_specs, iter_unseen_ood_chunks(5000, 5000, 980_000, False), device, True, ensemble_pair
    )

    op_sm = snr_std >= 0.0
    low_sm = snr_std <= -5.0
    ood_om = snr_ood >= 0.0
    summaries: Dict[str, Any] = {}
    saved_arrays: Dict[str, Dict[str, np.ndarray]] = {}

    names = [sp["name"] for sp in model_specs] + (["Ens2"] if ensemble_pair is not None else [])
    for name in names:
        m_std = _summarize_metrics(res_std[name]["probs"], y_std, snr_std, EVAL_SNR_LEVELS_DB)
        m_har = _summarize_metrics(res_har[name]["probs"], y_har, snr_har, HARSH_OFFGRID_SNRS_DB)
        m_oos = _summarize_metrics(res_oos[name]["probs"], y_oos, snr_oos, EVAL_SNR_LEVELS_DB)

        id_sc = res_std[name]["ood_scores"]
        ood_sc = res_ood[name]["ood_scores"]
        ood_all = evaluate_ood_detection(id_sc, ood_sc)
        ood_op = evaluate_ood_detection(id_sc[op_sm], ood_sc[ood_om])
        per_fam = {
            fname: evaluate_ood_detection(id_sc[op_sm], ood_sc[ood_om & (fam_ood == fid)])
            for fid, fname in enumerate(OOD_FAMILIES)
        }
        ood_op["snr_aware_op_tpr"] = round(float(np.mean(res_ood[name]["flags_gated"][ood_om])), 4)
        ood_op["ungated_op_tpr"] = round(float(np.mean(res_ood[name]["flags_ungated"][ood_om])), 4)
        ood_op["id_low_snr_false_ood_gated"] = round(float(np.mean(res_std[name]["flags_gated"][low_sm])), 4)
        ood_op["id_low_snr_false_ood_ungated"] = round(float(np.mean(res_std[name]["flags_ungated"][low_sm])), 4)
        ood_op["id_op_false_ood_gated"] = round(float(np.mean(res_std[name]["flags_gated"][op_sm])), 4)
        ood_op["id_op_false_ood_ungated"] = round(float(np.mean(res_std[name]["flags_ungated"][op_sm])), 4)

        summaries[name] = {
            "standard": m_std,
            "harsh": m_har,
            "out_of_support": m_oos,
            "ood": {"all_snr": ood_all, "operational": ood_op, "per_family_op": per_fam},
        }
        saved_arrays[name] = {
            "std_preds": np.argmax(res_std[name]["probs"], axis=1),
            "std_probs": res_std[name]["probs"],
            "std_ood": res_std[name]["ood_scores"],
            "std_flags": res_std[name]["flags_gated"],
            "harsh_preds": np.argmax(res_har[name]["probs"], axis=1),
            "harsh_probs": res_har[name]["probs"],
            "harsh_ood": res_har[name]["ood_scores"],
            "harsh_flags": res_har[name]["flags_gated"],
            "y_std": y_std,
            "snr_std": snr_std,
            "y_har": y_har,
            "snr_har": snr_har,
        }
    return summaries, saved_arrays


def _group_real_multiframe(
    logits: np.ndarray,
    labels: np.ndarray,
    snrs: np.ndarray,
    k_frames: int,
    seed: int = 888,
    allow_coarsen: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed + k_frames)
    classes = np.unique(labels)
    steps = (1, 2, 5, 10) if allow_coarsen else (1,)
    for step in steps:
        lg_b, y_b, s_b = [], [], []
        snr_r = (np.round(snrs).astype(np.int64) // step) * step
        for c in classes:
            for sv in np.unique(snr_r):
                idx = np.where((labels == c) & (snr_r == sv))[0]
                if len(idx) < k_frames:
                    continue
                perm = rng.permutation(idx)
                nb = len(perm) // k_frames
                sel = perm[: nb * k_frames].reshape(nb, k_frames)
                lg_b.append(logits[sel])
                y_b.append(np.full(nb, c, dtype=np.int64))
                s_b.append(np.full(nb, float(sv), dtype=np.float32))
        if lg_b:
            return np.concatenate(lg_b, axis=0), np.concatenate(y_b, axis=0), np.concatenate(s_b, axis=0)
    raise ValueError(f"Could not form any multiframe burst of length K={k_frames}")


# This function trains and evaluates models on external RadChar, RadioML 2018, and RadioML 2016 benchmarks.
def _eval_external_native_dataset(
    ds_split,
    model_builders: List[Tuple[str, Callable[[int], nn.Module]]],
    device: torch.device,
    epochs: int = 24,
) -> Dict[str, Any]:
    print(f"\n  [External Native: {ds_split.name}] n_train={len(ds_split.y_train):,}, n_val={len(ds_split.y_val):,}, n_test={len(ds_split.y_test):,}", flush=True)
    tr_chunks = []
    for s in range(0, len(ds_split.iq_train_c), 10000):
        arr = batch_resample_unit_rms_1024(ds_split.iq_train_c[s : s + 10000])
        tr_chunks.append(np.stack([arr.real, arr.imag], axis=1).astype(np.float32))
    tr_iq = np.concatenate(tr_chunks, axis=0)
    del tr_chunks
    va_iq, va_sp = batch_complex_to_dual(ds_split.iq_val_c)
    n_cls = len(ds_split.class_names)
    op_m = ds_split.snr_test >= 0.0

    models_out: Dict[str, Any] = {}
    for mname, builder in model_builders:
        art = train_model_v3_recipe(
            tr_iq, ds_split.y_train, ds_split.snr_train,
            va_iq, va_sp, ds_split.y_val, ds_split.snr_val,
            device=device,
            model_builder=builder,
            model_tag=f"{ds_split.name}:{mname}",
            num_classes=n_cls,
            epochs=epochs,
            batch_size=256 if len(ds_split.y_train) >= 20000 else 128,
            lr=1.5e-3,
            seed=42,
            use_domain_rand=False,
            use_oe=False,
            use_defense_risk=False,
            use_edl=True,
            use_supcon=True,
            use_all_snr_dr_ood=False,
            verbose=True,
        )
        mod = art["model"]
        temp = art["temperature"]
        va_lg, _ = predict_waveformer_gpu(mod, va_iq, va_sp, device, batch_size=512)
        te_lg_chunks = []
        for s in range(0, len(ds_split.iq_test_c), 10000):
            ciq, csp = batch_complex_to_dual(ds_split.iq_test_c[s : s + 10000])
            lg_c, _ = predict_waveformer_gpu(mod, ciq, csp, device, batch_size=512)
            te_lg_chunks.append(lg_c)
        te_lg = np.concatenate(te_lg_chunks, axis=0)
        te_p1 = softmax_np(te_lg, temperature=temp)
        te_preds = np.argmax(te_p1, axis=1)

        snr_grid = sorted({float(x) for x in np.round(ds_split.snr_test)})
        snr_curve = {}
        for sv in snr_grid:
            m = np.isclose(ds_split.snr_test, sv, atol=0.5)
            if np.any(m):
                snr_curve[f"{int(sv)}dB"] = round(float(accuracy_score(ds_split.y_test[m], te_preds[m])), 4)

        m_res: Dict[str, Any] = {
            "param_count": art["param_count"],
            "single_frame": {
                "overall_accuracy": round(float(accuracy_score(ds_split.y_test, te_preds)), 4),
                "macro_f1": round(float(f1_score(ds_split.y_test, te_preds, average="macro")), 4),
                "op_accuracy": round(float(accuracy_score(ds_split.y_test[op_m], te_preds[op_m])), 4),
                "ece": round(compute_ece(te_p1, ds_split.y_test), 4),
                "snr_curve": snr_curve,
            },
        }
        val_marg = np.mean(softmax_np(va_lg, temperature=temp), axis=0)
        for kf in (4, 8):
            vl_b, vy_b, _ = _group_real_multiframe(va_lg, ds_split.y_val, ds_split.snr_val, k_frames=kf, allow_coarsen=True)
            TemporalEvidenceFuser._temp_override = 1.0
            vf = TemporalEvidenceFuser.fuse_burst_logits(vl_b, temperature=temp, use_vacuity_weighting=True, class_marginals=val_marg)
            t_k = fit_temperature(vf["logits"], vy_b)

            tl_b, ty_b, ts_b = _group_real_multiframe(te_lg, ds_split.y_test, ds_split.snr_test, k_frames=kf)
            TemporalEvidenceFuser._temp_override = float(np.clip(t_k, 0.5, 16.0))
            tf = TemporalEvidenceFuser.fuse_burst_logits(tl_b, temperature=temp, use_vacuity_weighting=True, class_marginals=val_marg)
            TemporalEvidenceFuser._temp_override = 1.0

            op_b = ts_b >= 0.0
            m_res[f"multiframe_K{kf}"] = {
                "n_bursts": int(len(ty_b)),
                "fusion_temperature": round(float(t_k), 4),
                "overall_accuracy": round(float(accuracy_score(ty_b, tf["preds"])), 4),
                "macro_f1": round(float(f1_score(ty_b, tf["preds"], average="macro")), 4),
                "op_accuracy": round(float(accuracy_score(ty_b[op_b], tf["preds"][op_b])), 4),
                "ece": round(compute_ece(tf["probs"], ty_b), 4),
            }
        models_out[mname] = m_res
        del mod
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    del tr_iq, va_iq, va_sp
    gc.collect()
    return {
        "name": ds_split.name,
        "n_classes": n_cls,
        "n_train": int(len(ds_split.y_train)),
        "n_val": int(len(ds_split.y_val)),
        "n_test": int(len(ds_split.y_test)),
        "models": models_out,
    }


# This function orchestrates the 5-stage training, baseline, ablation, ONNX, and Monte Carlo suite.
def main() -> None:
    t_wall = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU-only"
    cpu_name = platform.processor() or "Unknown CPU"
    print(f"=== Archival Benchmark Suite (AegisWaveFormer v3.3) | {gpu_name} | {cpu_name} ===", flush=True)

    report: Dict[str, Any] = (
        json.loads(REPORT_PATH.read_text(encoding="utf-8"))
        if REPORT_PATH.exists()
        else {
            "project": "Passive Urban Shield (KALKAN-PASIF) — Archival Benchmark Suite (AegisWaveFormer v3.3)",
            "architecture_version": "v3.3",
            "hardware": {
                "gpu": gpu_name,
                "cpu": cpu_name,
                "cpu_logical_cores": os.cpu_count(),
                "pytorch": torch.__version__,
            },
        }
    )

    print("\n[Setup] Generating 24k Train (seed=42) & 3.6k Val (seed=43)...", flush=True)
    train_split = _build_lowsnr_train_split(samples_per_class=4000, seed=42)
    val_split = build_split(samples_per_class=600, seed=43, snr_grid=EVAL_SNR_LEVELS_DB, include_features=False)
    hann_win = torch.hann_window(64, periodic=True, device=device)
    op_vm = val_split.snrs >= 0.0

    seeds = [42, 137, 2024, 31415, 777]
    if (
        "stage1_five_seed" in report
        and (OUT_DIR / "seed42_ckpt.pt").exists()
        and (OUT_DIR / "seed137_ckpt.pt").exists()
        and (OUT_DIR / "ood_detector_s42.json").exists()
        and (OUT_DIR / "ood_detector_ens2.json").exists()
    ):
        print("\n[Stage 1/5] Resuming from completed Stage 1 checkpoint on disk...", flush=True)
        ck42 = torch.load(OUT_DIR / "seed42_ckpt.pt", map_location=device, weights_only=True)
        ck137 = torch.load(OUT_DIR / "seed137_ckpt.pt", map_location=device, weights_only=True)
        m42 = AegisWaveFormer(num_classes=6, dim=96, depth=3, num_heads=4, spec_augment=False).to(device)
        m42.load_state_dict(ck42["state_dict"])
        m42.eval()
        m137 = AegisWaveFormer(num_classes=6, dim=96, depth=3, num_heads=4, spec_augment=False).to(device)
        m137.load_state_dict(ck137["state_dict"])
        m137.eval()
        temp1_r = float(ck42["temperature"])
        ood1_r = CosinePrototypeOOD.load(OUT_DIR / "ood_detector_s42.json")
        ood_ens = CosinePrototypeOOD.load(OUT_DIR / "ood_detector_ens2.json")
        v_lg42, _ = predict_waveformer_gpu(m42, val_split.iq, val_split.spec, device)
        val_probs42 = softmax_np(v_lg42, temperature=temp1_r)
        seed_arts = {
            42: {
                "model": m42,
                "temperature": temp1_r,
                "param_count": int(ck42["param_count"]),
                "ood_scorer": ood1_r,
                "conformal_all": ConformalCalibrator(alpha=0.05).fit(val_probs42, val_split.labels),
                "conformal_op": ConformalCalibrator(alpha=0.05).fit(val_probs42[op_vm], val_split.labels[op_vm]),
            },
            137: {
                "model": m137,
                "temperature": float(ck137["temperature"]),
                "param_count": int(ck137["param_count"]),
            },
        }
        print("  Re-evaluating seed_42 arrays for McNemar / Conformal / Confusion (~12s)...", flush=True)
        _, s1_ref_only = _evaluate_model_group([{"name": "seed_42", "model": m42, "temperature": temp1_r, "ood": ood1_r}], device)
        seed42_ref_arr = s1_ref_only["seed_42"]
    else:
        print("\n[Stage 1/5] Training 5 Independent Seeds (42, 137, 2024, 31415, 777)...", flush=True)
        seed_specs: List[Dict[str, Any]] = []
        seed_arts = {}
        for sd in seeds:
            art = train_model_v3_recipe(
                train_split.iq, train_split.labels, train_split.snrs,
                val_split.iq, val_split.spec, val_split.labels, val_split.snrs,
                device=device,
                model_tag=f"Aegis_s{sd}",
                epochs=26,
                seed=sd,
                verbose=True,
            )
            seed_arts[sd] = art
            seed_specs.append(
                {
                    "name": f"seed_{sd}",
                    "model": art["model"],
                    "temperature": art["temperature"],
                    "ood": art["ood_scorer"],
                }
            )

        m42, m137 = seed_arts[42]["model"], seed_arts[137]["model"]
        v_lg42, v_e42 = predict_waveformer_gpu(m42, val_split.iq, val_split.spec, device)
        v_lg137, v_e137 = predict_waveformer_gpu(m137, val_split.iq, val_split.spec, device)
        v_lge, v_ee = 0.5 * (v_lg42 + v_lg137), 0.5 * (v_e42 + v_e137)
        temp_ens = fit_temperature(v_lge, val_split.labels)
        val_dr_iq_l, val_dr_sp_l = [], []
        with torch.no_grad():
            for s_i in range(0, len(val_split.labels), 512):
                e_i = min(len(val_split.labels), s_i + 512)
                aug_c = apply_physics_domain_randomization_gpu(
                    torch.from_numpy(val_split.iq[s_i:e_i]).to(device),
                    torch.from_numpy(val_split.labels[s_i:e_i]).to(device),
                    noise_class_idx=0,
                    strength=1.0,
                )
                i2_g, s2_g = gpu_iq_to_dual_tensors(aug_c, hann_win)
                val_dr_iq_l.append(i2_g.cpu().numpy())
                val_dr_sp_l.append(s2_g.cpu().numpy())
        vd_iq, vd_sp = np.concatenate(val_dr_iq_l), np.concatenate(val_dr_sp_l)
        _, ve42_dr = predict_waveformer_gpu(m42, vd_iq, vd_sp, device)
        _, ve137_dr = predict_waveformer_gpu(m137, vd_iq, vd_sp, device)
        all_ee_val = np.concatenate([v_ee, 0.5 * (ve42_dr + ve137_dr)], axis=0)
        all_y_val = np.concatenate([val_split.labels, val_split.labels], axis=0)
        ood_ens = CosinePrototypeOOD(shrink=0.08, weights=(0.10, 0.45, 0.30, 0.15), knn_k=12).fit(
            v_ee[op_vm], val_split.labels[op_vm], v_lge[op_vm],
            temperature=temp_ens, target_id_percentile=98.5,
            all_snr_embeddings=all_ee_val, all_snr_labels=all_y_val, all_snr_percentile=95.0,
        )
        del vd_iq, vd_sp, val_dr_iq_l, val_dr_sp_l

        print("\n  Evaluating all 5 seeds + Ens2 in a single unseen pass...", flush=True)
        s1_sums, s1_arrays = _evaluate_model_group(seed_specs, device, ensemble_pair=(0, 1, ood_ens, temp_ens))

        seed42_ref_arr = s1_arrays["seed_42"]
        report["stage1_five_seed"] = {
            "seeds": seeds,
            "param_count": seed_arts[42]["param_count"],
            "seed_42": s1_sums["seed_42"],
            "ens2_42_137": s1_sums["Ens2"],
            "per_seed": {f"seed_{sd}": s1_sums[f"seed_{sd}"] for sd in seeds},
            "five_seed_summary": {
                "standard": _aggregate_seed_dicts([s1_sums[f"seed_{sd}"]["standard"] for sd in seeds]),
                "harsh": _aggregate_seed_dicts([s1_sums[f"seed_{sd}"]["harsh"] for sd in seeds]),
                "out_of_support": _aggregate_seed_dicts([s1_sums[f"seed_{sd}"]["out_of_support"] for sd in seeds]),
                "ood_operational": _aggregate_seed_dicts([s1_sums[f"seed_{sd}"]["ood"]["operational"] for sd in seeds]),
            },
        }
        _save_report(report)
        torch.save({"state_dict": copy.deepcopy(seed_arts[42]["model"]).to("cpu").state_dict(), "temperature": seed_arts[42]["temperature"], "param_count": seed_arts[42]["param_count"]}, OUT_DIR / "seed42_ckpt.pt")
        torch.save({"state_dict": copy.deepcopy(seed_arts[137]["model"]).to("cpu").state_dict(), "temperature": seed_arts[137]["temperature"], "param_count": seed_arts[137]["param_count"]}, OUT_DIR / "seed137_ckpt.pt")
        seed_arts[42]["ood_scorer"].save(OUT_DIR / "ood_detector_s42.json")
        ood_ens.save(OUT_DIR / "ood_detector_ens2.json")
        print(
            f"  [5-Seed Mean Std Op] {report['stage1_five_seed']['five_seed_summary']['standard']['operational_snr0_accuracy']} | "
            f"Harsh Op {report['stage1_five_seed']['five_seed_summary']['harsh']['operational_snr0_accuracy']} | "
            f"OOS Op {report['stage1_five_seed']['five_seed_summary']['out_of_support']['operational_snr0_accuracy']} | "
            f"OOD AUROC {report['stage1_five_seed']['five_seed_summary']['ood_operational']['ood_auroc']}",
            flush=True,
        )
        for sd in [2024, 31415, 777]:
            del seed_arts[sd]["model"]
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if "stage2_matched_baselines" in report:
        print("\n[Stage 2A/5] Resuming Stage 2 matched baselines from saved report...", flush=True)
    else:
        print("\n[Stage 2A/5] Training 4 Matched-Recipe Baselines (Identical v3.3 Recipe, seed=42)...", flush=True)
        baseline_builders: List[Tuple[str, Callable[[int], nn.Module]]] = [
            ("ResNet1D_SE", lambda nc: ResNet1D_SE(num_classes=nc)),
            ("CNN_GRU_Baseline", lambda nc: CNN_GRU_Baseline(num_classes=nc)),
            ("SpectroViT_Tiny", lambda nc: SpectroViT_Tiny(num_classes=nc)),
            ("MCLDNN", lambda nc: MCLDNN(num_classes=nc)),
        ]
        base_specs: List[Dict[str, Any]] = []
        for bname, bfn in baseline_builders:
            bart = train_model_v3_recipe(
                train_split.iq, train_split.labels, train_split.snrs,
                val_split.iq, val_split.spec, val_split.labels, val_split.snrs,
                device=device,
                model_builder=bfn,
                model_tag=f"MatchedBase:{bname}",
                epochs=26,
                seed=42,
                verbose=True,
            )
            base_specs.append(
                {
                    "name": bname,
                    "model": bart["model"],
                    "temperature": bart["temperature"],
                    "ood": bart["ood_scorer"],
                    "param_count": bart["param_count"],
                    "train_time_s": bart["train_time_s"],
                }
            )

        b_sums, b_arrays = _evaluate_model_group(base_specs, device)
        mcnemar_vs_ref = {}
        for bname, _ in baseline_builders:
            sp_meta = next(x for x in base_specs if x["name"] == bname)
            b_sums[bname]["param_count"] = sp_meta["param_count"]
            b_sums[bname]["train_time_s"] = sp_meta["train_time_s"]
            mcnemar_vs_ref[bname] = {
                "standard_all_84k": _mcnemar_test(seed42_ref_arr["std_preds"], b_arrays[bname]["std_preds"], seed42_ref_arr["y_std"]),
                "harsh_all_21k": _mcnemar_test(seed42_ref_arr["harsh_preds"], b_arrays[bname]["harsh_preds"], seed42_ref_arr["y_har"]),
            }
        report["stage2_matched_baselines"] = {"models": b_sums, "mcnemar_vs_aegis_seed42": mcnemar_vs_ref}
        _save_report(report)

        for sp in base_specs:
            del sp["model"]
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    ds_rwc = load_heterosignal_rwc()
    ds_amc = load_heterosignal_amc2018a()
    if "stage2_external_matched_benchmarks" in report:
        print("\n[Stage 2B/5] Resuming external matched benchmarks from saved report...", flush=True)
        ext_results = report["stage2_external_matched_benchmarks"]
    else:
        print("\n  Running Matched-Recipe External Dataset Benchmarks (RadChar, RML18-20k USRP, RML16-220k)...", flush=True)
        ext_builders = [
            ("AegisWaveFormer", lambda nc: AegisWaveFormer(num_classes=nc, dim=96, depth=3, num_heads=4, spec_augment=True)),
            ("ResNet1D_SE", lambda nc: ResNet1D_SE(num_classes=nc)),
            ("MCLDNN", lambda nc: MCLDNN(num_classes=nc)),
        ]
        ext_results = {}
        ext_results["RadChar_Pulsed_Radar"] = _eval_external_native_dataset(ds_rwc, ext_builders, device, epochs=24)
        ext_results["RadioML_2018_01a_20k_USRP"] = _eval_external_native_dataset(ds_amc, ext_builders, device, epochs=24)
        ds_rml16 = load_radioml2016_10a()
        ext_results["RadioML_2016_10a_220k"] = _eval_external_native_dataset(
            ds_rml16,
            ext_builders[:2],
            device,
            epochs=16,
        )
        del ds_rml16
        gc.collect()
        report["stage2_external_matched_benchmarks"] = ext_results
        _save_report(report)

    if "stage3_ablations" in report:
        print("\n[Stage 3/5] Resuming Stage 3 ablations from saved report...", flush=True)
    else:
        print("\n[Stage 3/5] Running Controlled Leave-One-Out Ablation Study (6 trained + 1 post-hoc)...", flush=True)
        ablation_configs = [
            ("no_hoc_branch", lambda nc: AegisWaveFormer(num_classes=nc, use_hoc_branch=False, spec_augment=True), True, True, True, True, True),
            ("no_multires_stft", lambda nc: AegisWaveFormer(num_classes=nc, use_multires_stft=False, spec_augment=True), True, True, True, True, True),
            ("no_psd_branch", lambda nc: AegisWaveFormer(num_classes=nc, use_psd_branch=False, spec_augment=True), True, True, True, True, True),
            ("no_physics_dr", lambda nc: AegisWaveFormer(num_classes=nc, spec_augment=True), False, True, True, True, True),
            ("no_outlier_exposure", lambda nc: AegisWaveFormer(num_classes=nc, spec_augment=True), True, False, True, True, True),
            ("ce_only_losses", lambda nc: AegisWaveFormer(num_classes=nc, spec_augment=True), True, True, False, False, False),
        ]
        abl_specs: List[Dict[str, Any]] = []
        for aname, mbf, u_dr, u_oe, u_risk, u_edl, u_sc in ablation_configs:
            aart = train_model_v3_recipe(
                train_split.iq, train_split.labels, train_split.snrs,
                val_split.iq, val_split.spec, val_split.labels, val_split.snrs,
                device=device,
                model_builder=mbf,
                model_tag=f"Abl:{aname}",
                epochs=26,
                seed=42,
                use_domain_rand=u_dr,
                use_oe=u_oe,
                use_defense_risk=u_risk,
                use_edl=u_edl,
                use_supcon=u_sc,
                use_all_snr_dr_ood=True,
                verbose=True,
            )
            abl_specs.append({"name": aname, "model": aart["model"], "temperature": aart["temperature"], "ood": aart["ood_scorer"]})

        abl_sums, _ = _evaluate_model_group(abl_specs, device)
        report["stage3_ablations"] = abl_sums
        _save_report(report)

        for sp in abl_specs:
            del sp["model"]
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print("\n[Stage 4/5] Exporting v3.3 Artifacts & Evaluating Multi-K / Conformal / Zero-Shot Controls...", flush=True)
    art42 = seed_arts[42]
    art137 = seed_arts[137]
    m1: AegisWaveFormer = art42["model"]
    m2: AegisWaveFormer = art137["model"]
    temp1: float = art42["temperature"]
    ood1: CosinePrototypeOOD = art42["ood_scorer"]
    conformal_all: ConformalCalibrator = art42["conformal_all"]
    conformal_op: ConformalCalibrator = art42["conformal_op"]
    val_probs1 = softmax_np(v_lg42, temperature=temp1)
    class_marginals = np.mean(val_probs1, axis=0)

    vb_iq_s, vb_sp_s, vb_y_s, _ = generate_unseen_multiframe_bursts("standard", bursts_per_cell=85, k_frames=16, seed=43_000)
    vb_iq_d, _, vb_y_d, _ = generate_unseen_multiframe_bursts("standard", bursts_per_cell=55, k_frames=16, seed=43_500)
    nb_d = vb_iq_d.shape[0]
    dr_iq_list, dr_sp_list = [], []
    with torch.no_grad():
        for start in range(0, nb_d * 16, 512):
            end = min(nb_d * 16, start + 512)
            aug_c = apply_physics_domain_randomization_gpu(
                torch.from_numpy(vb_iq_d.reshape(nb_d * 16, 2, IQ_LENGTH)[start:end]).to(device),
                torch.from_numpy(np.repeat(vb_y_d, 16)[start:end]).to(device),
                noise_class_idx=0,
                strength=1.0,
            )
            i2_g, s2_g = gpu_iq_to_dual_tensors(aug_c, hann_win)
            dr_iq_list.append(i2_g.cpu().numpy())
            dr_sp_list.append(s2_g.cpu().numpy())
    vb_iq = np.concatenate([vb_iq_s, np.concatenate(dr_iq_list).reshape(nb_d, 16, 2, IQ_LENGTH)], axis=0)
    vb_sp = np.concatenate([vb_sp_s, np.concatenate(dr_sp_list).reshape(nb_d, 16, 2, 64, 64)], axis=0)
    vb_y = np.concatenate([vb_y_s, vb_y_d], axis=0)
    del vb_iq_s, vb_sp_s, vb_iq_d, dr_iq_list, dr_sp_list

    nb_vb = vb_iq.shape[0]
    vb_lg_f, vb_emb_f = predict_waveformer_gpu(m1, vb_iq.reshape(nb_vb * 16, 2, IQ_LENGTH), vb_sp.reshape(nb_vb * 16, 2, 64, 64), device)
    vb_lg = vb_lg_f.reshape(nb_vb, 16, -1)
    vb_emb = vb_emb_f.reshape(nb_vb, 16, -1)
    del vb_sp

    mf_cals: Dict[int, MultiFrameEvidenceCalibrator] = {}
    for kf in (2, 4, 8, 16):
        mf_cals[kf] = MultiFrameEvidenceCalibrator(c_reg=0.25, hidden_dim=64, use_mlp=True).fit(
            vb_lg[:, :kf, :], vb_emb[:, :kf, :], vb_y,
            base_temperature=temp1, class_marginals=class_marginals, val_iq_bursts=vb_iq[:, :kf, :, :],
        )
    mf_bank = MultiFrameCalibratorBank(mf_cals, base_temperature=temp1, class_marginals=class_marginals)
    del vb_iq, vb_lg, vb_emb

    ckpt_path = CHECKPOINTS_DIR / "AegisWaveFormer.pt"
    torch.save({"architecture_version": "v3.3", "state_dict": copy.deepcopy(m1).to("cpu").state_dict(), "temperature": temp1, "param_count": art42["param_count"]}, ckpt_path)
    ood_path = ARTIFACTS_DIR / "ood_detector.json"
    ood1.save(ood_path)
    ood_ens_path = ARTIFACTS_DIR / "ood_detector_ens2.json"
    ood_ens.save(ood_ens_path)
    conf_path = ARTIFACTS_DIR / "conformal_calibrator.json"
    conf_path.write_text(json.dumps({"all_snr": conformal_all.to_dict(), "operational_snr": conformal_op.to_dict()}, indent=2), encoding="utf-8")
    mf_cal_path = ARTIFACTS_DIR / "multiframe_calibrator.json"
    mf_bank.save(mf_cal_path)

    fp32_onnx = ONNX_DIR / "AegisWaveFormer.onnx"
    int8_onnx = ONNX_DIR / "AegisWaveFormer_int8.onnx"
    ens2_onnx = ONNX_DIR / "AegisWaveFormer_ens2.onnx"
    m1_cpu = copy.deepcopy(m1).to("cpu").eval()
    m2_cpu = copy.deepcopy(m2).to("cpu").eval()
    with tempfile.TemporaryDirectory(prefix="pus_v33_ort_") as td:
        ref_npz = Path(td) / "ref.npz"
        onnx_info = export_model_to_onnx(m1_cpu, fp32_onnx, opset_version=17, verify_parity=False, parity_ref_npz=ref_npz)
        ens_mod = _Ens2ExportWrapper(m1_cpu, m2_cpu).eval()
        torch.onnx.export(
            ens_mod, (torch.randn(2, 2, IQ_LENGTH), torch.randn(2, 2, 64, 64)), str(ens2_onnx),
            export_params=True, opset_version=17, do_constant_folding=True,
            input_names=["iq", "spec"], output_names=["logits", "embedding"],
            dynamic_axes={"iq": {0: "batch"}, "spec": {0: "batch"}, "logits": {0: "batch"}, "embedding": {0: "batch"}}, dynamo=False,
        )
        ort_cfg = Path(td) / "ort_cfg.json"
        ort_out = Path(td) / "ort_out.json"
        ort_cfg.write_text(json.dumps({"models": [{"name": "AegisWaveFormer", "onnx_path": str(fp32_onnx), "input_type": "dual", "outputs": ["logits", "embedding"], "parity_ref_npz": str(ref_npz), "quantize_int8": True, "int8_onnx_path": str(int8_onnx)}], "samples_per_class_test": 420, "test_seed": 44}), encoding="utf-8")
        subprocess.run([sys.executable, "-m", "passive_shield.benchmark.ort_worker", "--task", "bench_all", "--config-json", str(ort_cfg), "--output-path", str(ort_out)], cwd=str(ROOT), check=True)
        ort_par = json.loads(ort_out.read_text(encoding="utf-8"))
        onnx_info.update(ort_par["models"]["AegisWaveFormer"]["parity"])
    del m1_cpu, m2_cpu

    std_op_mask = seed42_ref_arr["snr_std"] >= 0.0
    conf_std_all = conformal_all.evaluate(seed42_ref_arr["std_probs"], seed42_ref_arr["y_std"], seed42_ref_arr["std_flags"].astype(np.float32), 0.5)
    conf_std_op = conformal_op.evaluate(seed42_ref_arr["std_probs"][std_op_mask], seed42_ref_arr["y_std"][std_op_mask], seed42_ref_arr["std_flags"][std_op_mask].astype(np.float32), 0.5)
    conf_harsh_all = conformal_all.evaluate(seed42_ref_arr["harsh_probs"], seed42_ref_arr["y_har"], seed42_ref_arr["harsh_flags"].astype(np.float32), 0.5)
    cm_105k = confusion_matrix(
        np.concatenate([seed42_ref_arr["y_std"], seed42_ref_arr["y_har"]]),
        np.concatenate([seed42_ref_arr["std_preds"], seed42_ref_arr["harsh_preds"]]),
        labels=list(range(len(SIGNAL_CLASSES))),
    ).tolist()
    cm_105k_op = confusion_matrix(
        np.concatenate([seed42_ref_arr["y_std"][std_op_mask], seed42_ref_arr["y_har"][seed42_ref_arr["snr_har"] >= 0.0]]),
        np.concatenate([seed42_ref_arr["std_preds"][std_op_mask], seed42_ref_arr["harsh_preds"][seed42_ref_arr["snr_har"] >= 0.0]]),
        labels=list(range(len(SIGNAL_CLASSES))),
    ).tolist()

    def _eval_bursts_gpu(iq_b: np.ndarray, sp_b: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        nb, kf = iq_b.shape[0], iq_b.shape[1]
        lg, emb = predict_waveformer_gpu(m1, iq_b.reshape(nb * kf, 2, IQ_LENGTH), sp_b.reshape(nb * kf, 2, 64, 64), device)
        fg, sc = ood1.is_ood_snr_aware(emb, lg, temperature=ood1.temperature)
        return lg.reshape(nb, kf, -1), emb.reshape(nb, kf, -1), sc.reshape(nb, kf), fg.reshape(nb, kf)

    ms_iq, ms_sp, ms_y, ms_snr = generate_unseen_multiframe_bursts("standard", bursts_per_cell=80, k_frames=16, seed=990_000)
    ms_lg, ms_emb, ms_ood, ms_fg = _eval_bursts_gpu(ms_iq, ms_sp)
    del ms_sp
    mh_iq, mh_sp, mh_y, mh_snr = generate_unseen_multiframe_bursts("harsh", bursts_per_cell=80, k_frames=16, seed=991_000)
    mh_lg, mh_emb, mh_ood, _ = _eval_bursts_gpu(mh_iq, mh_sp)
    del mh_sp
    mo_iq, mo_sp, _, mo_snr = generate_unseen_multiframe_bursts("ood", bursts_per_cell=80, k_frames=16, seed=992_000)
    mo_lg, mo_emb, mo_ood, _ = _eval_bursts_gpu(mo_iq, mo_sp)
    del mo_sp, mo_iq

    mf_summary: Dict[str, Any] = {"standard": {}, "harsh": {}, "ood": {}}
    mf_summary["standard"]["K1"] = _summarize_metrics(softmax_np(ms_lg[:, 0, :], temp1), ms_y, ms_snr, EVAL_SNR_LEVELS_DB)
    mf_summary["harsh"]["K1"] = _summarize_metrics(softmax_np(mh_lg[:, 0, :], temp1), mh_y, mh_snr, HARSH_OFFGRID_SNRS_DB)
    o1_all = evaluate_ood_detection(ms_ood[:, 0], mo_ood[:, 0])
    o1_op = evaluate_ood_detection(ms_ood[ms_snr >= 0.0, 0], mo_ood[mo_snr >= 0.0, 0])
    mf_summary["ood"]["K1"] = {"all_auroc": o1_all["ood_auroc"], "all_fpr95": o1_all["ood_fpr95"], "op_auroc": o1_op["ood_auroc"], "op_fpr95": o1_op["ood_fpr95"]}

    for kf in (2, 4, 8, 16):
        cal = mf_cals[kf]
        fs = cal.predict(ms_lg[:, :kf, :], ms_emb[:, :kf, :], ms_ood[:, :kf], iq_bursts=ms_iq[:, :kf, :, :])
        fh = cal.predict(mh_lg[:, :kf, :], mh_emb[:, :kf, :], mh_ood[:, :kf], iq_bursts=mh_iq[:, :kf, :, :])
        ood_f_s = fs["ood_score"]
        ood_f_o = (0.75 * np.mean(mo_ood[:, :kf], axis=1) + 0.25 * np.max(mo_ood[:, :kf], axis=1)).astype(np.float32)
        mf_summary["standard"][f"K{kf}"] = _summarize_metrics(fs["probs"], ms_y, ms_snr, EVAL_SNR_LEVELS_DB)
        mf_summary["harsh"][f"K{kf}"] = _summarize_metrics(fh["probs"], mh_y, mh_snr, HARSH_OFFGRID_SNRS_DB)
        oa = evaluate_ood_detection(ood_f_s, ood_f_o)
        oo = evaluate_ood_detection(ood_f_s[ms_snr >= 0.0], ood_f_o[mo_snr >= 0.0])
        mf_summary["ood"][f"K{kf}"] = {"all_auroc": oa["ood_auroc"], "all_fpr95": oa["ood_fpr95"], "op_auroc": oo["ood_auroc"], "op_fpr95": oo["ood_fpr95"]}
    del ms_iq, mh_iq

    def _zs_probe(iq_c_arr: np.ndarray) -> Dict[str, Any]:
        pl, ol, fg_l, fu_l = [], [], [], []
        for s in range(0, len(iq_c_arr), 3000):
            i2, s2 = batch_complex_to_dual(iq_c_arr[s : s + 3000])
            lg, emb = predict_waveformer_gpu(m1, i2, s2, device, batch_size=512)
            pl.append(softmax_np(lg, temperature=temp1))
            fg, sc = ood1.is_ood_snr_aware(emb, lg, temperature=ood1.temperature)
            ol.append(sc)
            fg_l.append(fg)
            fu_l.append(sc >= ood1.threshold)
        pr, od = np.concatenate(pl), np.concatenate(ol)
        f_g, f_u = np.concatenate(fg_l), np.concatenate(fu_l)
        preds = np.argmax(pr, axis=1)
        return {
            "n_samples": int(len(iq_c_arr)),
            "benign_rate": round(float(np.mean(np.isin(preds, BENIGN_CLASS_IDS))), 4),
            "threat_flag_rate": round(float(np.mean(np.isin(preds, THREAT_CLASS_IDS))), 4),
            "ood_flag_rate_snr_aware": round(float(np.mean(f_g)), 4),
            "ood_flag_rate_ungated": round(float(np.mean(f_u)), 4),
            "combined_threat_or_ood_rate": round(float(np.mean(np.isin(preds, THREAT_CLASS_IDS) | f_g)), 4),
            "mean_ood_score": round(float(np.mean(od)), 4),
        }

    iwr_data = download_and_load_ti_iwr1642(max_windows=12000)
    zs_iwr = _zs_probe(iwr_data["iq_c"])
    rwc_all_c = np.concatenate([ds_rwc.iq_train_c, ds_rwc.iq_val_c, ds_rwc.iq_test_c], axis=0)
    rwc_all_s = np.concatenate([ds_rwc.snr_train, ds_rwc.snr_val, ds_rwc.snr_test], axis=0)
    zs_rwc = _zs_probe(rwc_all_c[rwc_all_s >= 0.0])

    amc_test_iq = ds_amc.iq_test_c
    amc_test_snr = ds_amc.snr_test
    amc_test_y = ds_amc.y_test
    usrp_noise_iq = amc_test_iq[amc_test_snr <= -18.0]
    benign_comm_names = {"BPSK", "QPSK", "16QAM", "64QAM", "OQPSK", "GMSK", "FM"}
    benign_comm_ids = [i for i, m in enumerate(ds_amc.class_names) if m in benign_comm_names]
    usrp_comm_mask = np.isin(amc_test_y, benign_comm_ids) & (amc_test_snr >= 0.0) & (amc_test_snr <= 14.0)
    usrp_comm_iq = amc_test_iq[usrp_comm_mask]
    zs_usrp_noise = _zs_probe(usrp_noise_iq)
    zs_usrp_comm = _zs_probe(usrp_comm_iq)

    report["stage4_calibration_multik_zeroshot"] = {
        "model_specs": {
            "param_count": art42["param_count"],
            "temperature": round(float(temp1), 4),
            "ood_threshold": round(float(ood1.threshold), 4),
            "ood_all_snr_knn_threshold": round(float(ood1.all_snr_knn_threshold), 4) if ood1.all_snr_knn_threshold is not None else None,
            "onnx_fp32": onnx_info,
            "onnx_int8": ort_par["models"]["AegisWaveFormer"]["onnx_int8"],
        },
        "conformal": {"std_all_snr": conf_std_all, "std_operational": conf_std_op, "harsh_all_snr": conf_harsh_all},
        "combined_105k_confusion_matrix": cm_105k,
        "combined_op_confusion_matrix": cm_105k_op,
        "unseen_multiframe_fusion": {"standard_bursts": 3360, "harsh_bursts": 2880, "ood_bursts": 1680, **mf_summary},
        "zero_shot_probes": {
            "ti_iwr1642_12k": zs_iwr,
            "radchar_op_zero_shot": zs_rwc,
            "usrp_ota_thermal_noise_neg_ctrl": zs_usrp_noise,
            "usrp_ota_benign_comms_neg_ctrl": zs_usrp_comm,
        },
    }
    _save_report(report)

    del m1, m2, rwc_all_c, rwc_all_s
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print("\n[Stage 5/5] Running Isolated CPU ONNX + Non-Oracle 100 Std / 25 Harsh MC + Waveform-CFAR Verification...", flush=True)
    with tempfile.TemporaryDirectory(prefix="pus_v33_mc_") as tmp_d:
        cfg_p = Path(tmp_d) / "mc_cfg.json"
        out_p = Path(tmp_d) / "mc_out.json"
        cfg_p.write_text(
            json.dumps(
                {
                    "fp32_onnx_path": str(fp32_onnx),
                    "int8_onnx_path": str(int8_onnx),
                    "ood_detector_path": str(ood_path),
                    "std_per_class": 14000,
                    "harsh_per_class": 3500,
                    "ood_per_family": 5000,
                    "mc_runs": 100,
                    "harsh_mc_runs": 25,
                }
            ),
            encoding="utf-8",
        )
        subprocess.run(
            [sys.executable, "-m", "passive_shield.evaluation.massive_ort_worker", "--config-json", str(cfg_p), "--output-json", str(out_p)],
            cwd=str(ROOT),
            check=True,
        )
        onnx_worker_res = json.loads(out_p.read_text(encoding="utf-8"))

    report["stage5_onnx_and_city_shield"] = onnx_worker_res
    report["total_wall_time_s"] = round(time.perf_counter() - t_wall, 2)
    _save_report(report)

    total_unseen = (
        84000 + 20988 + 14994
        + 12600
        + 3360 * 16 + 2880 * 16 + 1680 * 16
        + int(iwr_data["n_samples"])
        + int(zs_usrp_noise["n_samples"]) + int(zs_usrp_comm["n_samples"])
        + int(ext_results["RadChar_Pulsed_Radar"]["n_test"])
        + int(ext_results["RadioML_2018_01a_20k_USRP"]["n_test"])
        + int(ext_results["RadioML_2016_10a_220k"]["n_test"])
    )
    v3_compat = {
        "project": "Passive Urban Shield (KALKAN-PASIF) — AegisWaveFormer v3.3 Archival Report",
        "architecture_version": "v3.3",
        "hardware": report["hardware"],
        "total_unseen_test_samples": int(total_unseen),
        "model_specs": report["stage4_calibration_multik_zeroshot"]["model_specs"],
        "unseen_sim_standard": {
            "total_samples": 84000,
            "seed": 900000,
            "single_frame_v3": report["stage1_five_seed"]["seed_42"]["standard"],
            "single_frame_ens2": report["stage1_five_seed"]["ens2_42_137"]["standard"],
            "conformal_all_snr": conf_std_all,
            "conformal_operational": conf_std_op,
        },
        "unseen_sim_harsh": {
            "total_samples": 20988,
            "seed": 950000,
            "single_frame_v3": report["stage1_five_seed"]["seed_42"]["harsh"],
            "single_frame_ens2": report["stage1_five_seed"]["ens2_42_137"]["harsh"],
            "conformal_all_snr": conf_harsh_all,
        },
        "unseen_sim_out_of_support": {
            "total_samples": 12600,
            "seed": 960000,
            "single_frame_v3": report["stage1_five_seed"]["seed_42"]["out_of_support"],
            "single_frame_ens2": report["stage1_five_seed"]["ens2_42_137"]["out_of_support"],
        },
        "unseen_sim_ood": {
            "total_samples": 14994,
            "seed": 980000,
            "single_frame_v3": {
                "all_auroc": report["stage1_five_seed"]["seed_42"]["ood"]["all_snr"]["ood_auroc"],
                "all_fpr95": report["stage1_five_seed"]["seed_42"]["ood"]["all_snr"]["ood_fpr95"],
                "op_auroc": report["stage1_five_seed"]["seed_42"]["ood"]["operational"]["ood_auroc"],
                "op_fpr95": report["stage1_five_seed"]["seed_42"]["ood"]["operational"]["ood_fpr95"],
            },
            "single_frame_ens2": {
                "all_auroc": report["stage1_five_seed"]["ens2_42_137"]["ood"]["all_snr"]["ood_auroc"],
                "all_fpr95": report["stage1_five_seed"]["ens2_42_137"]["ood"]["all_snr"]["ood_fpr95"],
                "op_auroc": report["stage1_five_seed"]["ens2_42_137"]["ood"]["operational"]["ood_auroc"],
                "op_fpr95": report["stage1_five_seed"]["ens2_42_137"]["ood"]["operational"]["ood_fpr95"],
            },
            "per_family_op_metrics": report["stage1_five_seed"]["seed_42"]["ood"]["per_family_op"],
        },
        "unseen_multiframe_fusion": report["stage4_calibration_multik_zeroshot"]["unseen_multiframe_fusion"],
        "combined_105k_confusion_matrix": cm_105k,
        "combined_op_confusion_matrix": cm_105k_op,
        "zero_shot_real_hardware": {
            "ti_iwr1642_12k": zs_iwr,
            "radchar_op_zero_shot": zs_rwc,
            "usrp_ota_thermal_noise_neg_ctrl": zs_usrp_noise,
            "usrp_ota_benign_comms_neg_ctrl": zs_usrp_comm,
        },
        "real_datasets_native": {
            "RadChar_Pulsed_Radar": {"n_classes": 5, "n_test": ext_results["RadChar_Pulsed_Radar"]["n_test"], **ext_results["RadChar_Pulsed_Radar"]["models"]["AegisWaveFormer"]},
            "RadioML_2018_01a_OTA_USRP": {"n_classes": 24, "n_test": ext_results["RadioML_2018_01a_20k_USRP"]["n_test"], **ext_results["RadioML_2018_01a_20k_USRP"]["models"]["AegisWaveFormer"]},
            "RadioML_2016_10a_220k": {"n_classes": 11, "n_test": ext_results["RadioML_2016_10a_220k"]["n_test"], **ext_results["RadioML_2016_10a_220k"]["models"]["AegisWaveFormer"]},
        },
        "onnx_worker_results": onnx_worker_res,
        "total_wall_time_s": report["total_wall_time_s"],
    }
    v3_compat_path = ARTIFACTS_DIR / "v3_upgrade" / "v3_massive_unseen_report.json"
    v3_compat_path.parent.mkdir(parents=True, exist_ok=True)
    v3_compat_path.write_text(json.dumps(v3_compat, indent=2), encoding="utf-8")

    (PKG_DIR / "models").mkdir(parents=True, exist_ok=True)
    (PKG_DIR / "reports").mkdir(parents=True, exist_ok=True)
    for src, dst_path in [
        (fp32_onnx, PKG_DIR / "models" / "AegisWaveFormer.onnx"),
        (int8_onnx, PKG_DIR / "models" / "AegisWaveFormer_int8.onnx"),
        (ens2_onnx, PKG_DIR / "models" / "AegisWaveFormer_ens2.onnx"),
        (ckpt_path, PKG_DIR / "models" / "AegisWaveFormer.pt"),
        (ood_path, PKG_DIR / "models" / "ood_detector.json"),
        (ood_ens_path, PKG_DIR / "models" / "ood_detector_ens2.json"),
        (conf_path, PKG_DIR / "models" / "conformal_calibrator.json"),
        (mf_cal_path, PKG_DIR / "models" / "multiframe_calibrator.json"),
        (REPORT_PATH, PKG_DIR / "reports" / "archival_benchmark_report.json"),
        (v3_compat_path, PKG_DIR / "reports" / "v3_massive_unseen_report.json"),
    ]:
        if src.resolve() != dst_path.resolve():
            shutil.copy2(src, dst_path)

    print(f"\n=== ALL 5 STAGES COMPLETE in {report['total_wall_time_s']:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
