"""Buyuk olcekli ONNX degerlendirme ve sehir kalkani Monte Carlo isci modulu."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Dict, List

import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from passive_shield.config import BENIGN_CLASS_IDS, THREAT_CLASS_IDS
from passive_shield.evaluation.unseen_stress import (
    HARSH_OFFGRID_SNRS_DB,
    iter_unseen_harsh_chunks,
    iter_unseen_ood_chunks,
    iter_unseen_standard_chunks,
    run_randomized_city_scenario,
)
from passive_shield.models.calibration import CosinePrototypeOOD, compute_ece, evaluate_ood_detection, softmax_np
from sklearn.metrics import f1_score


def _make_session(onnx_path: Path) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.intra_op_num_threads = min(8, os.cpu_count() or 4)
    return ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])


def _eval_onnx_on_stream(
    sess: ort.InferenceSession,
    ood_detector: CosinePrototypeOOD,
    chunk_iter,
    has_emb: bool,
    batch_size: int = 512,
) -> Dict[str, Any]:
    probs_all: List[np.ndarray] = []
    labels_all: List[np.ndarray] = []
    snrs_all: List[np.ndarray] = []
    ood_all: List[np.ndarray] = []
    ood_flags_all: List[np.ndarray] = []

    t0 = time.perf_counter()
    total_samples = 0
    for chunk in chunk_iter:
        n = len(chunk.labels)
        total_samples += n
        for i in range(0, n, batch_size):
            feed = {"iq": chunk.iq[i : i + batch_size], "spec": chunk.spec[i : i + batch_size]}
            if has_emb:
                logits, emb = sess.run(["logits", "embedding"], feed)
                flags, ood_s = ood_detector.is_ood_snr_aware(emb, logits, temperature=ood_detector.temperature)
            else:
                logits = sess.run(["logits"], feed)[0]
                ood_s = np.zeros(len(logits), dtype=np.float32)
                flags = np.zeros(len(logits), dtype=bool)
            probs = softmax_np(logits, temperature=ood_detector.temperature)
            probs_all.append(probs.astype(np.float32))
            ood_all.append(ood_s.astype(np.float32))
            ood_flags_all.append(flags.astype(bool))
        labels_all.append(chunk.labels)
        snrs_all.append(chunk.snrs)

    infer_s = time.perf_counter() - t0
    probs_np = np.concatenate(probs_all, axis=0)
    labels_np = np.concatenate(labels_all, axis=0)
    snrs_np = np.concatenate(snrs_all, axis=0)
    ood_np = np.concatenate(ood_all, axis=0)
    flags_np = np.concatenate(ood_flags_all, axis=0)
    preds = np.argmax(probs_np, axis=1)

    op_mask = snrs_np >= 0.0
    low_mask = snrs_np <= -5.0
    is_true_threat = np.isin(labels_np, THREAT_CLASS_IDS)
    is_pred_threat = np.isin(preds, THREAT_CLASS_IDS)
    is_true_benign = np.isin(labels_np, BENIGN_CLASS_IDS)

    return {
        "n_samples": int(total_samples),
        "inference_only_sec": round(infer_s, 3),
        "sustained_sps": round(total_samples / max(infer_s, 1e-6), 1),
        "overall_accuracy": round(float(np.mean(preds == labels_np)), 4),
        "macro_f1": round(float(f1_score(labels_np, preds, average="macro")), 4),
        "op_accuracy": round(float(np.mean(preds[op_mask] == labels_np[op_mask])), 4),
        "low_snr_accuracy": round(float(np.mean(preds[low_mask] == labels_np[low_mask])), 4),
        "operational_threat_miss_rate": round(float(np.mean(~is_pred_threat[is_true_threat & op_mask])), 4)
        if np.any(is_true_threat & op_mask)
        else 0.0,
        "operational_false_alarm_rate": round(float(np.mean(is_pred_threat[is_true_benign & op_mask])), 4)
        if np.any(is_true_benign & op_mask)
        else 0.0,
        "ece": round(compute_ece(probs_np, labels_np), 4),
        "id_low_snr_false_ood_rate": round(float(np.mean(flags_np[low_mask])), 4) if np.any(low_mask) else 0.0,
        "id_op_false_ood_rate": round(float(np.mean(flags_np[op_mask])), 4) if np.any(op_mask) else 0.0,
        "ood_scores": ood_np,
        "snrs": snrs_np,
    }


def run_massive_onnx_and_mc(cfg: Dict[str, Any]) -> Dict[str, Any]:
    fp32_path = Path(cfg["fp32_onnx_path"])
    int8_path = Path(cfg["int8_onnx_path"])
    ood_path = Path(cfg["ood_detector_path"])
    ood_detector = CosinePrototypeOOD.load(ood_path)

    sess_fp32 = _make_session(fp32_path)
    has_emb_fp32 = "embedding" in {o.name for o in sess_fp32.get_outputs()}

    std_per_cls = int(cfg.get("std_per_class", 14000))
    harsh_per_cls = int(cfg.get("harsh_per_class", 3500))
    ood_per_fam = int(cfg.get("ood_per_family", 5000))

    std_fp32 = _eval_onnx_on_stream(
        sess_fp32,
        ood_detector,
        iter_unseen_standard_chunks(samples_per_class=std_per_cls, chunk_size=4200, seed=900_000, include_features=False),
        has_emb=has_emb_fp32,
    )
    harsh_fp32 = _eval_onnx_on_stream(
        sess_fp32,
        ood_detector,
        iter_unseen_harsh_chunks(samples_per_class=harsh_per_cls, chunk_size=4200, seed=950_000, include_features=False),
        has_emb=has_emb_fp32,
    )

    ood_scores_list, ood_snrs_list, ood_flags_list = [], [], []
    for chunk, _ in iter_unseen_ood_chunks(samples_per_family=ood_per_fam, chunk_size=5000, seed=980_000, include_features=False):
        for i in range(0, len(chunk.labels), 512):
            feed = {"iq": chunk.iq[i : i + 512], "spec": chunk.spec[i : i + 512]}
            logits, emb = sess_fp32.run(["logits", "embedding"], feed)
            flags, ood_s = ood_detector.is_ood_snr_aware(emb, logits, temperature=ood_detector.temperature)
            ood_scores_list.append(ood_s)
            ood_flags_list.append(flags)
        ood_snrs_list.append(chunk.snrs)
    ood_s_np = np.concatenate(ood_scores_list, axis=0)
    ood_snr_np = np.concatenate(ood_snrs_list, axis=0)
    ood_flags_np = np.concatenate(ood_flags_list, axis=0)
    id_op = std_fp32["ood_scores"][std_fp32["snrs"] >= 0.0]
    ood_op = ood_s_np[ood_snr_np >= 0.0]
    ood_all_m = evaluate_ood_detection(std_fp32["ood_scores"], ood_s_np)
    ood_op_m = evaluate_ood_detection(id_op, ood_op)
    ood_op_m["snr_aware_op_tpr"] = round(float(np.mean(ood_flags_np[ood_snr_np >= 0.0])), 4)

    sess_int8 = _make_session(int8_path)
    has_emb_int8 = "embedding" in {o.name for o in sess_int8.get_outputs()}
    std_int8 = _eval_onnx_on_stream(
        sess_int8,
        ood_detector,
        iter_unseen_standard_chunks(samples_per_class=std_per_cls, chunk_size=4200, seed=900_000, include_features=False),
        has_emb=has_emb_int8,
    )
    harsh_int8 = _eval_onnx_on_stream(
        sess_int8,
        ood_detector,
        iter_unseen_harsh_chunks(samples_per_class=harsh_per_cls, chunk_size=4200, seed=950_000, include_features=False),
        has_emb=has_emb_int8,
    )
    int8_ood_scores_list, int8_ood_snrs_list, int8_ood_flags_list = [], [], []
    if has_emb_int8:
        for chunk, _ in iter_unseen_ood_chunks(samples_per_family=ood_per_fam, chunk_size=5000, seed=980_000, include_features=False):
            for i in range(0, len(chunk.labels), 512):
                feed = {"iq": chunk.iq[i : i + 512], "spec": chunk.spec[i : i + 512]}
                logits, emb = sess_int8.run(["logits", "embedding"], feed)
                flags, ood_s = ood_detector.is_ood_snr_aware(emb, logits, temperature=ood_detector.temperature)
                int8_ood_scores_list.append(ood_s)
                int8_ood_flags_list.append(flags)
            int8_ood_snrs_list.append(chunk.snrs)
        i8_ood_s_np = np.concatenate(int8_ood_scores_list, axis=0)
        i8_ood_snr_np = np.concatenate(int8_ood_snrs_list, axis=0)
        i8_ood_f_np = np.concatenate(int8_ood_flags_list, axis=0)
        int8_ood_all_m = evaluate_ood_detection(std_int8["ood_scores"], i8_ood_s_np)
        int8_ood_op_m = evaluate_ood_detection(
            std_int8["ood_scores"][std_int8["snrs"] >= 0.0],
            i8_ood_s_np[i8_ood_snr_np >= 0.0],
        )
        int8_ood_op_m["snr_aware_op_tpr"] = round(float(np.mean(i8_ood_f_np[i8_ood_snr_np >= 0.0])), 4)
    else:
        int8_ood_all_m = {"ood_auroc": 0.0, "ood_fpr95": 1.0}
        int8_ood_op_m = {"ood_auroc": 0.0, "ood_fpr95": 1.0}

    rng = np.random.default_rng(12345)
    f_b1 = {"iq": rng.standard_normal((1, 2, 1024)).astype(np.float32), "spec": rng.standard_normal((1, 2, 64, 64)).astype(np.float32)}
    f_b256 = {"iq": rng.standard_normal((256, 2, 1024)).astype(np.float32), "spec": rng.standard_normal((256, 2, 64, 64)).astype(np.float32)}

    def _bench_sess(s: ort.InferenceSession) -> Dict[str, float]:
        for _ in range(20):
            _ = s.run(["logits"], f_b1)
        b1_lat = []
        for _ in range(200):
            t0 = time.perf_counter()
            _ = s.run(["logits"], f_b1)
            b1_lat.append((time.perf_counter() - t0) * 1000.0)
        for _ in range(5):
            _ = s.run(["logits"], f_b256)
        t0 = time.perf_counter()
        for _ in range(20):
            _ = s.run(["logits"], f_b256)
        dt = time.perf_counter() - t0
        arr = np.asarray(b1_lat)
        return {
            "b1_p50_ms": round(float(np.percentile(arr, 50)), 3),
            "b1_p95_ms": round(float(np.percentile(arr, 95)), 3),
            "b256_sps": round((20 * 256) / max(dt, 1e-6), 1),
        }

    mc_runs = int(cfg.get("mc_runs", 100))
    harsh_mc_runs = int(cfg.get("harsh_mc_runs", 25))

    def live_onnx_clf(iq_2ch: np.ndarray, spec_2ch: np.ndarray):
        feed = {"iq": iq_2ch[None, ...], "spec": spec_2ch[None, ...]}
        logits, emb = sess_fp32.run(["logits", "embedding"], feed)
        flags, ood_s_arr = ood_detector.is_ood_snr_aware(emb, logits, temperature=ood_detector.temperature)
        ood_s = float(ood_s_arr[0]) if bool(flags[0]) else min(float(ood_s_arr[0]), float(ood_detector.threshold) - 1e-4)
        probs = softmax_np(logits, temperature=ood_detector.temperature)[0]
        pred_idx = int(np.argmax(probs))
        threat_prob = float(np.sum(probs[list(THREAT_CLASS_IDS)]))
        return pred_idx, threat_prob, ood_s

    mc_results = []
    for i in range(mc_runs):
        inc_ood = (i % 2 == 1)
        mc_results.append(
            run_randomized_city_scenario(
                seed=5000 + i,
                classifier_fn=live_onnx_clf,
                ood_threshold=ood_detector.threshold,
                include_ood_jammer=inc_ood,
                harsh_esm_channel=False,
                verify_waveform_pcl=(i < 10),
            )
        )

    harsh_mc_results = []
    for i in range(harsh_mc_runs):
        harsh_mc_results.append(
            run_randomized_city_scenario(
                seed=6000 + i,
                classifier_fn=live_onnx_clf,
                ood_threshold=ood_detector.threshold,
                include_ood_jammer=(i % 2 == 1),
                harsh_esm_channel=True,
                verify_waveform_pcl=False,
            )
        )

    def _agg_mc(runs: List[Dict]) -> Dict[str, Any]:
        rm = [r["overall_rmse_m"] for r in runs if np.isfinite(r["overall_rmse_m"])]
        srm = [r["stealth_rmse_m"] for r in runs if np.isfinite(r["stealth_rmse_m"])]
        ct = [r["mean_continuity"] for r in runs]
        td = [r["avg_tdoa_error_m"] for r in runs if np.isfinite(r["avg_tdoa_error_m"])]
        ds = [r["avg_dsi_suppression_db"] for r in runs]
        fa = int(sum(r["false_alarm_tracks"] for r in runs))
        oruns = [r for r in runs if r["include_ood_jammer"]]
        orec = float(np.mean([r["ood_tracked"] for r in oruns])) if oruns else 0.0
        wf_list = [r["waveform_cfar_stats"] for r in runs if "waveform_cfar_stats" in r]
        out_d: Dict[str, Any] = {
            "num_runs": len(runs),
            "mean_rmse_m": round(float(np.mean(rm)), 2) if rm else float("nan"),
            "median_rmse_m": round(float(np.median(rm)), 2) if rm else float("nan"),
            "p95_rmse_m": round(float(np.percentile(rm, 95)), 2) if rm else float("nan"),
            "stealth_mean_rmse_m": round(float(np.mean(srm)), 2) if srm else float("nan"),
            "mean_continuity": round(float(np.mean(ct)), 4) if ct else 0.0,
            "mean_tdoa_error_m": round(float(np.mean(td)), 2) if td else float("nan"),
            "mean_dsi_suppression_db": round(float(np.mean(ds)), 2) if ds else 0.0,
            "total_false_alarm_tracks": fa,
            "ood_intrusion_runs": len(oruns),
            "ood_quarantine_track_recall": round(orec, 4),
            "per_run_rmses": [round(float(x), 2) for x in rm],
            "per_run_continuities": [round(float(x), 4) for x in ct],
        }
        if wf_list:
            wf_errs = [w["waveform_mean_err_m"] for w in wf_list if np.isfinite(w["waveform_mean_err_m"])]
            out_d["waveform_cfar_verification"] = {
                "snapshots_checked": len(wf_list),
                "mean_3station_dsi_db": round(float(np.mean([w["mean_dsi_db"] for w in wf_list])), 2),
                "mean_waveform_target_recall": round(float(np.mean([w["waveform_recall"] for w in wf_list])), 4),
                "mean_waveform_deghosted_err_m": round(float(np.mean(wf_errs)), 2) if wf_errs else float("nan"),
            }
        return out_d

    for d in (std_fp32, harsh_fp32, std_int8, harsh_int8):
        d.pop("ood_scores", None)
        d.pop("snrs", None)

    return {
        "onnxruntime_version": ort.__version__,
        "cpu_threads": min(8, os.cpu_count() or 4),
        "fp32_unseen_standard": std_fp32,
        "fp32_unseen_harsh": harsh_fp32,
        "fp32_ood_all_snr": ood_all_m,
        "fp32_ood_operational": ood_op_m,
        "int8_unseen_standard": std_int8,
        "int8_unseen_harsh": harsh_int8,
        "int8_ood_all_snr": int8_ood_all_m,
        "int8_ood_operational": int8_ood_op_m,
        "runtime_bench": {
            "onnx_fp32_cpu": _bench_sess(sess_fp32),
            "onnx_int8_cpu": _bench_sess(sess_int8),
        },
        "monte_carlo_city_shield": _agg_mc(mc_results),
        "monte_carlo_harsh_esm_city_shield": _agg_mc(harsh_mc_results),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config-json", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    args = parser.parse_args()
    cfg = json.loads(args.config_json.read_text(encoding="utf-8"))
    res = run_massive_onnx_and_mc(cfg)
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
