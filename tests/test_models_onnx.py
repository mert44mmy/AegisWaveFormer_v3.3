"""Tum sinir agi mimarileri, ONNX parite, kalibrasyon ve OOD birim testleri."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from passive_shield.benchmark.onnx_pipeline import export_model_to_onnx
from passive_shield.benchmark.trainer import build_all_torch_models
from passive_shield.config import IQ_LENGTH, SIGNAL_CLASSES, SPEC_FREQ_BINS, SPEC_TIME_FRAMES
from passive_shield.models.aegis_waveformer import AegisWaveFormer
from passive_shield.models.baselines import RFFeatureSVM
from passive_shield.models.calibration import (
    CosinePrototypeOOD,
    compute_defense_metrics,
    compute_ece,
    evaluate_ood_detection,
    fit_temperature,
    free_energy_ood_score,
    softmax_np,
)


def test_all_torch_models_forward_and_backward():
    iq = torch.randn(4, 2, IQ_LENGTH)
    spec = torch.randn(4, 2, SPEC_FREQ_BINS, SPEC_TIME_FRAMES)
    y = torch.randint(0, len(SIGNAL_CLASSES), (4,))
    loss_fn = torch.nn.CrossEntropyLoss()

    for model in build_all_torch_models(num_classes=len(SIGNAL_CLASSES)):
        model.train()
        if model.input_type == "iq":
            logits = model(iq)
        elif model.input_type == "spec":
            logits = model(spec)
        else:
            logits = model(iq, spec)
        assert logits.shape == (4, len(SIGNAL_CLASSES)), f"{model.name} bad shape {logits.shape}"
        loss = loss_fn(logits, y)
        loss.backward()
        grad_norm = sum(float(p.grad.abs().sum()) for p in model.parameters() if p.grad is not None)
        assert grad_norm > 0.0, f"{model.name} had zero gradients!"


def test_onnx_export_and_exact_parity_all_models(tmp_path: Path):
    for model in build_all_torch_models(num_classes=len(SIGNAL_CLASSES)):
        onnx_file = tmp_path / f"{model.name}.onnx"
        info = export_model_to_onnx(model, onnx_file, opset_version=17)
        assert onnx_file.exists()
        assert info["parity_passed"], f"{model.name} ONNX parity failed: diff={info['parity_max_abs_diff']}"
        assert info["onnx_size_mb"] > 0.0
        if isinstance(model, AegisWaveFormer):
            assert info["outputs"] == ["logits", "embedding"]
            assert info["embedding_parity_max_abs_diff"] < 1e-3


def test_svm_baseline_fit_and_ood():
    rng = np.random.default_rng(9)
    X = rng.normal(0.0, 1.0, size=(120, 32)).astype(np.float32)
    y = np.repeat(np.arange(6), 20)
    for c in range(6):
        X[y == c, c] += 4.0
    svm = RFFeatureSVM(C=2.0, random_state=9).fit(X, y)
    probs = svm.predict_proba(X)
    assert probs.shape == (120, 6)
    np.testing.assert_allclose(probs.sum(axis=1), 1.0, atol=1e-4)
    assert svm.ood_score(X).shape == (120,)


def test_temperature_scaling_and_cosine_prototype_ood():
    rng = np.random.default_rng(11)
    n = 300
    labels = np.repeat(np.arange(6), 50)
    logits = np.full((n, 6), -1.0, dtype=np.float32)
    for i in range(n):
        logits[i, labels[i]] = 6.0
    flip = rng.choice(n, size=36, replace=False)
    labels_noisy = labels.copy()
    labels_noisy[flip] = (labels_noisy[flip] + 1) % 6

    ece_before = compute_ece(softmax_np(logits, temperature=1.0), labels_noisy)
    T = fit_temperature(logits, labels_noisy)
    ece_after = compute_ece(softmax_np(logits, temperature=T), labels_noisy)
    assert T > 1.2, f"Expected T > 1.2 on overconfident logits, got {T}"
    assert ece_after < ece_before, f"ECE did not improve: {ece_before:.4f} -> {ece_after:.4f}"

    embs_id = np.zeros((n, 16), dtype=np.float32)
    for i in range(n):
        embs_id[i, labels[i]] = 1.0
    embs_id += rng.normal(0, 0.12, size=embs_id.shape).astype(np.float32)

    embs_ood = np.zeros((100, 16), dtype=np.float32)
    embs_ood[:, 10] = 1.0
    embs_ood += rng.normal(0, 0.12, size=embs_ood.shape).astype(np.float32)
    logits_ood = rng.normal(0.0, 0.5, size=(100, 6)).astype(np.float32)

    scorer = CosinePrototypeOOD().fit(embs_id, labels, logits, temperature=1.0)
    id_s = scorer.score(embs_id, logits, temperature=1.0)
    ood_s = scorer.score(embs_ood, logits_ood, temperature=1.0)
    res = evaluate_ood_detection(id_s, ood_s)
    assert res["ood_auroc"] > 0.95

    restored = CosinePrototypeOOD.from_dict(scorer.to_dict())
    np.testing.assert_allclose(restored.score(embs_ood, logits_ood), ood_s, atol=1e-5)
    assert abs(restored.threshold - scorer.threshold) < 1e-6


def test_defense_metrics_critical_errors():
    labels = np.array([0, 1, 2, 3, 4, 5], dtype=np.int64)
    snrs = np.array([5.0, 5.0, 5.0, 5.0, 5.0, 5.0], dtype=np.float32)
    probs = np.eye(6, dtype=np.float32) * 0.95 + 0.01
    probs /= probs.sum(axis=1, keepdims=True)
    m = compute_defense_metrics(probs, labels, snrs, np.zeros(6), np.ones(6))
    assert m["overall_accuracy"] == 1.0
    assert m["operational_threat_miss_rate"] == 0.0
    assert m["operational_false_alarm_rate"] == 0.0
    assert m["ood_auroc"] == 1.0
