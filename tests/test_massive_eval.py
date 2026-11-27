"""Sifir-sizintili stres testi ve gercek veri seti yardimcilarinin birim testleri."""

from __future__ import annotations

import json
import numpy as np

from passive_shield.config import IQ_LENGTH, PROJECT_ROOT, SIGNAL_CLASSES
from passive_shield.evaluation.real_datasets import (
    _stratified_train_val_test_split,
    batch_complex_to_dual,
)
from passive_shield.evaluation.unseen_stress import (
    HARSH_OFFGRID_SNRS_DB,
    OOD_FAMILIES,
    generate_harsh_domain_shift_iq,
    generate_unseen_ood_iq,
    iter_unseen_harsh_chunks,
    iter_unseen_ood_chunks,
    iter_unseen_standard_chunks,
    run_randomized_city_scenario,
)
from passive_shield.models.calibration import compute_ece
from passive_shield.simulation.signals import iq_to_dual_representation


def test_batch_complex_to_dual_matches_single_reference() -> None:
    rng = np.random.default_rng(123)
    c_arr = (rng.standard_normal((8, IQ_LENGTH)) + 1j * rng.standard_normal((8, IQ_LENGTH))).astype(np.complex64)
    iq_b, sp_b = batch_complex_to_dual(c_arr)
    assert iq_b.shape == (8, 2, IQ_LENGTH)
    assert sp_b.shape == (8, 2, 64, 64)
    for i in range(8):
        rms = float(np.sqrt(np.mean(np.abs(c_arr[i]) ** 2)))
        c_norm = (c_arr[i] / rms).astype(np.complex64)
        iq_ref, sp_ref = iq_to_dual_representation(c_norm)
        assert np.max(np.abs(iq_b[i] - iq_ref)) < 1e-5
        assert np.max(np.abs(sp_b[i] - sp_ref)) < 1e-4


def test_stratified_split_strictly_disjoint() -> None:
    rng = np.random.default_rng(99)
    y = np.repeat(np.arange(11), 200)
    snrs = np.tile(np.repeat(np.arange(-10, 10, 2, dtype=np.float32), 20), 11)
    tr, va, te = _stratified_train_val_test_split(y, snrs, train_frac=0.45, val_frac=0.05, seed=703)
    assert len(tr) + len(va) + len(te) == len(y)
    assert len(te) >= len(y) // 2
    assert len(set(tr.tolist()) & set(te.tolist())) == 0
    assert len(set(va.tolist()) & set(te.tolist())) == 0
    assert len(set(tr.tolist()) & set(va.tolist())) == 0


def test_harsh_domain_shift_and_multifamily_ood_unit_rms() -> None:
    rng = np.random.default_rng(555)
    for cls in SIGNAL_CLASSES:
        iq = generate_harsh_domain_shift_iq(cls, snr_db=3.0, rng=rng)
        assert iq.shape == (IQ_LENGTH,)
        assert np.all(np.isfinite(iq.real)) and np.all(np.isfinite(iq.imag))
        rms = float(np.sqrt(np.mean(np.abs(iq) ** 2)))
        assert abs(rms - 1.0) < 1e-3

    for fam in OOD_FAMILIES:
        iq = generate_unseen_ood_iq(fam, snr_db=5.0, rng=rng)
        assert iq.shape == (IQ_LENGTH,)
        assert np.all(np.isfinite(iq.real)) and np.all(np.isfinite(iq.imag))
        rms = float(np.sqrt(np.mean(np.abs(iq) ** 2)))
        assert abs(rms - 1.0) < 1e-3


def test_streaming_unseen_generators_and_randomized_mc() -> None:
    std_chunks = list(iter_unseen_standard_chunks(samples_per_class=14, chunk_size=40, seed=900_001, include_features=False))
    assert sum(len(c.labels) for c in std_chunks) == 6 * 14
    harsh_chunks = list(iter_unseen_harsh_chunks(samples_per_class=12, chunk_size=30, seed=950_001, include_features=False))
    assert sum(len(c.labels) for c in harsh_chunks) == 6 * len(HARSH_OFFGRID_SNRS_DB) * (12 // len(HARSH_OFFGRID_SNRS_DB))
    ood_chunks = list(iter_unseen_ood_chunks(samples_per_family=14, chunk_size=25, seed=980_001, include_features=False))
    assert sum(len(c.labels) for c, _ in ood_chunks) == 3 * 14

    def _dummy_clf(iq_2ch: np.ndarray, spec_2ch: np.ndarray):
        return 4, 0.92, -0.3

    mc_res = run_randomized_city_scenario(seed=5123, classifier_fn=_dummy_clf, ood_threshold=1.65, include_ood_jammer=True)
    assert mc_res["confirmed_tracks"] >= 3
    assert np.isfinite(mc_res["overall_rmse_m"])


def test_ece_and_massive_report_if_generated() -> None:
    probs = np.array([[0.9, 0.1], [0.9, 0.1], [0.8, 0.2], [0.2, 0.8]], dtype=np.float32)
    labels = np.array([0, 0, 1, 1], dtype=np.int64)
    ece = compute_ece(probs, labels, n_bins=5)
    assert 0.0 <= ece <= 1.0

    rep_path = PROJECT_ROOT / "reports" / "v3_massive_unseen_report.json"
    arch_path = PROJECT_ROOT / "reports" / "archival_benchmark_report.json"
    plots_dir = PROJECT_ROOT / "plots_sadece_aegiswaveformer"
    if rep_path.exists():
        rep = json.loads(rep_path.read_text(encoding="utf-8"))
        assert rep["total_unseen_test_samples"] >= 100_000
        assert rep["onnx_worker_results"]["monte_carlo_city_shield"]["num_runs"] >= 100
        assert arch_path.exists()
        pngs = sorted(plots_dir.glob("*.png"))
        assert len(pngs) == 5, f"Expected 5 standalone plots in {plots_dir}, found {len(pngs)}"
