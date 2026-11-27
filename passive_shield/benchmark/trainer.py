"""Karsilastirma ve testler icin PyTorch model kurucularini ve egitim yardimcilarini iceren modul."""

from __future__ import annotations

import copy
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, TensorDataset

from passive_shield.config import TrainConfig
from passive_shield.models.aegis_waveformer import AegisWaveFormer
from passive_shield.models.baselines import CNN_GRU_Baseline, ConvAutoencoderDetector, RFFeatureSVM
from passive_shield.models.calibration import (
    CosinePrototypeOOD,
    compute_defense_metrics,
    fit_temperature,
    free_energy_ood_score,
    softmax_np,
)
from passive_shield.models.modern_nets import ResNet1D_SE, SpectroViT_Tiny
from passive_shield.simulation.signals import RFDatasetSplit


def set_all_seeds(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def count_parameters(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters()))


def _forward_model(model: nn.Module, iq: torch.Tensor, spec: torch.Tensor) -> torch.Tensor:
    in_type = getattr(model, "input_type", "iq")
    if in_type == "iq":
        return model(iq)
    if in_type == "spec":
        return model(spec)
    if in_type == "dual":
        return model(iq, spec)
    raise ValueError(f"Unknown input_type: {in_type}")


@torch.no_grad()
def predict_torch_model(
    model: nn.Module,
    split: RFDatasetSplit,
    device: torch.device,
    batch_size: int = 256,
) -> Tuple[np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]:
    model.eval()
    ds = TensorDataset(torch.from_numpy(split.iq), torch.from_numpy(split.spec))
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False)

    all_logits: List[np.ndarray] = []
    all_embs: List[np.ndarray] = []
    all_recon_err: List[np.ndarray] = []

    is_waveformer = isinstance(model, AegisWaveFormer)
    is_ae = isinstance(model, ConvAutoencoderDetector)

    for iq_b, spec_b in loader:
        iq_b = iq_b.to(device, non_blocking=True)
        spec_b = spec_b.to(device, non_blocking=True)
        if is_waveformer:
            emb = model.extract_embedding(iq_b, spec_b)
            logits = model.head(emb)
            all_embs.append(emb.cpu().numpy())
        elif is_ae:
            logits, recon = model.forward_with_recon(iq_b)
            mse = torch.mean((recon - iq_b) ** 2, dim=(1, 2))
            all_recon_err.append(mse.cpu().numpy())
        else:
            logits = _forward_model(model, iq_b, spec_b)
        all_logits.append(logits.cpu().numpy())

    logits_np = np.concatenate(all_logits, axis=0)
    embs_np = np.concatenate(all_embs, axis=0) if all_embs else None
    recon_np = np.concatenate(all_recon_err, axis=0) if all_recon_err else None
    return logits_np, embs_np, recon_np


# This class stores a trained model, temperature scale, OOD scorer, and evaluation metrics.
@dataclass
class TrainedArtifact:
    name: str
    model: Any
    temperature: float
    train_time_s: float
    best_val_f1: float
    param_count: int
    metrics: Dict
    ood_scorer: Optional[CosinePrototypeOOD] = None
    id_ood_scores: Optional[np.ndarray] = None
    ood_test_scores: Optional[np.ndarray] = None
    test_probs: Optional[np.ndarray] = None


# This function trains, calibrates, and evaluates a PyTorch architecture on defense metrics.
def train_torch_architecture(
    model: nn.Module,
    train_split: RFDatasetSplit,
    val_split: RFDatasetSplit,
    test_split: RFDatasetSplit,
    ood_split: RFDatasetSplit,
    cfg: TrainConfig,
    device: torch.device,
) -> TrainedArtifact:
    set_all_seeds(cfg.seed)
    model = model.to(device)
    t0 = time.perf_counter()

    train_ds = TensorDataset(
        torch.from_numpy(train_split.iq),
        torch.from_numpy(train_split.spec),
        torch.from_numpy(train_split.labels),
    )
    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True, drop_last=False)

    weights = torch.tensor(cfg.class_weights, dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=cfg.label_smoothing)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs, eta_min=cfg.lr * 0.03)

    is_ae = isinstance(model, ConvAutoencoderDetector)
    best_val_f1 = -1.0
    best_state = copy.deepcopy(model.state_dict())
    no_improve = 0

    for epoch in range(cfg.epochs):
        model.train()
        for iq_b, spec_b, y_b in train_loader:
            iq_b = iq_b.to(device, non_blocking=True)
            spec_b = spec_b.to(device, non_blocking=True)
            y_b = y_b.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            if is_ae:
                logits, recon = model.forward_with_recon(iq_b)
                loss = criterion(logits, y_b) + 0.45 * F.mse_loss(recon, iq_b)
            else:
                logits = _forward_model(model, iq_b, spec_b)
                loss = criterion(logits, y_b)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.5)
            optimizer.step()

        scheduler.step()

        val_logits, _, _ = predict_torch_model(model, val_split, device)
        val_preds = np.argmax(val_logits, axis=1)
        val_f1 = float(f1_score(val_split.labels, val_preds, average="macro"))
        if val_f1 > best_val_f1 + 1e-4:
            best_val_f1 = val_f1
            best_state = copy.deepcopy(model.state_dict())
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= cfg.patience:
                break

    model.load_state_dict(best_state)
    train_time_s = time.perf_counter() - t0

    val_logits, val_embs, val_recon = predict_torch_model(model, val_split, device)
    temperature = fit_temperature(val_logits, val_split.labels)

    test_logits, test_embs, test_recon = predict_torch_model(model, test_split, device)
    ood_logits, ood_embs, ood_recon = predict_torch_model(model, ood_split, device)
    test_probs = softmax_np(test_logits, temperature=temperature)

    ood_scorer: Optional[CosinePrototypeOOD] = None
    if isinstance(model, AegisWaveFormer) and val_embs is not None and test_embs is not None and ood_embs is not None:
        op_val_mask = val_split.snrs >= 0.0
        n_classes = len(np.unique(val_split.labels))
        if np.any(op_val_mask) and len(np.unique(val_split.labels[op_val_mask])) == n_classes:
            fit_mask = op_val_mask
        else:
            fit_mask = np.ones(len(val_split.labels), dtype=bool)
        ood_scorer = CosinePrototypeOOD().fit(
            val_embs[fit_mask], val_split.labels[fit_mask], val_logits[fit_mask], temperature=temperature
        )
        id_ood_scores = ood_scorer.score(test_embs, test_logits, temperature=temperature)
        ood_test_scores = ood_scorer.score(ood_embs, ood_logits, temperature=temperature)
    elif is_ae and val_recon is not None and test_recon is not None and ood_recon is not None:
        e_val = free_energy_ood_score(val_logits, temperature=temperature)
        e_id = free_energy_ood_score(test_logits, temperature=temperature)
        e_ood = free_energy_ood_score(ood_logits, temperature=temperature)
        recon_mean, recon_std = float(np.mean(val_recon)), float(np.std(val_recon) + 1e-6)
        e_mean, e_std = float(np.mean(e_val)), float(np.std(e_val) + 1e-6)
        id_ood_scores = ((test_recon - recon_mean) / recon_std + 0.5 * (e_id - e_mean) / e_std).astype(np.float32)
        ood_test_scores = ((ood_recon - recon_mean) / recon_std + 0.5 * (e_ood - e_mean) / e_std).astype(np.float32)
    else:
        id_ood_scores = free_energy_ood_score(test_logits, temperature=temperature)
        ood_test_scores = free_energy_ood_score(ood_logits, temperature=temperature)

    metrics = compute_defense_metrics(
        probs=test_probs,
        labels=test_split.labels,
        snrs=test_split.snrs,
        id_ood_scores=id_ood_scores,
        ood_test_scores=ood_test_scores,
        ood_snrs=ood_split.snrs,
    )
    metrics["temperature"] = round(temperature, 4)
    metrics["train_time_s"] = round(train_time_s, 2)
    metrics["param_count"] = count_parameters(model)

    return TrainedArtifact(
        name=getattr(model, "name", model.__class__.__name__),
        model=model,
        temperature=temperature,
        train_time_s=train_time_s,
        best_val_f1=round(best_val_f1, 4),
        param_count=count_parameters(model),
        metrics=metrics,
        ood_scorer=ood_scorer,
        id_ood_scores=id_ood_scores,
        ood_test_scores=ood_test_scores,
        test_probs=test_probs,
    )


# This function trains and evaluates the handcrafted-feature RBF-SVM baseline.
def train_svm_baseline(
    train_split: RFDatasetSplit,
    val_split: RFDatasetSplit,
    test_split: RFDatasetSplit,
    ood_split: RFDatasetSplit,
    seed: int = 42,
) -> TrainedArtifact:
    t0 = time.perf_counter()
    svm = RFFeatureSVM(C=6.0, random_state=seed)
    svm.fit(train_split.features, train_split.labels)
    train_time_s = time.perf_counter() - t0

    val_preds = svm.predict(val_split.features)
    best_val_f1 = float(f1_score(val_split.labels, val_preds, average="macro"))

    test_probs = svm.predict_proba(test_split.features)
    id_ood = svm.ood_score(test_split.features)
    ood_scores = svm.ood_score(ood_split.features)

    metrics = compute_defense_metrics(
        probs=test_probs,
        labels=test_split.labels,
        snrs=test_split.snrs,
        id_ood_scores=id_ood,
        ood_test_scores=ood_scores,
        ood_snrs=ood_split.snrs,
    )
    metrics["temperature"] = 1.0
    metrics["train_time_s"] = round(train_time_s, 2)
    metrics["param_count"] = svm.support_vector_count()

    return TrainedArtifact(
        name=svm.name,
        model=svm,
        temperature=1.0,
        train_time_s=train_time_s,
        best_val_f1=round(best_val_f1, 4),
        param_count=metrics["param_count"],
        metrics=metrics,
        id_ood_scores=id_ood,
        ood_test_scores=ood_scores,
        test_probs=test_probs,
    )


# This function instantiates all PyTorch architectures used for benchmarks and unit tests.
def build_all_torch_models(num_classes: int = 6) -> List[nn.Module]:
    return [
        ConvAutoencoderDetector(num_classes=num_classes),
        CNN_GRU_Baseline(num_classes=num_classes),
        ResNet1D_SE(num_classes=num_classes),
        SpectroViT_Tiny(num_classes=num_classes),
        AegisWaveFormer(num_classes=num_classes),
    ]
