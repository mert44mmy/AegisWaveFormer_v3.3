"""AegisWaveFormer v3.3 fiziksel alan rastgelelestirme, EDL, SupCon ve OE egitim modulu."""

from __future__ import annotations

import copy
import math
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from sklearn.metrics import f1_score
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from passive_shield.models.aegis_waveformer import AegisWaveFormer
from passive_shield.models.calibration import (
    ConformalCalibrator,
    CosinePrototypeOOD,
    fit_temperature,
    softmax_np,
)


# This function converts complex I/Q batches into unit-RMS I/Q and 64x64 STFT tensors on GPU.
def gpu_iq_to_dual_tensors(iq_c: torch.Tensor, hann_win: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    b, length = iq_c.shape
    if length != 1024:
        spec_f = torch.fft.fft(iq_c, dim=-1)
        out_f = torch.zeros((b, 1024), dtype=spec_f.dtype, device=iq_c.device)
        half = length // 2
        out_f[:, :half] = spec_f[:, :half]
        out_f[:, -half:] = spec_f[:, -half:]
        if length % 2 == 0:
            out_f[:, half] = 0.5 * spec_f[:, half]
            out_f[:, -half] = 0.5 * spec_f[:, half]
        iq_c = torch.fft.ifft(out_f, dim=-1) * (1024.0 / float(length))

    rms = torch.sqrt(torch.mean(iq_c.real.square() + iq_c.imag.square(), dim=-1, keepdim=True)) + 1e-12
    iq_c = iq_c / rms
    iq_2ch = torch.stack([iq_c.real, iq_c.imag], dim=1).float()

    zxx = torch.stft(
        iq_c,
        n_fft=64,
        hop_length=16,
        win_length=64,
        window=hann_win,
        center=True,
        pad_mode="constant",
        normalized=False,
        onesided=False,
        return_complex=True,
    )
    zxx = torch.fft.fftshift(zxx, dim=1)[:, :, :64] / (hann_win.sum() + 1e-12)
    mag = torch.abs(zxx)
    log_pow = torch.log1p((mag * mag) * 25.0)
    lp_mean = log_pow.mean(dim=(1, 2), keepdim=True)
    lp_std = log_pow.std(dim=(1, 2), unbiased=False, keepdim=True) + 1e-6
    log_pow = (log_pow - lp_mean) / lp_std

    phase_diff = torch.zeros_like(mag)
    cross = zxx[:, :, 1:] * torch.conj(zxx[:, :, :-1])
    max_mag = mag.amax(dim=(1, 2), keepdim=True) + 1e-6
    weight = mag[:, :, 1:] / max_mag
    phase_diff[:, :, 1:] = torch.sin(torch.angle(cross)) * weight
    pd_mean = phase_diff.mean(dim=(1, 2), keepdim=True)
    pd_std = phase_diff.std(dim=(1, 2), unbiased=False, keepdim=True) + 1e-6
    phase_diff = (phase_diff - pd_mean) / pd_std

    spec_2ch = torch.stack([log_pow, phase_diff], dim=1).float()
    return iq_2ch, spec_2ch


# This function applies class-symmetric multipath, CFO, I/Q imbalance, and clipping on GPU.
@torch.no_grad()
def apply_physics_domain_randomization_gpu(
    iq_2ch: torch.Tensor,
    labels: torch.Tensor,
    noise_class_idx: Optional[int] = 0,
    strength: float = 1.0,
) -> torch.Tensor:
    device = iq_2ch.device
    b, _, length = iq_2ch.shape
    x = torch.complex(iq_2ch[:, 0, :], iq_2ch[:, 1, :]).to(torch.complex64)
    is_signal = torch.ones(b, dtype=torch.bool, device=device) if noise_class_idx is None else (labels != noise_class_idx)

    dr_gate = torch.rand(b, device=device) < (0.55 * strength)

    mp_mask = dr_gate & is_signal & (torch.rand(b, device=device) < 0.85)
    if torch.any(mp_mask):
        idx = torch.where(mp_mask)[0]
        m = idx.numel()
        max_tap = 40
        h = torch.zeros((m, max_tap), dtype=torch.complex64, device=device)
        h[:, 0] = torch.empty(m, device=device).uniform_(0.50, 0.92)
        for lo_d, hi_d, lo_g, hi_g in [(2, 7, 0.18, 0.46), (7, 15, 0.12, 0.32), (15, 25, 0.06, 0.22), (25, 38, 0.03, 0.14)]:
            d = torch.randint(lo_d, hi_d, (m,), device=device)
            g = torch.empty(m, device=device).uniform_(lo_g, hi_g)
            ph = torch.empty(m, device=device).uniform_(-math.pi, math.pi)
            h[torch.arange(m, device=device), d] += g * torch.exp(1j * ph)
        h_norm = torch.sqrt(torch.sum(h.real.square() + h.imag.square(), dim=-1, keepdim=True)) + 1e-8
        h = h / h_norm
        n_fft = 2048
        x[idx] = torch.fft.ifft(torch.fft.fft(x[idx], n=n_fft, dim=-1) * torch.fft.fft(h, n=n_fft, dim=-1), dim=-1)[:, :length]

    cfo_mask = dr_gate & is_signal & (torch.rand(b, device=device) < 0.85)
    if torch.any(cfo_mask):
        idx = torch.where(cfo_mask)[0]
        m = idx.numel()
        t = torch.arange(length, dtype=torch.float32, device=device).unsqueeze(0)
        cfo = torch.empty((m, 1), device=device).uniform_(-0.14, 0.14)
        ph0 = torch.empty((m, 1), device=device).uniform_(-math.pi, math.pi)
        rw_sigma = torch.empty((m, 1), device=device).uniform_(0.003, 0.011)
        rw = torch.cumsum(torch.randn((m, length), device=device) * rw_sigma, dim=-1)
        x[idx] = x[idx] * torch.exp(1j * (2.0 * math.pi * cfo * t + ph0 + rw))

    iq_mask = dr_gate & (torch.rand(b, device=device) < 0.80)
    if torch.any(iq_mask):
        idx = torch.where(iq_mask)[0]
        m = idx.numel()
        g_imb = torch.empty((m, 1), device=device).uniform_(-0.065, 0.065)
        p_imb = torch.empty((m, 1), device=device).uniform_(-0.085, 0.085)
        xr = x[idx].real * (1.0 + g_imb)
        xi = x[idx].imag * torch.cos(p_imb) + x[idx].real * torch.sin(p_imb)
        x[idx] = torch.complex(xr, xi)

    ar_mask = dr_gate & (torch.rand(b, device=device) < 0.72)
    if torch.any(ar_mask):
        idx = torch.where(ar_mask)[0]
        m = idx.numel()
        rho = torch.empty((m, 1), device=device).uniform_(0.10, 0.38)
        freqs = torch.fft.fftfreq(length, device=device).unsqueeze(0)
        ar_tf = torch.sqrt(1.0 - rho * rho) / (1.0 - rho * torch.exp(-1j * 2.0 * math.pi * freqs))
        x[idx] = torch.fft.ifft(torch.fft.fft(x[idx], dim=-1) * ar_tf, dim=-1).to(torch.complex64)

    imp_mask_batch = dr_gate & (torch.rand(b, device=device) < 0.75)
    if torch.any(imp_mask_batch):
        idx = torch.where(imp_mask_batch)[0]
        m = idx.numel()
        imp_rate = torch.empty((m, 1), device=device).uniform_(0.004, 0.016)
        imp_m = (torch.rand((m, length), device=device) < imp_rate).float()
        imp_amp = torch.empty((m, length), device=device).uniform_(2.0, 4.6)
        imp_ph = torch.empty((m, length), device=device).uniform_(-math.pi, math.pi)
        x[idx] = (x[idx] + imp_m * imp_amp * torch.exp(1j * imp_ph)).to(torch.complex64)

    clip_mask = dr_gate & (torch.rand(b, device=device) < 0.75)
    if torch.any(clip_mask):
        idx = torch.where(clip_mask)[0]
        m = idx.numel()
        rms = torch.sqrt(torch.mean(x[idx].real.square() + x[idx].imag.square(), dim=-1, keepdim=True)) + 1e-8
        lim = torch.empty((m, 1), device=device).uniform_(2.1, 3.0) * rms
        xr_c = torch.clamp(x[idx].real, -lim, lim)
        xi_c = torch.clamp(x[idx].imag, -lim, lim)
        soft_sel = (torch.rand((m, 1), device=device) < 0.5).float()
        xr_s = lim * torch.tanh(x[idx].real / (lim + 1e-6))
        xi_s = lim * torch.tanh(x[idx].imag / (lim + 1e-6))
        x[idx] = torch.complex(soft_sel * xr_s + (1.0 - soft_sel) * xr_c, soft_sel * xi_s + (1.0 - soft_sel) * xi_c)

    shift_mask = torch.rand(b, device=device) < 0.50
    if torch.any(shift_mask):
        idx = torch.where(shift_mask)[0]
        shift = int(torch.randint(1, length, (1,)).item())
        x[idx] = torch.roll(x[idx], shifts=shift, dims=-1)

    rms_final = torch.sqrt(torch.mean(x.real.square() + x.imag.square(), dim=-1, keepdim=True)) + 1e-12
    return (x / rms_final).to(torch.complex64)


# This function generates auxiliary Outlier Exposure waveforms disjoint from test OOD families.
@torch.no_grad()
def generate_auxiliary_oe_batch_gpu(
    iq_c_id: torch.Tensor,
    labels_id: torch.Tensor,
    n_oe: int,
    snrs_id: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    device = iq_c_id.device
    b, length = iq_c_id.shape
    t = torch.arange(length, dtype=torch.float32, device=device).unsqueeze(0)
    parts: List[torch.Tensor] = []
    q = max(1, n_oe // 4)

    f_am = torch.empty((q, 1), device=device).uniform_(-0.38, 0.38)
    env_f = torch.empty((q, 1), device=device).uniform_(0.015, 0.06)
    ph_am = torch.empty((q, 1), device=device).uniform_(-math.pi, math.pi)
    oe_a = torch.cos(2.0 * math.pi * env_f * t) * torch.exp(1j * (2.0 * math.pi * f_am * t + ph_am))
    parts.append(oe_a)

    oe_b = torch.zeros((q, length), dtype=torch.complex64, device=device)
    for _ in range(4):
        f_tone = torch.empty((q, 1), device=device).uniform_(-0.44, 0.44)
        am_f = torch.empty((q, 1), device=device).uniform_(0.002, 0.015)
        am_depth = torch.empty((q, 1), device=device).uniform_(0.0, 0.6)
        amp = torch.empty((q, 1), device=device).uniform_(0.3, 1.0)
        ph = torch.empty((q, 1), device=device).uniform_(-math.pi, math.pi)
        oe_b = oe_b + amp * (1.0 + am_depth * torch.cos(2.0 * math.pi * am_f * t)) * torch.exp(1j * (2.0 * math.pi * f_tone * t + ph))
    parts.append(oe_b)

    spec_rand = torch.zeros((q, length), dtype=torch.complex64, device=device)
    mask_bins = (torch.rand((q, length), device=device) < 0.04).float()
    mag_bins = torch.empty((q, length), device=device).uniform_(0.5, 2.0) * mask_bins
    ph_bins = torch.empty((q, length), device=device).uniform_(-math.pi, math.pi)
    spec_rand = mag_bins * torch.exp(1j * ph_bins)
    oe_c = torch.fft.ifft(spec_rand, dim=-1) * math.sqrt(length)
    parts.append(oe_c)

    rem = n_oe - 3 * q
    f0 = torch.empty((rem, 1), device=device).uniform_(-0.30, 0.30)
    fm_rate = torch.empty((rem, 1), device=device).uniform_(0.004, 0.025)
    beta = torch.empty((rem, 1), device=device).uniform_(0.8, 3.5)
    ph0 = torch.empty((rem, 1), device=device).uniform_(-math.pi, math.pi)
    oe_d = torch.exp(1j * (2.0 * math.pi * f0 * t + beta * torch.sin(2.0 * math.pi * fm_rate * t) + ph0))
    parts.append(oe_d)

    oe = torch.cat(parts, dim=0)
    oe_rms = torch.sqrt(torch.mean(oe.real.square() + oe.imag.square(), dim=-1, keepdim=True)) + 1e-8
    oe = oe / oe_rms
    snr_db = torch.empty((oe.shape[0], 1), device=device).uniform_(0.0, 14.0)
    snr_lin = torch.pow(10.0, snr_db / 10.0)
    noise = (torch.randn_like(oe.real) + 1j * torch.randn_like(oe.imag)) / math.sqrt(2.0)
    oe = oe * torch.sqrt(snr_lin) + noise
    rms_f = torch.sqrt(torch.mean(oe.real.square() + oe.imag.square(), dim=-1, keepdim=True)) + 1e-12
    return (oe / rms_f).to(torch.complex64)


# This function computes supervised contrastive loss to cluster same-class embeddings together.
def supervised_contrastive_loss(embeddings: torch.Tensor, labels: torch.Tensor, temperature: float = 0.14) -> torch.Tensor:
    z = F.normalize(embeddings.float(), dim=-1)
    b = z.shape[0]
    if b < 4:
        return z.sum() * 0.0
    sim = torch.matmul(z, z.T) / temperature
    eye = torch.eye(b, dtype=torch.bool, device=z.device)
    sim = sim.masked_fill(eye, -1e4)
    pos_mask = (labels.unsqueeze(0) == labels.unsqueeze(1)) & (~eye)
    pos_cnt = pos_mask.sum(dim=1)
    valid = pos_cnt > 0
    if not torch.any(valid):
        return z.sum() * 0.0
    log_prob = sim - torch.logsumexp(sim, dim=1, keepdim=True)
    mean_log_pos = (log_prob * pos_mask.float()).sum(dim=1) / torch.clamp(pos_cnt.float(), min=1.0)
    return -mean_log_pos[valid].mean()


# This function maps logits to Dirichlet evidence parameters for uncertainty-aware EDL loss.
def evidential_dirichlet_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    num_classes: int,
    kl_weight: float = 0.10,
) -> torch.Tensor:
    z = logits.float()
    evidence = F.softplus(z)
    alpha = evidence + 1.0
    S = alpha.sum(dim=1, keepdim=True)
    p = alpha / S
    y_oh = F.one_hot(labels, num_classes=num_classes).float()

    err = (y_oh - p).square().sum(dim=1)
    var = (p * (1.0 - p) / (S + 1.0)).sum(dim=1)
    mse_risk = (err + var).mean()

    alpha_tilde = y_oh + (1.0 - y_oh) * alpha
    sum_at = alpha_tilde.sum(dim=1, keepdim=True)
    kl = (
        torch.lgamma(sum_at.squeeze(1))
        - math.lgamma(float(num_classes))
        - torch.lgamma(alpha_tilde).sum(dim=1)
        + ((alpha_tilde - 1.0) * (torch.digamma(alpha_tilde) - torch.digamma(sum_at))).sum(dim=1)
    ).mean()
    return mse_risk + kl_weight * kl


# This function applies asymmetric penalties for benign false alarms and missed threats.
def asymmetric_defense_risk_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    snrs: Optional[torch.Tensor] = None,
    benign_ids: Tuple[int, ...] = (0, 1),
    threat_ids: Tuple[int, ...] = (2, 3, 4, 5),
    far_weight: float = 0.35,
    miss_weight: float = 0.35,
) -> torch.Tensor:
    probs = F.softmax(logits.float(), dim=-1)
    p_benign = probs[:, list(benign_ids)].sum(dim=1)
    p_threat = probs[:, list(threat_ids)].sum(dim=1)

    is_benign = torch.zeros_like(labels, dtype=torch.bool)
    for bid in benign_ids:
        is_benign |= labels == bid
    is_threat = ~is_benign

    if snrs is not None:
        is_noise_cls = labels == benign_ids[0] if len(benign_ids) > 0 else torch.zeros_like(labels, dtype=torch.bool)
        snr_w = torch.where((snrs >= -4.0) | is_noise_cls, torch.ones_like(snrs), torch.full_like(snrs, 0.25))
    else:
        snr_w = torch.ones_like(p_benign)

    loss = logits.sum() * 0.0
    if torch.any(is_benign):
        far_pen = -torch.log(torch.clamp(1.0 - p_threat[is_benign], min=1e-5)) * snr_w[is_benign]
        loss = loss + far_weight * far_pen.mean()
    if torch.any(is_threat):
        miss_pen = -torch.log(torch.clamp(1.0 - p_benign[is_threat], min=1e-5)) * snr_w[is_threat]
        loss = loss + miss_weight * miss_pen.mean()
    return loss


# This class maintains an exponential moving average (EMA) shadow copy of model weights.
class ModelEMA:

    def __init__(self, model: nn.Module, decay: float = 0.992) -> None:
        self.decay = decay
        self.num_updates = 0
        self.param_names = {n for n, _ in model.named_parameters()}
        self.ema_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    # This method blends current model weights into the EMA shadow state.
    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.num_updates += 1
        d = min(self.decay, (1.0 + self.num_updates) / (10.0 + self.num_updates))
        msd = model.state_dict()
        for k, v in msd.items():
            if k in self.param_names and v.dtype.is_floating_point:
                self.ema_state[k].mul_(d).add_(v.detach(), alpha=1.0 - d)
            else:
                self.ema_state[k].copy_(v)


def _set_bn_mode(model: nn.Module, training: bool) -> None:
    for mod in model.modules():
        if isinstance(mod, (nn.BatchNorm1d, nn.BatchNorm2d)):
            mod.train(training)


def _apply_spec_only_augment(spec: torch.Tensor) -> torch.Tensor:
    _, _, f_bins, t_frames = spec.shape
    out = spec.clone()
    for _ in range(2):
        fw = int(torch.randint(3, 9, (1,)).item())
        f0 = int(torch.randint(0, max(1, f_bins - fw), (1,)).item())
        out[:, :, f0 : f0 + fw, :] = 0.0
        tw = int(torch.randint(3, 9, (1,)).item())
        t0 = int(torch.randint(0, max(1, t_frames - tw), (1,)).item())
        out[:, :, :, t0 : t0 + tw] = 0.0
    return out


def _forward_emb_and_logits(
    model: nn.Module,
    iq_in: torch.Tensor,
    sp_in: torch.Tensor,
    spec_aug_on_single: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    in_type = getattr(model, "input_type", "dual")
    sp_use = _apply_spec_only_augment(sp_in) if (spec_aug_on_single and in_type == "spec" and model.training) else sp_in
    if hasattr(model, "extract_embedding"):
        emb = model.extract_embedding(iq_in, sp_use)
        logits = model.head(emb)
        return emb, logits
    logits = model(iq_in, sp_use) if in_type == "dual" else (model(sp_use) if in_type == "spec" else model(iq_in))
    return logits, logits


@torch.no_grad()
def predict_waveformer_gpu(
    model: nn.Module,
    iq_arr: np.ndarray,
    spec_arr: np.ndarray,
    device: torch.device,
    batch_size: int = 512,
) -> Tuple[np.ndarray, np.ndarray]:
    model.eval()
    logits_l, embs_l = [], []
    n = len(iq_arr)
    for i in range(0, n, batch_size):
        iq_b = torch.from_numpy(iq_arr[i : i + batch_size]).to(device, non_blocking=True)
        sp_b = torch.from_numpy(spec_arr[i : i + batch_size]).to(device, non_blocking=True)
        emb, lg = _forward_emb_and_logits(model, iq_b, sp_b, spec_aug_on_single=False)
        logits_l.append(lg.cpu().numpy())
        embs_l.append(emb.cpu().numpy())
    return np.concatenate(logits_l, axis=0), np.concatenate(embs_l, axis=0)


# This function runs the v3.3 DR+OE+EDL+SupCon+Risk training recipe and fits post-hoc calibrators.
def train_model_v3_recipe(
    train_iq: np.ndarray,
    train_labels: np.ndarray,
    train_snrs: np.ndarray,
    val_iq: np.ndarray,
    val_spec: np.ndarray,
    val_labels: np.ndarray,
    val_snrs: np.ndarray,
    device: torch.device,
    model_builder: Optional[Any] = None,
    model_tag: str = "AegisWaveFormer v3.3",
    num_classes: int = 6,
    epochs: int = 26,
    batch_size: int = 256,
    lr: float = 1.6e-3,
    weight_decay: float = 3e-4,
    seed: int = 42,
    use_domain_rand: bool = True,
    use_oe: bool = True,
    use_defense_risk: bool = True,
    use_edl: bool = True,
    use_supcon: bool = True,
    use_all_snr_dr_ood: bool = True,
    verbose: bool = True,
) -> Dict[str, Any]:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    if model_builder is None:
        model: nn.Module = AegisWaveFormer(num_classes=num_classes, dim=96, depth=3, num_heads=4, spec_augment=True).to(device)
    else:
        model = model_builder(num_classes).to(device)

    ema = ModelEMA(model, decay=0.992)
    hann_win = torch.hann_window(64, periodic=True, device=device)

    train_ds = TensorDataset(
        torch.from_numpy(train_iq),
        torch.from_numpy(train_labels),
        torch.from_numpy(train_snrs.astype(np.float32)),
    )
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=True)

    cls_w = (
        torch.tensor([1.35, 1.28, 1.05, 1.05, 1.18, 1.18], dtype=torch.float32, device=device)
        if num_classes == 6 and use_defense_risk
        else None
    )
    ce_loss_fn = nn.CrossEntropyLoss(weight=cls_w, label_smoothing=0.02)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=lr * 0.02)
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.benchmark = True

    t0 = time.perf_counter()
    best_val_score = -1.0
    best_state = copy.deepcopy(model.state_dict())

    for epoch in range(1, epochs + 1):
        model.train()
        kl_w = min(0.08, 0.08 * (epoch / 10.0))
        oe_w = (0.025 * min(1.0, max(0.0, (epoch - 5) / 8.0))) if use_oe else 0.0
        dr_strength = 0.85 if epoch <= 4 else 1.0

        ep_loss = 0.0
        n_batches = 0
        for iq_b, y_b, snr_b in train_loader:
            iq_b = iq_b.to(device, non_blocking=True)
            y_b = y_b.to(device, non_blocking=True)
            snr_b = snr_b.to(device, non_blocking=True)

            if use_domain_rand:
                iq_c_aug = apply_physics_domain_randomization_gpu(
                    iq_b, y_b, noise_class_idx=0 if use_defense_risk else None, strength=dr_strength
                )
            else:
                iq_c_aug = torch.complex(iq_b[:, 0, :], iq_b[:, 1, :]).to(torch.complex64)
            iq_in, sp_in = gpu_iq_to_dual_tensors(iq_c_aug, hann_win)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                emb, logits = _forward_emb_and_logits(model, iq_in, sp_in, spec_aug_on_single=True)

                loss = ce_loss_fn(logits.float(), y_b)
                if use_edl:
                    loss = loss + 0.12 * evidential_dirichlet_loss(logits, y_b, num_classes=num_classes, kl_weight=kl_w)
                if use_supcon:
                    sc_mask = (snr_b >= -6.0) | (y_b == 0) if (use_defense_risk and num_classes == 6) else (snr_b >= -6.0)
                    if int(sc_mask.sum()) >= 16:
                        loss = loss + 0.10 * supervised_contrastive_loss(emb[sc_mask], y_b[sc_mask], temperature=0.14)

                if use_defense_risk and num_classes == 6:
                    loss = loss + asymmetric_defense_risk_loss(logits, y_b, snrs=snr_b, far_weight=0.30, miss_weight=0.30)

                if oe_w > 0.0:
                    n_oe = max(16, batch_size // 4)
                    oe_c = generate_auxiliary_oe_batch_gpu(iq_c_aug, y_b, n_oe=n_oe, snrs_id=snr_b)
                    oe_iq, oe_sp = gpu_iq_to_dual_tensors(oe_c, hann_win)
                    _set_bn_mode(model, False)
                    _, oe_logits = _forward_emb_and_logits(model, oe_iq, oe_sp, spec_aug_on_single=False)
                    _set_bn_mode(model, True)
                    oe_log_p = F.log_softmax(oe_logits.float(), dim=-1)
                    loss_oe_ent = -oe_log_p.mean()
                    loss_oe_ev = F.relu(F.softplus(oe_logits.float()) - 0.50).mean()
                    loss = loss + oe_w * (0.60 * loss_oe_ent + 0.40 * loss_oe_ev)

            if not torch.isfinite(loss):
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.5)
            optimizer.step()
            ema.update(model)
            ep_loss += float(loss.item())
            n_batches += 1

        scheduler.step()

        if epoch % 2 == 0 or epoch > epochs - 4:
            orig_state = copy.deepcopy(model.state_dict())
            op_m = val_snrs >= 0.0
            best_ep_f1, best_ep_op = -1.0, -1.0
            for cand_state in (orig_state, ema.ema_state):
                model.load_state_dict(cand_state)
                val_lg, _ = predict_waveformer_gpu(model, val_iq, val_spec, device)
                val_preds = np.argmax(val_lg, axis=1)
                vf1 = float(f1_score(val_labels, val_preds, average="macro"))
                vop = float(np.mean(val_preds[op_m] == val_labels[op_m])) if np.any(op_m) else vf1
                c_sc = 0.65 * vf1 + 0.35 * vop
                if c_sc > 0.65 * best_ep_f1 + 0.35 * best_ep_op:
                    best_ep_f1, best_ep_op = vf1, vop
                if c_sc > best_val_score:
                    best_val_score = c_sc
                    best_state = copy.deepcopy(cand_state)
            model.load_state_dict(orig_state)
            if verbose and (epoch == 2 or epoch % 4 == 0 or epoch == epochs):
                print(
                    f"    [{model_tag} | ep {epoch:02d}/{epochs}] "
                    f"loss={ep_loss/max(n_batches,1):.4f} | val_F1={best_ep_f1*100:.2f}% | "
                    f"val_OpAcc={best_ep_op*100:.2f}% | best={best_val_score*100:.2f}%",
                    flush=True,
                )

    model.load_state_dict(best_state)
    if hasattr(model, "spec_augment"):
        model.spec_augment = False
    model.eval()
    train_time_s = time.perf_counter() - t0

    val_logits, val_embs = predict_waveformer_gpu(model, val_iq, val_spec, device)
    temperature = fit_temperature(val_logits, val_labels)
    val_probs = softmax_np(val_logits, temperature=temperature)

    op_val_mask = val_snrs >= 0.0
    fit_mask = (
        op_val_mask
        if (np.any(op_val_mask) and len(np.unique(val_labels[op_val_mask])) == num_classes)
        else np.ones(len(val_labels), dtype=bool)
    )

    if use_all_snr_dr_ood and num_classes == 6:
        val_dr_iq_l, val_dr_sp_l = [], []
        with torch.no_grad():
            for s_i in range(0, len(val_labels), 512):
                e_i = min(len(val_labels), s_i + 512)
                b_iq = torch.from_numpy(val_iq[s_i:e_i]).to(device)
                b_y = torch.from_numpy(val_labels[s_i:e_i]).to(device)
                aug_c = apply_physics_domain_randomization_gpu(b_iq, b_y, noise_class_idx=0, strength=1.0)
                i2_g, s2_g = gpu_iq_to_dual_tensors(aug_c, hann_win)
                val_dr_iq_l.append(i2_g.cpu().numpy())
                val_dr_sp_l.append(s2_g.cpu().numpy())
        _, val_embs_dr = predict_waveformer_gpu(model, np.concatenate(val_dr_iq_l), np.concatenate(val_dr_sp_l), device)
        all_snr_embs = np.concatenate([val_embs, val_embs_dr], axis=0)
        all_snr_lbls = np.concatenate([val_labels, val_labels], axis=0)
    else:
        all_snr_embs = val_embs
        all_snr_lbls = val_labels

    ood_scorer = CosinePrototypeOOD(shrink=0.08, weights=(0.10, 0.45, 0.30, 0.15), knn_k=12).fit(
        val_embs[fit_mask],
        val_labels[fit_mask],
        val_logits[fit_mask],
        temperature=temperature,
        target_id_percentile=98.5,
        all_snr_embeddings=all_snr_embs,
        all_snr_labels=all_snr_lbls,
        all_snr_percentile=95.0,
    )
    conformal_all = ConformalCalibrator(alpha=0.05).fit(val_probs, val_labels)
    conformal_op = ConformalCalibrator(alpha=0.05).fit(val_probs[fit_mask], val_labels[fit_mask])

    return {
        "model": model,
        "temperature": temperature,
        "ood_scorer": ood_scorer,
        "conformal_all": conformal_all,
        "conformal_op": conformal_op,
        "train_time_s": round(train_time_s, 2),
        "best_val_score": round(best_val_score, 4),
        "param_count": int(sum(p.numel() for p in model.parameters())),
    }


def train_aegis_waveformer_v3(
    train_iq: np.ndarray,
    train_labels: np.ndarray,
    train_snrs: np.ndarray,
    val_iq: np.ndarray,
    val_spec: np.ndarray,
    val_labels: np.ndarray,
    val_snrs: np.ndarray,
    device: torch.device,
    num_classes: int = 6,
    epochs: int = 44,
    batch_size: int = 256,
    lr: float = 1.6e-3,
    weight_decay: float = 3e-4,
    seed: int = 42,
    use_domain_rand: bool = True,
    use_oe: bool = True,
    use_defense_risk: bool = True,
    verbose: bool = True,
) -> Dict[str, Any]:
    return train_model_v3_recipe(
        train_iq=train_iq,
        train_labels=train_labels,
        train_snrs=train_snrs,
        val_iq=val_iq,
        val_spec=val_spec,
        val_labels=val_labels,
        val_snrs=val_snrs,
        device=device,
        model_builder=None,
        model_tag="AegisWaveFormer v3",
        num_classes=num_classes,
        epochs=epochs,
        batch_size=batch_size,
        lr=lr,
        weight_decay=weight_decay,
        seed=seed,
        use_domain_rand=use_domain_rand,
        use_oe=use_oe,
        use_defense_risk=use_defense_risk,
        use_edl=True,
        use_supcon=True,
        use_all_snr_dr_ood=True,
        verbose=verbose,
    )
