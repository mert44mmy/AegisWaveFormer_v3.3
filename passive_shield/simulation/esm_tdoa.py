"""Pasif ESM alici geometrisi ve 4-istasyonlu TDOA coklu-konumlandirma (multilaterasyon) modulu."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np

SPEED_OF_LIGHT_MPS: float = 299_792_458.0


# This class holds the estimated coordinates, GDOP, and convergence status from TDOA solving.
@dataclass
class TDOAResult:
    estimated_xy_m: Tuple[float, float]
    gdop: float
    residual_m: float
    converged: bool
    range_diffs_m: np.ndarray


def _fractional_delay(sig: np.ndarray, delay_samples: float) -> np.ndarray:
    n = sig.shape[0]
    freqs = np.fft.fftfreq(n)
    phase_ramp = np.exp(-1j * 2.0 * np.pi * freqs * delay_samples)
    return np.fft.ifft(np.fft.fft(sig) * phase_ramp)


# This function estimates fractional sample delay between two receivers using GCC-PHAT.
def gcc_phat_delay_samples(x_ref: np.ndarray, x_i: np.ndarray, max_lag: int = 256) -> float:
    n = x_ref.shape[0]
    n_fft = 1 << int(np.ceil(np.log2(2 * n)))
    X1 = np.fft.fft(x_i, n=n_fft)
    X0 = np.fft.fft(x_ref, n=n_fft)
    R = X1 * np.conj(X0)
    denom = np.abs(R) + 1e-6 * np.max(np.abs(R) + 1e-12)
    cc = np.abs(np.fft.ifft(R / denom))

    max_lag = min(max_lag, n_fft // 2 - 2)
    pos_cc = cc[: max_lag + 1]
    neg_cc = cc[-max_lag:]
    cc_win = np.concatenate([neg_cc, pos_cc])
    lags = np.arange(-max_lag, max_lag + 1, dtype=np.float64)

    peak_idx = int(np.argmax(cc_win))
    frac = 0.0
    if 0 < peak_idx < len(cc_win) - 1:
        y_m, y_0, y_p = cc_win[peak_idx - 1], cc_win[peak_idx], cc_win[peak_idx + 1]
        denom_p = (y_m - 2.0 * y_0 + y_p)
        if abs(denom_p) > 1e-12:
            frac = float(np.clip(0.5 * (y_m - y_p) / denom_p, -0.5, 0.5))
    return float(lags[peak_idx] + frac)


# This function solves emitter position and GDOP from range differences via Levenberg-Marquardt.
def solve_tdoa_position(
    rx_positions_m: np.ndarray,
    range_diffs_m: np.ndarray,
    initial_guess: Optional[np.ndarray] = None,
    max_iter: int = 40,
    tol: float = 1e-3,
) -> TDOAResult:
    rx = np.asarray(rx_positions_m, dtype=np.float64)
    dr = np.asarray(range_diffs_m, dtype=np.float64)
    if rx.shape[0] < 3 or dr.shape[0] != rx.shape[0] - 1:
        raise ValueError("Need at least 3 receivers and (M-1) range differences.")

    if initial_guess is None:
        p = np.mean(rx, axis=0).astype(np.float64)
    else:
        p = np.asarray(initial_guess, dtype=np.float64).copy()

    r0 = rx[0]
    lam = 1e-2
    converged = False
    prev_cost = float("inf")

    for _ in range(max_iter):
        d0 = max(float(np.linalg.norm(p - r0)), 1e-6)
        u0 = (p - r0) / d0
        res = np.empty(rx.shape[0] - 1, dtype=np.float64)
        J = np.empty((rx.shape[0] - 1, 2), dtype=np.float64)

        for i in range(1, rx.shape[0]):
            di = max(float(np.linalg.norm(p - rx[i])), 1e-6)
            ui = (p - rx[i]) / di
            res[i - 1] = (di - d0) - dr[i - 1]
            J[i - 1] = ui - u0

        cost = float(np.dot(res, res))
        H = J.T @ J + lam * np.eye(2)
        g = J.T @ res
        try:
            step = np.linalg.solve(H, -g)
        except np.linalg.LinAlgError:
            break

        p_new = p + step
        d0_n = max(float(np.linalg.norm(p_new - r0)), 1e-6)
        res_n = np.array(
            [max(float(np.linalg.norm(p_new - rx[i])), 1e-6) - d0_n - dr[i - 1] for i in range(1, rx.shape[0])],
            dtype=np.float64,
        )
        cost_n = float(np.dot(res_n, res_n))
        if cost_n < cost:
            p = p_new
            lam = max(lam * 0.5, 1e-6)
            if abs(prev_cost - cost_n) < tol or float(np.linalg.norm(step)) < 0.05:
                converged = True
                prev_cost = cost_n
                break
            prev_cost = cost_n
        else:
            lam = min(lam * 5.0, 1e6)

    d0 = max(float(np.linalg.norm(p - r0)), 1e-6)
    u0 = (p - r0) / d0
    J = np.empty((rx.shape[0] - 1, 2), dtype=np.float64)
    res = np.empty(rx.shape[0] - 1, dtype=np.float64)
    for i in range(1, rx.shape[0]):
        di = max(float(np.linalg.norm(p - rx[i])), 1e-6)
        J[i - 1] = (p - rx[i]) / di - u0
        res[i - 1] = (di - d0) - dr[i - 1]

    try:
        cov = np.linalg.inv(J.T @ J + 1e-8 * np.eye(2))
        gdop = float(np.sqrt(max(np.trace(cov), 0.0)))
    except np.linalg.LinAlgError:
        gdop = 99.0

    return TDOAResult(
        estimated_xy_m=(float(p[0]), float(p[1])),
        gdop=gdop,
        residual_m=float(np.sqrt(np.mean(res**2))),
        converged=converged,
        range_diffs_m=dr,
    )


# This function simulates noisy, jittered 4-station captures and localizes the emitter via TDOA.
def simulate_tdoa_measurement(
    emitter_xy_m: Tuple[float, float],
    rx_positions_m: List[Tuple[float, float]],
    base_signal: np.ndarray,
    fs_hz: float,
    snr_db: float,
    rng: np.random.Generator,
    timing_jitter_ns: float = 12.0,
) -> TDOAResult:
    rx = np.asarray(rx_positions_m, dtype=np.float64)
    pos = np.asarray(emitter_xy_m, dtype=np.float64)
    dists = np.linalg.norm(rx - pos[None, :], axis=1)
    true_dr = dists[1:] - dists[0]

    clean = np.asarray(base_signal, dtype=np.complex128)
    clean = clean / (np.sqrt(np.mean(np.abs(clean) ** 2)) + 1e-12)
    n = clean.shape[0]
    snr_lin = 10.0 ** (snr_db / 10.0)

    captures = []
    for i in range(rx.shape[0]):
        rel_dist = dists[i] - dists[0]
        jitter_s = rng.normal(0.0, timing_jitter_ns * 1e-9) if i > 0 else 0.0
        delay_s = rel_dist / SPEED_OF_LIGHT_MPS + jitter_s
        delay_samples = delay_s * fs_hz
        delayed = _fractional_delay(clean, delay_samples)
        if i > 0:
            delayed = delayed * np.exp(1j * rng.uniform(-np.pi, np.pi))
        atten = float(np.clip(dists[0] / max(dists[i], 50.0), 0.35, 2.5))
        noise = (rng.standard_normal(n) + 1j * rng.standard_normal(n)) / np.sqrt(2.0)
        rx_sig = delayed * np.sqrt(snr_lin) * atten + noise
        captures.append(rx_sig)

    est_dr = np.empty(rx.shape[0] - 1, dtype=np.float64)
    max_possible_lag = int(np.ceil(np.max(np.linalg.norm(rx - rx[0], axis=1)) / SPEED_OF_LIGHT_MPS * fs_hz)) + 16
    for i in range(1, rx.shape[0]):
        lag_samp = gcc_phat_delay_samples(captures[0], captures[i], max_lag=max_possible_lag)
        est_dr[i - 1] = (lag_samp / fs_hz) * SPEED_OF_LIGHT_MPS

    return solve_tdoa_position(rx, est_dr)
