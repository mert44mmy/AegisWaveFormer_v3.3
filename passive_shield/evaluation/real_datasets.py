"""RadioML 2016.10a, RadioML 2018.01a, RadChar ve TI IWR1642 veri yukleyici ve degerlendirici modulu."""

from __future__ import annotations

from dataclasses import dataclass
import io
from pathlib import Path
import pickle
import tarfile
from typing import Any, Dict, List, Optional, Tuple
import urllib.request
import zipfile

import h5py
import numpy as np
import pandas as pd
from scipy import io as sp_io
from scipy import signal as sp_signal

from passive_shield.config import (
    IQ_LENGTH,
    PROJECT_ROOT,
    SPEC_FREQ_BINS,
    SPEC_TIME_FRAMES,
    STFT_HOP,
    STFT_N_FFT,
)
from passive_shield.simulation.signals import extract_rf_handcrafted_features

REAL_DATA_DIR = PROJECT_ROOT / "data" / "real_datasets"

TI_IWR1642_FILES: Dict[str, str] = {
    "One_Jammer_2m_AWR1642.mat": "https://zenodo.org/records/6514946/files/One_Jammer_2m_AWR1642.mat?download=1",
    "Two_Jammers_2m_AWR1642.mat": "https://zenodo.org/records/6514946/files/Two_Jammers_2m_AWR1642.mat?download=1",
    "Three_Jammers_2m_2AWR1642_AWR2944.mat": "https://zenodo.org/records/6514946/files/Three_Jammers_2m_2AWR1642_AWR2944.mat?download=1",
    "One_Jammer_5m_AWR1642.mat": "https://zenodo.org/records/6514946/files/One_Jammer_5m_AWR1642.mat?download=1",
}

HETEROSIGNAL_FILES: Dict[str, str] = {
    "amc2018a.zip": "https://zenodo.org/records/24098375/files/amc2018a.zip?download=1",
    "rwc.zip": "https://zenodo.org/records/24098375/files/rwc.zip?download=1",
}

RML2016_URL = "https://zenodo.org/records/18397070/files/RML2016.10a.tar.bz2?download=1"

RADCHAR_CLASS_NAMES: List[str] = [
    "coherent_pulse_train",
    "barker_code",
    "polyphase_barker_code",
    "frank_code",
    "linear_frequency_modulated",
]


# This class holds train, validation, and test splits for external RF/radar datasets.
@dataclass
class CompactComplexSplit:

    name: str
    source_url: str
    local_files: List[str]
    total_bytes: int
    class_names: List[str]
    iq_train_c: np.ndarray
    y_train: np.ndarray
    snr_train: np.ndarray
    iq_val_c: np.ndarray
    y_val: np.ndarray
    snr_val: np.ndarray
    iq_test_c: np.ndarray
    y_test: np.ndarray
    snr_test: np.ndarray


def download_file_cached(url: str, dest: Path, timeout_s: int = 240, min_bytes: int = 1024) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size >= min_bytes:
        return dest

    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "PassiveUrbanShieldEval/1.0"})
    with urllib.request.urlopen(req, timeout=timeout_s) as resp, open(tmp, "wb") as f:
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            f.write(chunk)
    if tmp.stat().st_size < min_bytes:
        raise RuntimeError(f"Downloaded file too small ({tmp.stat().st_size} bytes) from {url}")
    tmp.replace(dest)
    return dest


# This function resamples variable-length complex signals to 1024 samples and normalizes to unit RMS.
def batch_resample_unit_rms_1024(iq_c: np.ndarray) -> np.ndarray:
    arr = np.asarray(iq_c, dtype=np.complex64)
    if arr.ndim == 1:
        arr = arr[None, :]
    if arr.shape[1] != IQ_LENGTH:
        re = sp_signal.resample(arr.real.astype(np.float64), IQ_LENGTH, axis=1)
        im = sp_signal.resample(arr.imag.astype(np.float64), IQ_LENGTH, axis=1)
        arr = (re + 1j * im).astype(np.complex64)
    rms = np.sqrt(np.mean(np.abs(arr) ** 2, axis=1, keepdims=True)) + 1e-12
    return (arr / rms).astype(np.complex64)


# This function converts complex I/Q batches into 2-channel I/Q and 64x64 STFT tensor pairs.
def batch_complex_to_dual(iq_c: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    arr = batch_resample_unit_rms_1024(iq_c)
    iq_2ch = np.stack([arr.real, arr.imag], axis=1).astype(np.float32)

    _, _, zxx = sp_signal.stft(
        arr,
        fs=1.0,
        window="hann",
        nperseg=STFT_N_FFT,
        noverlap=STFT_N_FFT - STFT_HOP,
        nfft=STFT_N_FFT,
        return_onesided=False,
        boundary="zeros",
        padded=True,
        axis=-1,
    )
    zxx = np.fft.fftshift(zxx, axes=1)
    if zxx.shape[2] >= SPEC_TIME_FRAMES:
        zxx = zxx[:, :, :SPEC_TIME_FRAMES]
    else:
        pad_w = SPEC_TIME_FRAMES - zxx.shape[2]
        zxx = np.pad(zxx, ((0, 0), (0, 0), (0, pad_w)), mode="edge")

    mag = np.abs(zxx)
    log_pow = np.log1p((mag**2) * 25.0)
    lp_mean = np.mean(log_pow, axis=(1, 2), keepdims=True)
    lp_std = np.std(log_pow, axis=(1, 2), keepdims=True) + 1e-6
    log_pow = (log_pow - lp_mean) / lp_std

    phase_diff = np.zeros_like(mag, dtype=np.float32)
    cross = zxx[:, :, 1:] * np.conj(zxx[:, :, :-1])
    max_mag = np.max(mag, axis=(1, 2), keepdims=True) + 1e-6
    weight = mag[:, :, 1:] / max_mag
    phase_diff[:, :, 1:] = np.sin(np.angle(cross)) * weight
    pd_mean = np.mean(phase_diff, axis=(1, 2), keepdims=True)
    pd_std = np.std(phase_diff, axis=(1, 2), keepdims=True) + 1e-6
    phase_diff = (phase_diff - pd_mean) / pd_std

    spec_2ch = np.stack([log_pow, phase_diff], axis=1).astype(np.float32)
    return iq_2ch, spec_2ch


def batch_extract_rf_features(iq_c: np.ndarray) -> np.ndarray:
    x = batch_resample_unit_rms_1024(iq_c).astype(np.complex128)
    b, n = x.shape
    amp = np.abs(x)
    pow_t = amp**2
    mean_p = np.mean(pow_t, axis=1) + 1e-12

    amp_mean = np.mean(amp, axis=1)
    amp_std = np.std(amp, axis=1)
    papr = np.max(pow_t, axis=1) / mean_p
    p95 = np.percentile(pow_t, 95, axis=1)
    p50 = np.percentile(pow_t, 50, axis=1)
    p95_p50 = p95 / (p50 + 1e-9)
    kurt_amp = np.mean(((amp - amp_mean[:, None]) / (amp_std[:, None] + 1e-9)) ** 4, axis=1)
    duty_proxy = np.mean(pow_t > (1.5 * mean_p[:, None]), axis=1)

    m20 = np.mean(x**2, axis=1)
    m21 = np.mean(pow_t, axis=1)
    m40 = np.mean(x**4, axis=1)
    m42 = np.mean(pow_t * (x**2), axis=1)
    c40 = np.abs(m40 - 3.0 * (m20**2)) / (m21**2 + 1e-12)
    c42 = np.abs(m42 - np.abs(m20) ** 2 - 2.0 * (m21**2)) / (m21**2 + 1e-12)

    dphi = np.angle(x[:, 1:] * np.conj(x[:, :-1]))
    dphi_mean = np.mean(dphi, axis=1)
    dphi_std = np.std(dphi, axis=1)
    ddphi = np.diff(dphi, axis=1)
    ddphi_abs_mean = np.mean(np.abs(ddphi), axis=1)
    ddphi_std = np.std(ddphi, axis=1)
    w = pow_t[:, 1:] / (np.sum(pow_t[:, 1:], axis=1, keepdims=True) + 1e-12)
    w_dphi_mean = np.sum(w * dphi, axis=1)
    w_dphi_std = np.sqrt(np.sum(w * (dphi - w_dphi_mean[:, None]) ** 2, axis=1))

    win = np.hanning(n)[None, :]
    fft_x = np.fft.fftshift(np.fft.fft(x * win, axis=1), axes=1)
    psd = (np.abs(fft_x) ** 2) + 1e-12
    psd_mean = np.mean(psd, axis=1)
    psd_norm = psd / np.sum(psd, axis=1, keepdims=True)
    spec_entropy = -np.sum(psd_norm * np.log(psd_norm + 1e-12), axis=1) / np.log(n)
    spec_flatness = np.exp(np.mean(np.log(psd), axis=1)) / psd_mean
    spec_peak_ratio = np.max(psd, axis=1) / psd_mean
    occ_bw = np.mean(psd > (2.5 * psd_mean[:, None]), axis=1)
    subbands = np.sum(psd_norm.reshape(b, 8, n // 8), axis=2)

    ac = np.fft.ifft(np.abs(np.fft.fft(x, n=2 * n, axis=1)) ** 2, axis=1).real[:, :256]
    ac = ac / (ac[:, :1] + 1e-12)
    ac_short = np.max(np.abs(ac[:, 1:16]), axis=1)
    ac_ofdm = np.max(np.abs(ac[:, 28:70]), axis=1)
    ac_pri = np.max(np.abs(ac[:, 70:240]), axis=1)

    env_centered = pow_t - mean_p[:, None]
    env_ac = np.fft.ifft(np.abs(np.fft.fft(env_centered, n=2 * n, axis=1)) ** 2, axis=1).real[:, :256]
    env_ac = env_ac / (env_ac[:, :1] + 1e-12)
    env_pri_peak = np.max(env_ac[:, 40:240], axis=1)
    env_pri_lag = (np.argmax(env_ac[:, 40:240], axis=1) + 40).astype(np.float64) / 240.0

    _, spec_2ch = batch_complex_to_dual(x.astype(np.complex64))
    tf_max = np.max(spec_2ch[:, 0], axis=(1, 2))

    feats = np.column_stack(
        [
            amp_mean,
            amp_std,
            papr,
            p95_p50,
            kurt_amp,
            duty_proxy,
            c40,
            c42,
            dphi_mean,
            dphi_std,
            ddphi_abs_mean,
            ddphi_std,
            w_dphi_mean,
            w_dphi_std,
            spec_entropy,
            spec_flatness,
            spec_peak_ratio,
            occ_bw,
            subbands,
            ac_short,
            ac_ofdm,
            ac_pri,
            env_pri_peak,
            env_pri_lag,
            tf_max,
        ]
    ).astype(np.float32)
    return np.nan_to_num(feats, nan=0.0, posinf=10.0, neginf=-10.0)


def _load_mat_any(path: Path) -> Dict[str, Any]:
    try:
        return sp_io.loadmat(str(path))
    except NotImplementedError:
        out: Dict[str, Any] = {}
        with h5py.File(path, "r") as f:
            for k in f.keys():
                obj = f[k]
                if isinstance(obj, h5py.Dataset):
                    arr = obj[()]
                    if arr.dtype.names and "real" in arr.dtype.names and "imag" in arr.dtype.names:
                        arr = arr["real"] + 1j * arr["imag"]
                    out[k] = arr
        return out


def _stratified_train_val_test_split(
    y: np.ndarray,
    snrs: np.ndarray,
    train_frac: float,
    val_frac: float,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    train_idx, val_idx, test_idx = [], [], []
    snr_r = np.round(snrs).astype(int)
    for cls_id in np.unique(y):
        for s in np.unique(snr_r[y == cls_id]):
            pool = np.where((y == cls_id) & (snr_r == s))[0]
            rng.shuffle(pool)
            n = len(pool)
            if n < 3:
                test_idx.append(pool)
                continue
            n_tr = max(1, int(round(n * train_frac)))
            n_va = max(1, int(round(n * val_frac)))
            if n_tr + n_va >= n:
                n_tr = max(1, n - n_va - 1)
            train_idx.append(pool[:n_tr])
            val_idx.append(pool[n_tr : n_tr + n_va])
            test_idx.append(pool[n_tr + n_va :])
    tr = np.concatenate(train_idx)
    va = np.concatenate(val_idx)
    te = np.concatenate(test_idx)
    rng.shuffle(tr)
    rng.shuffle(va)
    rng.shuffle(te)
    assert len(set(tr.tolist()) & set(te.tolist())) == 0
    assert len(set(va.tolist()) & set(te.tolist())) == 0
    return tr, va, te


# This function downloads TI IWR1642 real OTA passive radar captures from Zenodo and extracts windows.
def download_and_load_ti_iwr1642(
    data_dir: Path = REAL_DATA_DIR / "ti_iwr1642",
    max_windows: int = 12000,
) -> Dict[str, Any]:
    downloaded_paths: List[Path] = []
    for fname, url in TI_IWR1642_FILES.items():
        downloaded_paths.append(download_file_cached(url, data_dir / fname, timeout_s=240))

    windows: List[np.ndarray] = []
    file_stats: List[Dict[str, Any]] = []
    per_file_cap = max(1, max_windows // len(downloaded_paths))

    for p in downloaded_paths:
        mat = _load_mat_any(p)
        arr = mat["retVal"] if "retVal" in mat else next(
            v for k, v in mat.items() if not k.startswith("__") and isinstance(v, np.ndarray) and np.iscomplexobj(v)
        )
        flat = arr.reshape(-1)
        n_avail = len(flat) // IQ_LENGTH
        take = min(n_avail, per_file_cap)
        step = max(1, n_avail // take)
        cnt = 0
        for idx in range(0, n_avail * IQ_LENGTH, step * IQ_LENGTH):
            if cnt >= take:
                break
            seg = flat[idx : idx + IQ_LENGTH]
            if len(seg) == IQ_LENGTH and float(np.sqrt(np.mean(np.abs(seg) ** 2))) > 1e-10:
                windows.append(seg)
                cnt += 1
        file_stats.append(
            {
                "file": p.name,
                "bytes": int(p.stat().st_size),
                "raw_shape": list(arr.shape),
                "windows_extracted": cnt,
            }
        )

    iq_c_all = batch_resample_unit_rms_1024(np.stack(windows, axis=0))
    return {
        "name": "TI_IWR1642_Passive_Radar_OTA",
        "source_url": "https://zenodo.org/records/6514946",
        "local_files": [str(p) for p in downloaded_paths],
        "file_stats": file_stats,
        "total_bytes": int(sum(p.stat().st_size for p in downloaded_paths)),
        "iq_c": iq_c_all,
        "n_samples": int(len(iq_c_all)),
    }


# This function downloads the real USRP OTA RadioML 2018.01a subset and creates stratified splits.
def load_heterosignal_amc2018a(
    data_dir: Path = REAL_DATA_DIR / "heterosignal7",
    seed: int = 701,
) -> CompactComplexSplit:
    zip_path = download_file_cached(HETEROSIGNAL_FILES["amc2018a.zip"], data_dir / "amc2018a.zip", timeout_s=300)
    dfs: List[pd.DataFrame] = []
    with zipfile.ZipFile(zip_path, "r") as zf:
        for name in sorted(zf.namelist()):
            if name.endswith(".parquet"):
                dfs.append(pd.read_parquet(io.BytesIO(zf.read(name))))
    df = pd.concat(dfs, ignore_index=True)

    modes = sorted(df["mode"].unique().tolist())
    mode_to_id = {m: i for i, m in enumerate(modes)}
    y = df["mode"].map(mode_to_id).to_numpy(dtype=np.int64)
    snrs = df["snr"].to_numpy(dtype=np.float32)

    n = len(df)
    iq_c = np.empty((n, IQ_LENGTH), dtype=np.complex64)
    for i, row in enumerate(df["iq"].tolist()):
        pair = np.vstack(row).astype(np.float32)
        iq_c[i] = pair[:, 0] + 1j * pair[:, 1]
    iq_c = batch_resample_unit_rms_1024(iq_c)

    tr, va, te = _stratified_train_val_test_split(y, snrs, train_frac=0.45, val_frac=0.05, seed=seed)
    return CompactComplexSplit(
        name="RadioML_2018_01a_OTA_USRP",
        source_url=HETEROSIGNAL_FILES["amc2018a.zip"],
        local_files=[str(zip_path)],
        total_bytes=int(zip_path.stat().st_size),
        class_names=modes,
        iq_train_c=iq_c[tr],
        y_train=y[tr],
        snr_train=snrs[tr],
        iq_val_c=iq_c[va],
        y_val=y[va],
        snr_val=snrs[va],
        iq_test_c=iq_c[te],
        y_test=y[te],
        snr_test=snrs[te],
    )


# This function downloads the 5-class RadChar pulsed radar dataset and creates stratified splits.
def load_heterosignal_rwc(
    data_dir: Path = REAL_DATA_DIR / "heterosignal7",
    seed: int = 702,
) -> CompactComplexSplit:
    zip_path = download_file_cached(HETEROSIGNAL_FILES["rwc.zip"], data_dir / "rwc.zip", timeout_s=300)
    iq_parts: List[np.ndarray] = []
    y_parts: List[np.ndarray] = []
    snr_parts: List[np.ndarray] = []

    with zipfile.ZipFile(zip_path, "r") as zf:
        for name in sorted(zf.namelist()):
            if name.endswith(".h5"):
                with h5py.File(io.BytesIO(zf.read(name)), "r") as hf:
                    iq_parts.append(hf["iq"][:].astype(np.complex64))
                    lbl = hf["labels"][:]
                    y_parts.append(lbl["signal_type"].astype(np.int64))
                    snr_parts.append(lbl["signal_to_noise_ratio"].astype(np.float32))

    iq_c = batch_resample_unit_rms_1024(np.concatenate(iq_parts, axis=0))
    y = np.concatenate(y_parts, axis=0)
    snrs = np.concatenate(snr_parts, axis=0)

    tr, va, te = _stratified_train_val_test_split(y, snrs, train_frac=0.45, val_frac=0.05, seed=seed)
    return CompactComplexSplit(
        name="RadChar_Pulsed_Radar",
        source_url=HETEROSIGNAL_FILES["rwc.zip"],
        local_files=[str(zip_path)],
        total_bytes=int(zip_path.stat().st_size),
        class_names=list(RADCHAR_CLASS_NAMES),
        iq_train_c=iq_c[tr],
        y_train=y[tr],
        snr_train=snrs[tr],
        iq_val_c=iq_c[va],
        y_val=y[va],
        snr_val=snrs[va],
        iq_test_c=iq_c[te],
        y_test=y[te],
        snr_test=snrs[te],
    )


# This function downloads the 11-class RadioML 2016.10a dataset and creates stratified splits.
def load_radioml2016_10a(
    data_dir: Path = REAL_DATA_DIR / "rml2016_10a",
    seed: int = 703,
) -> CompactComplexSplit:
    tar_path = download_file_cached(RML2016_URL, data_dir / "RML2016.10a.tar.bz2", timeout_s=300)
    with tarfile.open(tar_path, "r:bz2") as tf:
        member = next(m for m in tf.getmembers() if m.name.endswith(".pkl"))
        raw_dict = pickle.load(tf.extractfile(member), encoding="latin1")

    mods = sorted({k[0] for k in raw_dict.keys()})
    mod_to_id = {m: i for i, m in enumerate(mods)}

    iq_list: List[np.ndarray] = []
    y_list: List[np.ndarray] = []
    snr_list: List[np.ndarray] = []
    for (mod, snr), arr in raw_dict.items():
        c = (arr[:, 0, :] + 1j * arr[:, 1, :]).astype(np.complex64)
        iq_list.append(c)
        y_list.append(np.full(arr.shape[0], mod_to_id[mod], dtype=np.int64))
        snr_list.append(np.full(arr.shape[0], float(snr), dtype=np.float32))

    iq_c = np.concatenate(iq_list, axis=0)
    y = np.concatenate(y_list, axis=0)
    snrs = np.concatenate(snr_list, axis=0)

    tr, va, te = _stratified_train_val_test_split(y, snrs, train_frac=0.45, val_frac=0.05, seed=seed)
    return CompactComplexSplit(
        name="RadioML_2016_10a_220k",
        source_url=RML2016_URL,
        local_files=[str(tar_path)],
        total_bytes=int(tar_path.stat().st_size),
        class_names=mods,
        iq_train_c=iq_c[tr],
        y_train=y[tr],
        snr_train=snrs[tr],
        iq_val_c=iq_c[va],
        y_val=y[va],
        snr_val=snrs[va],
        iq_test_c=iq_c[te],
        y_test=y[te],
        snr_test=snrs[te],
    )


def inspect_heterosignal_archive(zip_path: Path) -> Dict[str, Any]:
    info: Dict[str, Any] = {"zip": zip_path.name, "entries": []}
    with zipfile.ZipFile(zip_path, "r") as zf:
        for name in zf.namelist():
            zinfo = zf.getinfo(name)
            entry: Dict[str, Any] = {"name": name, "size": zinfo.file_size}
            if name.endswith(".parquet"):
                with zf.open(name) as f:
                    df = pd.read_parquet(io.BytesIO(f.read()))
                entry["columns"] = list(df.columns)
                entry["rows"] = len(df)
                entry["dtypes"] = {c: str(df[c].dtype) for c in df.columns}
            elif name.endswith((".h5", ".hdf5")):
                raw = zf.read(name)
                with h5py.File(io.BytesIO(raw), "r") as hf:
                    entry["h5_keys"] = {k: (list(hf[k].shape), str(hf[k].dtype)) for k in hf.keys()}
            info["entries"].append(entry)
    return info
