# KALKAN-PASIF & AegisWaveFormer v3.3

**Passive Urban RF / Radar Cognitive Shield — Zero-Emission Threat Classification, Multi-K Evidential Fusion, Conformal Abstention, SNR-Aware Out-of-Distribution Quarantine & Non-Oracle 3-Station IMM-Kalman TDOA/PCL Localization**

[![Model Params](https://img.shields.io/badge/AegisWaveFormer_v3.3-1.07M_Params-0ea5e9)](#architecture-overview)
[![Unseen Test Bench](https://img.shields.io/badge/Unseen_Test_Samples-402%2C927-10b981)](#benchmark-highlights-402927-unseen-samples)
[![ONNX Runtime](https://img.shields.io/badge/ONNX-FP32_%7C_INT8_%7C_Ens2-6366f1)](#model-artifacts--quickstart)
[![Zero Threat Miss](https://img.shields.io/badge/Operational_Threat_Miss-0.00%25-22c55e)](#benchmark-highlights-402927-unseen-samples)
[![5-Seed & Ablations](https://img.shields.io/badge/Archival_Suite-5_Seeds_%2B_4_Baselines_%2B_6_Ablations-f59e0b)](#archival-benchmark-suite-5-seed-baselines--ablations)
[![Research Paper](https://img.shields.io/badge/Research_Paper-Zenodo_PDF-b31b1b)](https://doi.org/10.5281/zenodo.24603690)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24603690.svg)](https://doi.org/10.5281/zenodo.24603690)

`AegisWaveFormer v3.3` is the core RF/Radar cognitive perception engine of **KALKAN-PASIF** (*Passive Urban Shield*), designed to detect, classify, calibrate, and track airborne RF and radar threats in dense urban multipath environments **without emitting active radar energy**. Evaluated end-to-end across **401,251 unique strictly unseen test samples** (**402,927 total evaluations** including 1,676 USRP OTA benign negative controls), **5 independent training seeds**, **4 matched-recipe deep baselines**, **6 controlled component ablations**, and **100 Standard + 25 Harsh-ESM non-oracle 3-station deghosted PCL + 4-station TDOA IMM-Kalman Monte Carlo sorties**.

> 📄 **Research Paper (PDF on Zenodo):** [Zenodo DOI: 10.5281/zenodo.24603690](https://doi.org/10.5281/zenodo.24603690) ([LaTeX source](paper/main.tex) | [Publication figures](paper/figures))

---

## Visual Results — AegisWaveFormer v3.3 Standalone Performance

### 1. Executive Scorecard (`402,927` Unseen Samples)
![AegisWaveFormer Ozet Karne](plots_sadece_aegiswaveformer/05_aegis_ozet_karne.png)

### 2. SNR Sensitivity & Multi-K Evidential Fusion (`K = 1 -> 16`)
![SNR ve Coklu Cerceve Fuzyonu](plots_sadece_aegiswaveformer/01_aegis_snr_ve_coklu_cerceve.png)

### 3. Native Real RF/Radar Datasets & Zero-Shot Hardware Threats (`IWR1642`, `RadChar`, `RadioML`)
![Gercek Veri Setleri ve Donanim Sonuclari](plots_sadece_aegiswaveformer/02_aegis_gercek_veriler_performans.png)

### 4. Confusion Matrix, Conformal Gate & Multi-Family OOD Quarantine
![Karisiklik Matrisi ve OOD Analizi](plots_sadece_aegiswaveformer/03_aegis_karisiklik_matrisi_ve_ood.png)

### 5. Non-Oracle City Shield 100-Run Live ONNX + IMM-Kalman Monte Carlo Telemetry
![Sehir Kalkani 100 Monte Carlo Telemetri](plots_sadece_aegiswaveformer/04_aegis_sehir_kalkani_100_montecarlo.png)

---

## Benchmark Highlights (`402,927` Unseen Samples)

| Evaluation Suite | Unseen Samples | Key Metrics (`AegisWaveFormer v3.3`) |
| --- | ---: | --- |
| **5-Seed Mean ± Std (`seed 42,137,2024,31415,777`)** | 84,000 | `80.02±0.91%` All \| `81.71±0.66%` F1 \| `99.19±0.47%` Op (`>=0 dB`) \| `0.00%` Op Miss \| `1.72±1.29%` Op FAR |
| **Seed 42 / Lightweight `Ens2` (`K=1`)** | 84,000 | `78.75% / 80.04%` All \| `99.49% / 99.71%` Op \| `1.31% / 0.51%` Op FAR \| `0.00%` Miss |
| **Harsh In-Support 5-Tap NLOS + Clip (`K=1`)** | 20,988 | 5-Seed: `99.48±0.19%` Op \| Seed 42: `99.80%` Op (`0.34%` FAR) \| `Ens2: 99.86%` Op (`0.14%` FAR) |
| **Extreme Out-of-Support 7-Tap Shift (`K=1`)** | 12,600 | 5-Seed: `97.33±1.99%` Op \| Seed 42: `99.21%` Op (`1.54%` FAR) \| `Ens2: 99.40%` Op (`1.21%` FAR) |
| **Conformal Gate (`alpha=0.05`, Seed 42)** | 84,000 | `95.26%` Op Sel. Coverage -> `99.94%` Sel. Accuracy \| `0.15%` Sel. FAR (`99.98%` All-SNR Sel. Acc) |
| **Multi-K Fusion (`K=4 / 8 / 16`, Seed 42)** | 53,760 | `84.55%` (`K=4`) -> `84.97%` (`K=8`) -> `85.12%` (`K=16`, `100.00%` Op, `0.00%` Op FAR, `-5 dB: 100%`) |
| **3-Family Unseen OOD (FMCW, Costas, Barrage)** | 14,994 | `K=1` Op AUROC `90.06%` (`88.43±1.13%` 5-seed) -> `K=4` Op AUROC `91.69%`; All-SNR gate cuts low-SNR false-OOD `24.42% -> 6.87%` |
| **Zero-Shot Real Hardware & USRP Neg Controls** | 23,980 | TI `IWR1642`: `87.50%` benign (`2.73%` gated OOD vs `100%` ungated); USRP Thermal Noise: `97.58%` benign; `RadChar Op`: `100.00%` threat/OOD |
| **Native `RadioML 2016.10a` (11 classes, 8× FFT)** | 110,000 | `K=1 Op: 90.86%` (`ECE 2.11%`) \| `K=4 Op: 98.46%` \| `K=8 Op: 99.69%` |
| **Native `RadChar` Pulsed Radar (5 classes)** | 10,005 | `K=1: 86.32% All / 100.00% Op` (`ECE 1.97%`) \| `K=8: 94.30% All / 100.00% Op` (`ECE 1.36%`) |
| **Native `RadioML 2018.01a` USRP (24 classes)** | 9,944 | `K=1: 42.24% All / 61.53% Op` \| `K=4: 48.51% / 71.04% Op` \| `K=8: 52.40% / 76.77% Op` |

### Archival Benchmark Suite (5-Seed, Baselines & Ablations)

Full archival JSON results live in [reports/archival_benchmark_report.json](reports/archival_benchmark_report.json) and [reports/v3_massive_unseen_report.json](reports/v3_massive_unseen_report.json):
- **Matched-Recipe Baselines (`ResNet1D_SE`, `CNN_GRU_Baseline`, `SpectroViT_Tiny`, `MCLDNN`)**: Under the identical DR+OE+SupCon+Risk recipe, `AegisWaveFormer` leads Operational ($\ge 0\text{ dB}$) accuracy across Standard (`99.49%` / `99.71%` Ens2 vs `97.70%–98.84%`), Harsh (`99.80%` / `99.86%` Ens2 vs `96.61%–98.93%`), and Extreme Out-of-Support (`99.21%` / `99.40%` vs `92.04%–98.72%`), as well as native `RadChar` (`+2.42 pp` over `ResNet1D_SE`) and real OTA `RadioML 2018.01a` (`+5.52 pp` Op over `ResNet1D_SE`). McNemar tests confirm statistical significance ($p \le 1.25\times 10^{-3}$).
- **6 Controlled Component Ablations**: Removing Physics DR collapses Harsh/OOS Op accuracy to `96.13%` (`10.29%` FAR) and `88.06%` (`32.92%` FAR); removing the Non-Coherent PSD branch degrades Barrage Jammer OOD AUROC (`77.95% -> 58.95%`) and OOS FAR (`1.54% -> 13.42%`); removing exact Swami–Sadler HOC/Cyclo cues drops FMCW LPI OOD AUROC (`98.23% -> 90.52%`) and quadruples OOS FAR (`1.54% -> 6.25%`); and CE-only training degrades OOS FAR (`1.54% -> 23.54%`).

### Runtime & Non-Oracle 3-Station City Shield Telemetry

- **Parameters & Hardware**: `1,073,049` (`NVIDIA GeForce RTX 4070 Laptop GPU`, `Intel Core i7-14700HX` 20C/28T, PyTorch `2.14.1+cu126`, ONNX Runtime `1.32.0`, 8 threads)
- **FP32 ONNX (`4.63 MB`)**: `78.75%` Std All \| `99.50%` Std Op \| `1.981 ms` (`b=1` p50, `2.186 ms` p95) \| `1,798.4` samples/s (`b=256`)
- **INT8 ONNX (`2.86 MB`)**: `78.77%` Std All \| `99.49%` Std Op \| `90.04%` Op OOD AUROC \| `2.375 ms` (`b=1` p50, `2.813 ms` p95) \| `1,744.6` samples/s (`b=256`)
- **Non-Oracle City Shield Monte Carlo (3-Station Deghosted PCL + 4-Station TDOA + IMM-Kalman + 2-Frame ESM)**:
  - **100 Standard Sorties**: Median RMSE `5.89 m` \| Mean `8.88 m` \| P95 `25.13 m` \| Stealth Mean `12.71 m` \| Continuity `93.41%` \| OOD Quarantine `76.0%` \| TDOA Error `3.35 m` \| DSI `41.79 dB` \| False-Alarm Tracks `29` across `100` sorties (`0.29/run`) \| 10-Snapshot 3-Station Waveform-CFAR: `41.72 dB` DSI, `42.5%` single-snapshot recall, `24.29 m` deghosted error.
  - **25 Harsh-ESM Sorties**: Median RMSE `5.46 m` \| Mean `5.92 m` \| P95 `7.78 m` \| Stealth `7.14 m` \| Continuity `93.51%` \| OOD Quarantine `75.0%` \| `8` FA tracks (`0.32/run`).

---

## Architecture Overview

1. **Multi-Branch IQ + Multi-Scale STFT + Swami–Sadler Physics HOC Front-End**: Computes 3-resolution Hann-windowed STFT (`n_fft = 32, 64, 128`) and 62 exact higher-order cumulant ($C_{20}, C_{40}, C_{41}, C_{42}, C_{60}, C_{61}, C_{63}, M_{42}/M_{21}^2$) & cyclostationary physics descriptors natively inside the ONNX graph (`1.07M` parameters).
2. **Multi-K Evidential & Pure-NumPy Calibrator Bank (`K = 2, 4, 8, 16`)**: Fuses consecutive burst evidence via uncertainty-weighted Bayesian log-posterior + 44 K-normalized Welch PSD/autocorrelation features and 3-seed bagged pure-NumPy MLPs.
3. **Conformal Abstention & SNR-Aware OOD Quarantine**: Combines split conformal prediction (`alpha = 0.05`) with class-conditional Mahalanobis + deep k-NN (`knn_bank`) + All-SNR ID manifold gating (`all_snr_knn_bank`).
4. **Non-Oracle Passive Urban City Shield Pipeline**: Integrates Direct-Signal Interference (DSI) suppression (`41.79 dB` mean), non-oracle 3-station bistatic ellipse deghosting & 2D CA-CFAR, 4-station TDOA multilateration (`3.35 m` mean error), IMM-Kalman tracking (`CV + CA + CT`), and 2-frame ESM verification.

---

## Repository Layout

```text
.
├── inference_standalone.py          # Zero-training-code standalone ONNX inference & Multi-K fusion CLI
├── run_archival_suite.py            # 5-Stage archival benchmark (5 seeds, baselines, ablations, ONNX, MC)
├── paper/                           # LaTeX source (main.tex) & 300 DPI figures/ (PDF hosted on Zenodo DOI)
├── models/                          # Exported FP32, INT8, Ens2 ONNX, PyTorch checkpoint & OOD/Multi-K calibrators
├── passive_shield/                  # Core Python package (DSP, AegisWaveFormer, OOD, tracker, TDOA, PCL)
├── plots_sadece_aegiswaveformer/    # Standalone AegisWaveFormer visual result sheets
├── reports/                         # archival_benchmark_report.json & v3_massive_unseen_report.json
├── tests/                           # Unit & integration test suite (33 tests)
├── generate_aegis_only_plots.py     # Reproducible standalone plot generator from v3_massive_unseen_report.json
├── README_SONUCLAR.md               # Turkish benchmark & verification summary
├── CITATION.cff                     # Machine-readable Zenodo DOI citation metadata
├── LICENSE                          # MIT License
└── requirements.txt                 # Python dependencies
```

---

## Model Artifacts & Quickstart

```bash
python -m venv .venv
# Windows (PowerShell):
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate
pip install -r requirements.txt

python inference_standalone.py --multiframe 8
python inference_standalone.py --int8 --multiframe 16
python inference_standalone.py --ensemble --multiframe 4
python inference_standalone.py --input sample_iq.npy
pytest tests -v
```

---

## Paper & Citation

Full methodological details, Swami--Sadler higher-order cumulant derivations, 5-seed statistical significance tables, controlled component ablations, real USRP OTA negative controls, and non-oracle 3-station PCL tracking evaluations are documented in the [Zenodo research paper (DOI: 10.5281/zenodo.24603690)](https://doi.org/10.5281/zenodo.24603690) ([LaTeX source](paper/main.tex)).

```bibtex
@article{yigit2026aegiswaveformer,
  author    = {Yi\u{g}it, Mustafa Mert},
  title     = {AegisWaveFormer: Physics-Informed Multi-Branch RF Signal Classification with Open-Set Rejection and Non-Oracle Passive Tracking under Domain Shift},
  year      = {2026},
  publisher = {Zenodo},
  version   = {v3.3},
  doi       = {10.5281/zenodo.24603690},
  url       = {https://doi.org/10.5281/zenodo.24603690},
  note      = {AegisWaveFormer v3.3 archival release, code and ONNX artifacts: https://github.com/mert44mmy/AegisWaveFormer_v3.3}
}
```

