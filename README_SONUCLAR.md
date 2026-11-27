# KALKAN-PASIF — Doğrulanmış Arşiv Paketi (`AegisWaveFormer v3.3`)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24603690.svg)](https://doi.org/10.5281/zenodo.24603690) ([Zenodo Kaydı: 10.5281/zenodo.24603690](https://doi.org/10.5281/zenodo.24603690))

Bu klasör, **Passive Urban Shield (`KALKAN-PASIF`)** projesinin **`AegisWaveFormer v3.3`** üretim paketini, tamamen görmediği (**sıfır sızıntılı**) **402,927 test örneğini**, **5 tohumlu** istatistiksel analizi, **4 aynı-reçete derin öğrenme tabanını**, **6 kontrollü bileşen ablasyonunu**, **non-oracle 3-istasyonlu deghosting PCL + 4-istasyonlu TDOA IMM-Kalman Monte Carlo** doğrulamalarını ve PyTorch/scikit-learn gerektirmeyen tek başına ONNX çıkarım betiğini içerir.

## `AegisWaveFormer v3.3` Doğrulanmış Sıfır-Sızıntılı Sonuçlar

- **Mimari (`1,073,049` Parametre, ONNX Parite `1.43e-06`)**: 4-kollu Fizik-Tabanlı Çoklu-Çözünürlüklü STFT (`n_fft=32, 64, 128`) + 62-boyutlu tam Swami–Sadler HOC ($C_{20}, C_{40}, C_{41}, C_{42}, C_{60}, C_{61}, C_{63}$) / Siklostasyoner Fizik Kolu + 3-katmanlı Hafif Conformer + SNR-Duyarlı OOD (`all_snr_knn_bank` aktif) + Multi-K (`K=2,4,8,16`) OOF kalibrasyonlu Saf-NumPy MLP Füzyon Bankası + Split Conformal (`alpha=0.05`).
- **5 Tohum Ortalaması (`seed 42, 137, 2024, 31415, 777`)**:
  - **Standart (`84.000`)**: Tüm SNR `%80.02 ± 0.91` | Makro-F1 `%81.71 ± 0.66` | **Op (`>=0 dB`) `%99.19 ± 0.47`** (`seed_42 %99.49`, `Ens2 %99.71`) | **Op Miss `%0.00`** | Op FAR `%1.72 ± 1.29` (`Ens2 %0.51`)
  - **Sert 5-Tap NLOS + Clip (`20.988`)**: Op `%99.48 ± 0.19` (`seed_42 %99.80`, `Ens2 %99.86`) | Op FAR `%0.80 ± 0.46` (`Ens2 %0.14`)
  - **Aşırı Alan-Dışı 7-Tap Shift (`12.600`)**: Op `%97.33 ± 1.99` (`seed_42 %99.21`, `Ens2 %99.40`)
  - **SNR-Duyarlı OOD (`14.994`)**: Op AUROC `%88.43 ± 1.13` (`seed_42 %90.06`); All-SNR $k$-NN kapısı düşük-SNR ID yanlış-OOD oranını `%24.42 -> %6.87` seviyesine (3.6×) düşürür.
- **Aynı-Reçete Karşılaştırma ve Ablasyonlar**:
  - `AegisWaveFormer`, standart (`99.49%`/`99.71%`), sert (`99.80%`/`99.86%`) ve 7-tap aşırı kayma (`99.21%`/`99.40%`) operasyonel doğruluğunda `ResNet1D_SE`, `CNN_GRU_Baseline`, `SpectroViT_Tiny` ve `MCLDNN` modellerinin tamamını geride bırakır (McNemar $p \le 1.25 \times 10^{-3}$).
  - 6 kontrollü ablasyon; Physics DR, PSD, HOC, Multi-Res STFT, OE ve EDL+SupCon+Risk bileşenlerinin katkısını tek tek doğrular.
- **Harici Veri Setleri ve Sıfır-Atış Donanım Kontrolleri**:
  - **RadChar (`10.005` test, 5 sınıf)**: `K=1 %86.32` (`Op %100.00`, `ECE %1.97`) → `K=8 %94.30` (`Op %100.00`, `ECE %1.36`) — `ResNet1D_SE`'den `+2.42 pp` önde.
  - **RadioML 2018.01a Gerçek USRP OTA (`9.944` test, 24 sınıf)**: `K=1 %42.24` (`Op %61.53`) → `K=8 %52.40` (`Op %76.77`) — tüm tabanlardan önde.
  - **RadioML 2016.10a (`110.000` test, 8× FFT)**: `K=1 Op %90.86` → `K=8 Op %99.69`.
  - **Gerçek Donanım & Negatif Kontroller**: TI IWR1642 (`12k`): `%87.50` iyi huylu (`%2.73` kapılı OOD vs `%100` kapısız); USRP OTA Termal Gürültü (`786`): `%97.58` iyi huylu (`%2.42` tehdit FAR); USRP İyi Huylu Haberleşme (`890`): `%40.0` iyi huylu / `%43.5` OOD / `%60.0` tehdit bayrağı (açık-set tabanbant örtüşme sınırı dürüstçe raporlanmıştır).
- **Non-Oracle 3-İstasyon PCL + IMM-Kalman (`100 Std / 25 Sert-ESM`) ve CPU ONNX (`i7-14700HX`, 8 thread)**:
  - **100 Standart Koşu**: Medyan `5.89 m` | Ort. `8.88 m` | P95 `25.13 m` | Süreklilik `%93.41` | OOD Karantina `%76.0` | DSI `41.79 dB` | TDOA `3.35 m` | Yanlış İz `29/100` (`0.29/koşu`) | Waveform-CFAR (10 anlık görüntü): `41.72 dB` DSI, `%42.5` tek-pencere recall, `24.29 m` deghosted hata.
  - **25 Sert-ESM Koşu**: Medyan `5.46 m` | Ort. `5.92 m` | Süreklilik `%93.51` | OOD Karantina `%75.0`.
  - **CPU ONNX**: FP32 (`4.63 MB`) `1.981 ms` p50; Dynamic INT8 (`2.86 MB`) `2.375 ms` p50, doğruluk kaybı yok (`%78.77` Std / `%99.49` Op / `%90.04` Op OOD AUROC).

## Klasör İçeriği

- `paper/` — LaTeX kaynağı ([main.tex](paper/main.tex)) ve 300 DPI beyaz zeminli makale şekilleri (`paper/figures/`) — Makale PDF'i [Zenodo (DOI: 10.5281/zenodo.24603690)](https://doi.org/10.5281/zenodo.24603690) üzerinde yayımlanmaktadır.
- `models/` — `AegisWaveFormer.onnx` (FP32), `AegisWaveFormer_int8.onnx` (INT8), `AegisWaveFormer_ens2.onnx`, `AegisWaveFormer.pt`, `ood_detector.json`, `ood_detector_ens2.json`, `conformal_calibrator.json`, `multiframe_calibrator.json`
- `reports/` — `archival_benchmark_report.json` (tüm 5 aşama), `v3_massive_unseen_report.json`
- `plots_sadece_aegiswaveformer/` — 5 adet AegisWaveFormer v3.3 grafiği
- `inference_standalone.py` — PyTorch/scikit-learn gerektirmeyen tek başına ONNX çıkarım betiği
