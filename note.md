--------note:Mustafa Mert Yiğit-AegisWaveFormer_v3.3

note: "The data and results have been verified twice; we have made good progress on the project, with only the field tests and the validation process remaining."


1. Signal Classes (6 Known + 3 Unknown OOD)
0 - ambient_noise (Benign): Urban ambient noise (lightly colored AR(1) + impulsive noise).
1 - urban_clutter_5g_wifi (Benign): Civilian 5G/Wi-Fi OFDM traffic (64-FFT, QPSK/16-QAM).
2 - commercial_uav_ofdm (Threat): Commercial drone video/telemetry link (32-FFT OFDM, Zadoff-Chu synchronization + propeller FM signature).
3 - fpv_fhss_control (Threat): FPV drone frequency-hopping control signal (3–7 hops, GFSK).
4 - uav_sar_lfm_radar (Critical Threat): UAV-based SAR/LFM pulsed radar (linear frequency-modulated chirp).
5 - aircraft_pulse_doppler (Critical Threat): Airborne high-PRF Pulse-Doppler radar (Barker-7/13 phase-coded).
OOD (3 threat families not encountered during training):
unknown_fmcw_jammer_lpi: Continuous triangular/sawtooth FMCW jammer.
unknown_costas_hopped_radar: Costas-coded low-probability-of-intercept (LPI) frequency-hopping radar.
unknown_barrage_swept_jammer: Wideband noise + swept-frequency jammer.

2. Issues Encountered & Solutions (Brief List)
False alarms due to channel drift: The model, trained on a "clean" channel, faltered under multipath/clipping conditions → Implemented real-time Physics-based Domain Randomization (DR) on the GPU.
Noise class shortcut: The model would "cheat" if colored noise were present only in class 0 → Applied noise symmetrically across all classes.
BatchNorm (BN) shift during Out-of-Distribution (OOD) exposure: Unfamiliar signals corrupted BN statistics → Froze BN layers (set to `eval` mode) during OOD exposure.
False OOD alarms at low SNR: Weak, legitimate signals were being misclassified as OOD (24.4% error rate) → Reduced to 6.87% using a dual-gate mechanism (`all_snr_knn_bank`).
Failure at low SNR with a single window: Detection at -10 dB was challenging using only one window (43.8% success rate) → Improved to 78.8% using Multi-K (K=2–16) fusion.
ONNX portability: Integrated multiple STFT operations and Swami–Sadler Higher-Order Cumulants (HOC) directly into the ONNX graph (1.98 ms CPU latency).
DSI (Direct Signal Interference) in passive radar: The +45 dB direct-path transmitter signal masked the target → Suppressed it by ~41.8 dB using ECA-B.
Ghost targets in non-oracle PCL (Passive Coherent Location): Ellipse intersections from two stations generated ghost targets → Resolved using a third station for range + Doppler verification ("deghosting") combined with an IMM-Kalman filter, achieving a median error of 5.89 m. Open-ended frontiers: Zero-shot detection of civilian communications using a clean USRP (60% threat flag rate; requires a field-verified whitelist), 14.3% increase in ECE at K=16, and a 78.0% AUROC for a barrage jammer. 

3. Key Python Classes in the Code (What Do They Do?)
AegisWaveFormer (models/aegis_waveformer.py): The primary 4-branch model (1.07M parameters)—integrates raw I/Q, multi-STFT, PSD, and physics-based branches using FiLM and Conformer architectures.
Helpers: ComplexConv1d (phase-preserving complex 1D convolution), FixedComplexSTFT1D (in-ONNX 32/128-point STFT), PhysicsHOCAndCycloBranch (62-D Swami–Sadler cumulant + cyclostationary branch), and ConformerBlock (attention + depthwise convolution + SwiGLU).
ResNet1D_SE, SpectroViT_Tiny, MCLDNN, CNN_GRU_Baseline, RFFeatureSVM (models/modern_nets.py, baselines.py): Competing models used for benchmarking under the same experimental setup.
CosinePrototypeOOD (models/calibration.py): Computes an OOD (Out-of-Distribution) score based on 4 signals; includes an `all_snr_knn_bank` gate to suppress false alarms at low SNR levels.
ConformalCalibrator (models/calibration.py): Generates a prediction set with a confidence level of α=0.05; defaults to "abstain" if the prediction is uncertain.
MultiFrameEvidenceCalibrator & MultiFrameCalibratorBank (models/calibration.py): Aggregates K=2, 4, 8, or 16 frames using a Bayesian approach, 44 PSD features, and a pure-NumPy MLP.
ModelEMA (benchmark/v3_training.py): Enhances stability by maintaining an exponential moving average of the model weights during training.
MultiSensorEKFTracker & Track (simulation/tracker.py): An IMM-Kalman tracker utilizing three motion models (CV/CA/CT). Manages tracks by combining TDOA and PCL measurements.
PCLTargetEcho, PCLDetection, PCLFrameResult (simulation/pcl_radar.py): Data structures for passive radar target echoes, CFAR detections, and frame results.
SimEntity, CitySimulationReport (simulation/city_scenario.py): Targets within a 4×4 km urban scenario and the simulation output report.
AegisWaveFormerStandalone (inference_standalone.py): A production-ready class that performs inference—incorporating ONNX, OOD (Out-of-Distribution) detection, conformal prediction, and Multi-K logic—without requiring PyTorch or scikit-learn.