"""Makale icin 300 DPI beyaz zeminli 4 adet yayin grafigini ureten betik."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PAPER_DIR = Path(__file__).resolve().parent
ARCHIVAL_PATH = PAPER_DIR.parent / "reports" / "archival_benchmark_report.json"
MASSIVE_PATH = PAPER_DIR.parent / "reports" / "v3_massive_unseen_report.json"
FIG_DIR = PAPER_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update(
    {
        "figure.facecolor": "#ffffff",
        "axes.facecolor": "#ffffff",
        "axes.edgecolor": "#334155",
        "axes.linewidth": 0.9,
        "axes.labelcolor": "#0f172a",
        "text.color": "#0f172a",
        "xtick.color": "#1e293b",
        "ytick.color": "#1e293b",
        "grid.color": "#cbd5e1",
        "grid.linestyle": "--",
        "grid.alpha": 0.6,
        "legend.facecolor": "#ffffff",
        "legend.edgecolor": "#94a3b8",
        "legend.framealpha": 0.95,
        "font.family": "DejaVu Sans",
        "font.size": 9.0,
    }
)


def _sorted_snr(curve: Dict[str, Any]) -> Tuple[List[float], List[float]]:
    items = sorted((float(k.replace("dB", "")), float(v) * 100.0) for k, v in curve.items())
    return [p[0] for p in items], [p[1] for p in items]


def make_fig01_snr_multiframe(rep: Dict[str, Any], arch: Dict[str, Any], out_path: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.2), dpi=300)
    mf = rep["unseen_multiframe_fusion"]
    series = [
        ("K1", "Single Window (K=1)", "#0072B2", "o", "-", 1.9),
        ("K4", "Multi-Frame (K=4)", "#009E73", "s", "--", 2.0),
        ("K8", "Multi-Frame (K=8)", "#E69F00", "^", "-.", 2.1),
        ("K16", "Multi-Frame (K=16)", "#D55E00", "D", "-", 2.3),
    ]

    for key, lbl, col, mk, ls, lw in series:
        d = mf["standard"][key]
        xs, ys = _sorted_snr(d["snr_curve"])
        ax1.plot(
            xs,
            ys,
            marker=mk,
            linestyle=ls,
            color=col,
            linewidth=lw,
            markersize=4.4,
            label=f"{lbl}: All={d['overall_accuracy']*100:.2f}% | Op={d['operational_snr0_accuracy']*100:.2f}%",
        )
    ax1.axhline(90.0, color="#64748b", linestyle=":", linewidth=1.2, label="90% Reference")
    ax1.axvspan(-15.5, -5.0, color="#fee2e2", alpha=0.45)
    ax1.set_title("(a) Standard Unseen Channel (3,360 Matched Bursts)", fontsize=9.8, fontweight="bold")
    ax1.set_xlabel("SNR (dB)")
    ax1.set_ylabel("6-Class Accuracy (%)")
    ax1.set_xticks([-15, -10, -5, 0, 5, 10, 15])
    ax1.set_ylim(10, 105)
    ax1.grid(True)
    ax1.legend(loc="lower right", fontsize=7.2)

    for key, lbl, col, mk, ls, lw in series:
        d = mf["harsh"][key]
        xs, ys = _sorted_snr(d["snr_curve"])
        ax2.plot(
            xs,
            ys,
            marker=mk,
            linestyle=ls,
            color=col,
            linewidth=lw,
            markersize=4.4,
            label=f"{lbl}: All={d['overall_accuracy']*100:.2f}% | Op={d['operational_snr0_accuracy']*100:.2f}%",
        )
    oos = arch["stage1_five_seed"]["seed_42"]["out_of_support"]
    xs_o, ys_o = _sorted_snr(oos["snr_curve"])
    ax2.plot(
        xs_o,
        ys_o,
        marker="x",
        linestyle=":",
        color="#CC79A7",
        linewidth=1.9,
        markersize=5.0,
        label=f"7-Tap OOS Shift (K=1): All={oos['overall_accuracy']*100:.2f}% | Op={oos['operational_snr0_accuracy']*100:.2f}%",
    )
    ax2.axhline(90.0, color="#64748b", linestyle=":", linewidth=1.2)
    ax2.axvspan(-15.5, -2.0, color="#fef3c7", alpha=0.45)
    ax2.set_title("(b) Harsh 5-Tap (2,880 Bursts) & 7-Tap OOS Shift (12.6k)", fontsize=9.8, fontweight="bold")
    ax2.set_xlabel("SNR (dB)")
    ax2.set_ylabel("6-Class Accuracy (%)")
    ax2.set_xticks([-15, -12, -7, -2, 3, 8, 13, 15])
    ax2.set_ylim(10, 105)
    ax2.grid(True)
    ax2.legend(loc="lower right", fontsize=7.0)

    fig.tight_layout(pad=1.2)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def make_fig02_confusion_ood(rep: Dict[str, Any], out_path: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.3), dpi=300, gridspec_kw={"width_ratios": [1.08, 1.0]})

    cm = np.array(rep["combined_op_confusion_matrix"], dtype=np.float64)
    row_pct = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1.0) * 100.0
    classes = ["Noise", "5G/WiFi", "UAV-OFDM", "FPV-FHSS", "SAR-LFM", "Pulse-Dop"]

    im = ax1.imshow(row_pct, cmap="Blues", vmin=0.0, vmax=100.0, aspect="auto")
    cbar = fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.04)
    cbar.set_label("Row Recall (%)", fontsize=8.4)
    ax1.set_xticks(range(len(classes)))
    ax1.set_yticks(range(len(classes)))
    ax1.set_xticklabels(classes, rotation=28, ha="right", fontsize=8.2)
    ax1.set_yticklabels(classes, fontsize=8.2)
    ax1.set_xlabel("Predicted Class")
    ax1.set_ylabel("True Class")
    n_op_total = int(cm.sum())
    ax1.set_title(f"(a) Operational Confusion Matrix (SNR>=0 dB, N={n_op_total:,})", fontsize=9.6, fontweight="bold")
    ax1.grid(False)

    for i in range(row_pct.shape[0]):
        for j in range(row_pct.shape[1]):
            val = row_pct[i, j]
            txt_col = "#ffffff" if val >= 55.0 else "#0f172a"
            weight = "bold" if i == j else "normal"
            txt = f"{val:.1f}%" if val >= 0.05 else "0.0%"
            ax1.text(j, i, txt, ha="center", va="center", color=txt_col, fontsize=7.3, fontweight=weight)

    ood_mf = rep["unseen_multiframe_fusion"]["ood"]
    fam = rep["unseen_sim_ood"]["per_family_op_metrics"]

    labels = [
        "3-Fam.\n(K=1)",
        "3-Fam.\n(K=4)",
        "3-Fam.\n(K=8)",
        "3-Fam.\n(K=16)",
        "FMCW LPI\n(K=1)",
        "Costas LPI\n(K=1)",
        "Swept Bar.\n(K=1)",
    ]
    vals = [
        ood_mf["K1"]["op_auroc"] * 100.0,
        ood_mf["K4"]["op_auroc"] * 100.0,
        ood_mf["K8"]["op_auroc"] * 100.0,
        ood_mf["K16"]["op_auroc"] * 100.0,
        fam["unknown_fmcw_jammer_lpi"]["ood_auroc"] * 100.0,
        fam["unknown_costas_hopped_radar"]["ood_auroc"] * 100.0,
        fam["unknown_barrage_swept_jammer"]["ood_auroc"] * 100.0,
    ]
    colors = ["#0072B2", "#009E73", "#009E73", "#009E73", "#56B4E9", "#E69F00", "#CC79A7"]

    bars = ax2.bar(range(len(labels)), vals, color=colors, width=0.60, edgecolor="#1e293b", linewidth=0.7)
    ax2.axhline(90.0, color="#dc2626", linestyle="--", linewidth=1.2, label="90% Target Threshold")
    ax2.set_xticks(range(len(labels)))
    ax2.set_xticklabels(labels, fontsize=7.3)
    ax2.set_ylabel("Operational OOD AUROC (%)")
    ax2.set_ylim(50, 108)
    ax2.set_title("(b) Open-Set OOD AUROC (1,680 Bursts & Per-Family)", fontsize=9.6, fontweight="bold")
    ax2.grid(True, axis="y")
    ax2.legend(loc="lower left", fontsize=7.6)

    for b, v in zip(bars, vals):
        ax2.text(b.get_x() + b.get_width() / 2.0, v + 1.2, f"{v:.2f}%", ha="center", va="bottom", fontsize=7.3, fontweight="bold")

    fig.tight_layout(pad=1.4)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def make_fig03_real_datasets(rep: Dict[str, Any], arch: Dict[str, Any], out_path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11.0, 7.8), dpi=300)
    (ax1, ax2), (ax3, ax4) = axes
    ext = arch["stage2_external_matched_benchmarks"]

    def _plot_matched(ax: plt.Axes, ds_key: str, title: str, xticks: List[int], op_xmax: float, baselines: List[Tuple[str, str, str]]) -> None:
        models = ext[ds_key]["models"]
        aegis = models["AegisWaveFormer"]
        sf = aegis["single_frame"]
        k4 = aegis["multiframe_K4"]
        k8 = aegis["multiframe_K8"]
        xs, ys = _sorted_snr(sf["snr_curve"])
        ax.plot(
            xs,
            ys,
            marker="o",
            markersize=3.6,
            linewidth=2.1,
            color="#0072B2",
            label=f"Aegis K=1 (All={sf['overall_accuracy']*100:.2f}%, Op={sf['op_accuracy']*100:.2f}%)",
        )
        for bname, col, ls in baselines:
            bm = models[bname]["single_frame"]
            bx, by = _sorted_snr(bm["snr_curve"])
            ax.plot(
                bx,
                by,
                linestyle=ls,
                linewidth=1.5,
                color=col,
                alpha=0.9,
                label=f"{bname} K=1 (All={bm['overall_accuracy']*100:.2f}%, Op={bm['op_accuracy']*100:.2f}%)",
            )
        ax.hlines(
            k4["op_accuracy"] * 100.0,
            xmin=0.0,
            xmax=op_xmax,
            colors="#009E73",
            linestyles="--",
            linewidth=1.7,
            label=f"Aegis K=4 (SNR>=0): {k4['op_accuracy']*100:.2f}% (All={k4['overall_accuracy']*100:.2f}%)",
        )
        ax.hlines(
            k8["op_accuracy"] * 100.0,
            xmin=0.0,
            xmax=op_xmax,
            colors="#D55E00",
            linestyles="-.",
            linewidth=1.8,
            label=f"Aegis K=8 (SNR>=0): {k8['op_accuracy']*100:.2f}% (All={k8['overall_accuracy']*100:.2f}%)",
        )
        ax.set_title(title, fontsize=9.4, fontweight="bold")
        ax.set_xlabel("SNR (dB)")
        ax.set_ylabel("Classification Accuracy (%)")
        ax.set_xticks(xticks)
        ax.set_ylim(0, 108)
        ax.grid(True)
        ax.legend(loc="lower right", fontsize=6.6)

    _plot_matched(
        ax1,
        "RadioML_2016_10a_220k",
        "(a) RadioML 2016.10a (110k Test, 11 Classes; 8x FFT)",
        [-20, -16, -12, -8, -4, 0, 4, 8, 12, 16],
        18.0,
        [("ResNet1D_SE", "#CC79A7", ":")],
    )
    _plot_matched(
        ax2,
        "RadChar_Pulsed_Radar",
        "(b) RadChar Pulsed Radar (10,005 Test, 5 Classes)",
        [-20, -15, -10, -5, 0, 5, 10, 15, 20],
        20.0,
        [("ResNet1D_SE", "#CC79A7", ":"), ("MCLDNN", "#64748b", "--")],
    )
    _plot_matched(
        ax3,
        "RadioML_2018_01a_20k_USRP",
        "(c) RadioML 2018.01a Real USRP OTA (9,944 Test, 24 Classes)",
        [-20, -15, -10, -5, 0, 5, 10, 15, 20, 25, 30],
        30.0,
        [("ResNet1D_SE", "#CC79A7", ":"), ("MCLDNN", "#64748b", "--")],
    )

    zs = rep["zero_shot_real_hardware"]
    ti = zs["ti_iwr1642_12k"]
    rc = zs["radchar_op_zero_shot"]
    ns = zs["usrp_ota_thermal_noise_neg_ctrl"]
    bc = zs["usrp_ota_benign_comms_neg_ctrl"]

    cohorts = ["TI IWR1642\n(12k Real)", "RadChar Op\n(10.3k Threat)", "USRP Noise\n(786 Neg Ctrl)", "USRP Comms\n(890 Neg Ctrl)"]
    benign_rates = [ti["benign_rate"] * 100.0, rc["benign_rate"] * 100.0, ns["benign_rate"] * 100.0, bc["benign_rate"] * 100.0]
    threat_rates = [ti["threat_flag_rate"] * 100.0, rc["threat_flag_rate"] * 100.0, ns["threat_flag_rate"] * 100.0, bc["threat_flag_rate"] * 100.0]
    ood_gated = [
        ti["ood_flag_rate_snr_aware"] * 100.0,
        rc["ood_flag_rate_snr_aware"] * 100.0,
        ns["ood_flag_rate_snr_aware"] * 100.0,
        bc["ood_flag_rate_snr_aware"] * 100.0,
    ]

    x = np.arange(len(cohorts))
    w = 0.26
    b1 = ax4.bar(x - w, benign_rates, width=w, color="#009E73", edgecolor="#1e293b", linewidth=0.6, label="Benign Class Rate (%)")
    b2 = ax4.bar(x, threat_rates, width=w, color="#0072B2", edgecolor="#1e293b", linewidth=0.6, label="Threat ID Flag Rate (%)")
    b3 = ax4.bar(x + w, ood_gated, width=w, color="#E69F00", edgecolor="#1e293b", linewidth=0.6, label="SNR-Gated OOD Flag (%)")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax4.text(bar.get_x() + bar.get_width() / 2.0, h + 1.5, f"{h:.1f}%", ha="center", va="bottom", fontsize=6.6, fontweight="bold")

    ax4.set_xticks(x)
    ax4.set_xticklabels(cohorts, fontsize=7.6)
    ax4.set_ylabel("Outcome Rate (%)")
    ax4.set_ylim(0, 132)
    ax4.set_yticks([0, 20, 40, 60, 80, 100])
    ax4.set_title("(d) Zero-Shot Threat & Real USRP Benign Controls", fontsize=9.4, fontweight="bold")
    ax4.grid(True, axis="y")
    ax4.legend(loc="upper center", fontsize=6.9, ncol=2)

    fig.tight_layout(pad=1.3)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def make_fig04_city_shield_onnx(rep: Dict[str, Any], out_path: Path) -> None:
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(11.5, 3.9), dpi=300)
    onnx_res = rep["onnx_worker_results"]
    mc = onnx_res["monte_carlo_city_shield"]
    mc_h = onnx_res["monte_carlo_harsh_esm_city_shield"]
    rt = onnx_res["runtime_bench"]
    specs = rep["model_specs"]

    rmses = np.array(mc["per_run_rmses"], dtype=np.float64)
    ax1.hist(rmses, bins=16, color="#56B4E9", edgecolor="#0f172a", linewidth=0.7, alpha=0.9)
    ax1.axvline(mc["median_rmse_m"], color="#009E73", linestyle="-", linewidth=2.0, label=f"Std Med = {mc['median_rmse_m']:.2f} m")
    ax1.axvline(mc["mean_rmse_m"], color="#E69F00", linestyle="--", linewidth=2.0, label=f"Std Mean = {mc['mean_rmse_m']:.2f} m")
    ax1.axvline(mc["p95_rmse_m"], color="#D55E00", linestyle=":", linewidth=2.0, label=f"Std P95 = {mc['p95_rmse_m']:.2f} m")
    ax1.set_title(f"(a) Non-Oracle 100-Run RMSE\n(25 Harsh-ESM: Med={mc_h['median_rmse_m']:.2f} m, Mean={mc_h['mean_rmse_m']:.2f} m)", fontsize=8.9, fontweight="bold")
    ax1.set_xlabel("Position RMSE (m)")
    ax1.set_ylabel("Sortie Count")
    ax1.grid(True)
    ax1.legend(loc="upper right", fontsize=7.2)

    kpi_labels = ["Std Track\nContinuity", "Harsh Track\nContinuity", "Std OOD\nQuarantine", "Harsh OOD\nQuarantine"]
    kpi_vals = [
        mc["mean_continuity"] * 100.0,
        mc_h["mean_continuity"] * 100.0,
        mc["ood_quarantine_track_recall"] * 100.0,
        mc_h["ood_quarantine_track_recall"] * 100.0,
    ]
    kpi_cols = ["#009E73", "#66c2a5", "#0072B2", "#56B4E9"]
    bars2 = ax2.bar(kpi_labels, kpi_vals, color=kpi_cols, width=0.55, edgecolor="#0f172a", linewidth=0.7)
    ax2.set_ylim(0, 118)
    ax2.set_ylabel("Rate (%)")
    ax2.set_title(
        f"(b) 3-Station Deghosted IMM-Kalman\n(DSI={mc['mean_dsi_suppression_db']:.1f} dB, TDOA={mc['mean_tdoa_error_m']:.2f} m, FA/run={mc['total_false_alarm_tracks']/mc['num_runs']:.2f})",
        fontsize=8.4,
        fontweight="bold",
    )
    ax2.tick_params(axis="x", labelsize=7.5)
    ax2.grid(True, axis="y")
    for b, v in zip(bars2, kpi_vals):
        ax2.text(b.get_x() + b.get_width() / 2.0, v + 2.0, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.6, fontweight="bold")

    lat_labels = ["FP32\nb=1 p50", "FP32\nb=1 p95", "INT8\nb=1 p50", "INT8\nb=1 p95"]
    lat_vals = [
        rt["onnx_fp32_cpu"]["b1_p50_ms"],
        rt["onnx_fp32_cpu"]["b1_p95_ms"],
        rt["onnx_int8_cpu"]["b1_p50_ms"],
        rt["onnx_int8_cpu"]["b1_p95_ms"],
    ]
    lat_cols = ["#0072B2", "#56B4E9", "#009E73", "#66c2a5"]
    bars3 = ax3.bar(lat_labels, lat_vals, color=lat_cols, width=0.55, edgecolor="#0f172a", linewidth=0.7)
    ax3.set_ylim(0, max(lat_vals) * 1.32)
    ax3.set_ylabel("CPU Latency (ms)")
    ax3.set_title(
        f"(c) i7-14700HX CPU ONNX Latency\n(FP32: {specs['onnx_fp32']['onnx_size_mb']:.2f} MB | INT8: {specs['onnx_int8']['int8_size_mb']:.2f} MB)",
        fontsize=8.6,
        fontweight="bold",
    )
    ax3.tick_params(axis="x", labelsize=7.8)
    ax3.grid(True, axis="y")
    for b, v in zip(bars3, lat_vals):
        ax3.text(b.get_x() + b.get_width() / 2.0, v + 0.08, f"{v:.2f} ms", ha="center", va="bottom", fontsize=7.6, fontweight="bold")

    fig.tight_layout(pad=1.2)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    rep = json.loads(MASSIVE_PATH.read_text(encoding="utf-8"))
    arch = json.loads(ARCHIVAL_PATH.read_text(encoding="utf-8"))
    make_fig01_snr_multiframe(rep, arch, FIG_DIR / "fig01_snr_multiframe.png")
    make_fig02_confusion_ood(rep, FIG_DIR / "fig02_confusion_ood.png")
    make_fig03_real_datasets(rep, arch, FIG_DIR / "fig03_real_datasets_zeroshot.png")
    make_fig04_city_shield_onnx(rep, FIG_DIR / "fig04_city_shield_onnx.png")
    print("Generated 4 standalone publication figures in:", FIG_DIR)


if __name__ == "__main__":
    main()
