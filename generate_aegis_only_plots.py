"""AegisWaveFormer v3.3 icin 5 adet bagimsiz sonuc grafigini ureten betik."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BASE_DIR = Path(__file__).resolve().parent
REPORT_PATH = BASE_DIR / "reports" / "v3_massive_unseen_report.json"
OUT_DIR = BASE_DIR / "plots_sadece_aegiswaveformer"

plt.rcParams.update(
    {
        "figure.facecolor": "#0f172a",
        "axes.facecolor": "#111827",
        "axes.edgecolor": "#334155",
        "axes.labelcolor": "#e2e8f0",
        "text.color": "#e2e8f0",
        "xtick.color": "#cbd5e1",
        "ytick.color": "#cbd5e1",
        "grid.color": "#1e293b",
        "legend.facecolor": "#0f172a",
        "legend.edgecolor": "#334155",
        "font.size": 9.8,
    }
)


def _sorted_snr_items(curve: Dict[str, float]) -> tuple[List[float], List[float]]:
    pairs = sorted((float(k.replace("dB", "")), float(v) * 100.0) for k, v in curve.items())
    return [p[0] for p in pairs], [p[1] for p in pairs]


def plot_01_snr_and_multiframe(rep: Dict[str, Any], out_path: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.2, 5.6), dpi=200)
    mf = rep["unseen_multiframe_fusion"]
    k_styles = [
        ("K1", "Tek Pencere (K=1)", "#38bdf8", "o", 2.2),
        ("K4", "Çoklu Çerçeve (K=4)", "#34d399", "s", 2.4),
        ("K8", "Çoklu Çerçeve (K=8)", "#fbbf24", "^", 2.5),
        ("K16", "Çoklu Çerçeve (K=16)", "#22d3ee", "D", 3.0),
    ]

    for k_key, lbl, col, mk, lw in k_styles:
        d = mf["standard"][k_key]
        xs, ys = _sorted_snr_items(d["snr_curve"])
        ax1.plot(
            xs,
            ys,
            marker=mk,
            color=col,
            linewidth=lw,
            markersize=5.5,
            label=f"{lbl} — Tüm={d['overall_accuracy']*100:.1f}% | Op={d['operational_snr0_accuracy']*100:.1f}%",
        )
    ax1.axhline(90.0, color="#f43f5e", linestyle="--", linewidth=1.3, alpha=0.85, label="%90 Hedef Çizgisi")
    ax1.axvspan(-15.5, -5.0, color="#ef4444", alpha=0.08)
    ax1.set_title("AegisWaveFormer — Görmediği Standart Test (84.000 Örnek)", fontsize=11.5, fontweight="bold")
    ax1.set_xlabel("SNR (dB)")
    ax1.set_ylabel("6-Sınıf Doğruluk (%)")
    ax1.set_xticks([-15, -10, -5, 0, 5, 10, 15])
    ax1.set_ylim(10, 104)
    ax1.grid(True, linestyle="--", alpha=0.45)
    ax1.legend(loc="lower right", fontsize=8.1)

    for k_key, lbl, col, mk, lw in k_styles:
        d = mf["harsh"][k_key]
        xs, ys = _sorted_snr_items(d["snr_curve"])
        ax2.plot(
            xs,
            ys,
            marker=mk,
            color=col,
            linewidth=lw,
            markersize=5.5,
            label=f"{lbl} — Tüm={d['overall_accuracy']*100:.1f}% | Op={d['operational_snr0_accuracy']*100:.1f}%",
        )
    ax2.axhline(90.0, color="#f43f5e", linestyle="--", linewidth=1.3, alpha=0.85, label="%90 Hedef Çizgisi")
    ax2.axvspan(-12.5, -2.0, color="#f59e0b", alpha=0.08)
    ax2.set_title("AegisWaveFormer — Sert NLOS + ADC Clip Ortamı (20.988 Örnek)", fontsize=11.2, fontweight="bold")
    ax2.set_xlabel("Off-Grid SNR (dB)")
    ax2.set_ylabel("6-Sınıf Doğruluk (%)")
    ax2.set_xticks([-12, -7, -2, 3, 8, 13])
    ax2.set_ylim(10, 104)
    ax2.grid(True, linestyle="--", alpha=0.45)
    ax2.legend(loc="lower right", fontsize=8.1)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_02_real_datasets(rep: Dict[str, Any], out_path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(14.2, 9.5), dpi=200)
    ax_rml16, ax_rwc, ax_amc18, ax_zs = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]
    real_ds = rep["real_datasets_native"]

    rml16 = real_ds["RadioML_2016_10a_220k"]
    xs, ys = _sorted_snr_items(rml16["single_frame"]["snr_curve"])
    ax_rml16.plot(xs, ys, marker="o", markersize=4.5, linewidth=2.6, color="#22d3ee",
                  label=f"Tek Pencere (K=1): Op={rml16['single_frame']['op_accuracy']*100:.2f}%")
    ax_rml16.axhline(rml16["multiframe_K4"]["op_accuracy"] * 100.0, color="#34d399", linestyle="--", linewidth=1.9,
                     label=f"K=4 Op Doğruluk: {rml16['multiframe_K4']['op_accuracy']*100:.2f}%")
    ax_rml16.axhline(rml16["multiframe_K8"]["op_accuracy"] * 100.0, color="#fbbf24", linestyle="-.", linewidth=1.9,
                     label=f"K=8 Op Doğruluk: {rml16['multiframe_K8']['op_accuracy']*100:.2f}%")
    ax_rml16.set_title(f"RadioML 2016.10a ({rml16['n_test']:,} Görmediği Test, 11 Sınıf)", fontweight="bold")
    ax_rml16.set_xlabel("SNR (dB)")
    ax_rml16.set_ylabel("Doğruluk (%)")
    ax_rml16.set_ylim(5, 104)
    ax_rml16.grid(True, linestyle="--", alpha=0.45)
    ax_rml16.legend(loc="lower right", fontsize=8.4)

    rwc = real_ds["RadChar_Pulsed_Radar"]
    xs2, ys2 = _sorted_snr_items(rwc["single_frame"]["snr_curve"])
    ax_rwc.plot(xs2, ys2, marker="o", markersize=3.5, linewidth=2.6, color="#a78bfa",
                label=f"Tek Pencere (K=1): Op={rwc['single_frame']['op_accuracy']*100:.2f}% | Tüm={rwc['single_frame']['overall_accuracy']*100:.2f}%")
    ax_rwc.axhline(rwc["multiframe_K8"]["op_accuracy"] * 100.0, color="#34d399", linestyle="--", linewidth=1.8,
                   label=f"K=8 Op={rwc['multiframe_K8']['op_accuracy']*100:.2f}% | Tüm={rwc['multiframe_K8']['overall_accuracy']*100:.2f}%")
    ax_rwc.set_title(f"RadChar Darbeli Radar ({rwc['n_test']:,} Görmediği Test, 5 Sınıf)", fontweight="bold")
    ax_rwc.set_xlabel("SNR (dB)")
    ax_rwc.set_ylabel("Doğruluk (%)")
    ax_rwc.set_ylim(15, 105)
    ax_rwc.grid(True, linestyle="--", alpha=0.45)
    ax_rwc.legend(loc="lower right", fontsize=8.4)

    amc18 = real_ds["RadioML_2018_01a_OTA_USRP"]
    xs3, ys3 = _sorted_snr_items(amc18["single_frame"]["snr_curve"])
    ax_amc18.plot(xs3, ys3, marker="o", markersize=4.0, linewidth=2.5, color="#38bdf8",
                  label=f"K=1 Op={amc18['single_frame']['op_accuracy']*100:.2f}%")
    ax_amc18.axhline(amc18["multiframe_K4"]["op_accuracy"] * 100.0, color="#34d399", linestyle="--", linewidth=1.8,
                     label=f"K=4 Op={amc18['multiframe_K4']['op_accuracy']*100:.2f}%")
    ax_amc18.axhline(amc18["multiframe_K8"]["op_accuracy"] * 100.0, color="#fbbf24", linestyle="-.", linewidth=1.8,
                     label=f"K=8 Op={amc18['multiframe_K8']['op_accuracy']*100:.2f}%")
    ax_amc18.set_title(f"Gerçek OTA USRP RadioML 2018.01a ({amc18['n_test']:,} Test, 24 Sınıf)", fontweight="bold")
    ax_amc18.set_xlabel("SNR (dB)")
    ax_amc18.set_ylabel("Doğruluk (%)")
    ax_amc18.set_ylim(0, 100)
    ax_amc18.grid(True, linestyle="--", alpha=0.45)
    ax_amc18.legend(loc="upper left", fontsize=8.4)

    zs = rep["zero_shot_real_hardware"]
    ti = zs["ti_iwr1642_12k"]
    rc_zs = zs["radchar_op_zero_shot"]
    cats = ["İyi Huylu (%)", "Tehdit Bayrağı (%)", "OOD (SNR-Gated)", "Birleşik Alarm (%)"]
    ti_vals = [
        ti.get("benign_rate", 0.0) * 100.0,
        ti["threat_flag_rate"] * 100.0,
        ti.get("ood_flag_rate_snr_aware", ti.get("ood_flag_rate", 0.0)) * 100.0,
        ti["combined_threat_or_ood_rate"] * 100.0,
    ]
    rc_vals = [
        rc_zs.get("benign_rate", 0.0) * 100.0,
        rc_zs["threat_flag_rate"] * 100.0,
        rc_zs.get("ood_flag_rate_snr_aware", rc_zs.get("ood_flag_rate", 0.0)) * 100.0,
        rc_zs["combined_threat_or_ood_rate"] * 100.0,
    ]
    x = np.arange(len(cats))
    w = 0.35
    b1 = ax_zs.bar(x - w / 2, ti_vals, width=w, color="#22d3ee", label=f"TI IWR1642 OTA Pasif Radar ({ti['n_samples']:,})")
    b2 = ax_zs.bar(x + w / 2, rc_vals, width=w, color="#f43f5e", label=f"RadChar Sıfır-Atış Op ({rc_zs['n_samples']:,})")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax_zs.text(bar.get_x() + bar.get_width() / 2.0, h + 1.5, f"{h:.2f}%", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    ax_zs.set_title("Sıfır Yeniden Eğitim (Zero-Shot) Gerçek Donanım Kontrolleri", fontweight="bold")
    ax_zs.set_xticks(x)
    ax_zs.set_xticklabels(cats, fontsize=8.4)
    ax_zs.set_ylabel("Oran (%)")
    ax_zs.set_ylim(0, 118)
    ax_zs.grid(True, axis="y", linestyle="--", alpha=0.45)
    ax_zs.legend(loc="upper center", fontsize=8.0)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_03_confusion_and_ood(rep: Dict[str, Any], out_path: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.6), dpi=200)

    cm = np.asarray(rep["combined_105k_confusion_matrix"], dtype=np.float64)
    cm_pct = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1.0) * 100.0
    im = ax1.imshow(cm_pct, cmap="viridis", vmin=0.0, vmax=100.0)
    labels = ["Ortam Gürültüsü", "5G/WiFi Clutter", "Ticari UAV OFDM", "FPV FHSS", "UAV SAR LFM", "Hava Pulse-Dop"]
    ax1.set_xticks(range(len(labels)))
    ax1.set_yticks(range(len(labels)))
    ax1.set_xticklabels(labels, rotation=28, ha="right", fontsize=8.3)
    ax1.set_yticklabels(labels, fontsize=8.3)
    for i in range(len(labels)):
        for j in range(len(labels)):
            v = cm_pct[i, j]
            ax1.text(j, i, f"{v:.1f}%", ha="center", va="center",
                     color="#0f172a" if v > 55 else "#f8fafc", fontsize=8.2,
                     fontweight="bold" if i == j else "normal")
    ax1.set_title("AegisWaveFormer Karışıklık Matrisi (104.988 Görmediği Örnek)", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Tahmin Edilen Sınıf")
    ax1.set_ylabel("Gerçek Sınıf")
    fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.04, label="Recall (%)")

    ood_mf = rep["unseen_multiframe_fusion"]["ood"]
    fam = rep["unseen_sim_ood"]["per_family_op_metrics"]
    bar_labels = [
        "3-Aile Ort.\n(K=1)",
        "3-Aile Ort.\n(K=4)",
        "3-Aile Ort.\n(K=8)",
        "3-Aile Ort.\n(K=16)",
        "FMCW\nJammer (K=1)",
        "Costas LPI\nRadar (K=1)",
        "Barrage\nJammer (K=1)",
    ]
    bar_vals = [
        ood_mf["K1"]["op_auroc"] * 100.0,
        ood_mf["K4"]["op_auroc"] * 100.0,
        ood_mf["K8"]["op_auroc"] * 100.0,
        ood_mf["K16"]["op_auroc"] * 100.0,
        fam["unknown_fmcw_jammer_lpi"]["ood_auroc"] * 100.0,
        fam["unknown_costas_hopped_radar"]["ood_auroc"] * 100.0,
        fam["unknown_barrage_swept_jammer"]["ood_auroc"] * 100.0,
    ]
    bar_cols = ["#38bdf8", "#34d399", "#fbbf24", "#22d3ee", "#f43f5e", "#a78bfa", "#fb923c"]
    x = np.arange(len(bar_labels))
    bars = ax2.bar(x, bar_vals, color=bar_cols, width=0.58)
    ax2.axhline(90.0, color="#e2e8f0", linestyle="--", linewidth=1.2, alpha=0.8, label="%90 Eşiği")
    for b in bars:
        h = b.get_height()
        ax2.text(b.get_x() + b.get_width() / 2.0, h + 1.0, f"{h:.2f}%", ha="center", va="bottom", fontsize=8.3, fontweight="bold")
    ax2.set_title("AegisWaveFormer Open-Set OOD AUROC (14.994 Bilinmeyen Tehdit)", fontsize=10.8, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(bar_labels, fontsize=8.0)
    ax2.set_ylabel("Operasyonel OOD AUROC (%)")
    ax2.set_ylim(0, 110)
    ax2.grid(True, axis="y", linestyle="--", alpha=0.45)
    ax2.legend(loc="lower right", fontsize=8.4)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_04_city_shield_and_onnx(rep: Dict[str, Any], out_path: Path) -> None:
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.5, 5.2), dpi=200)
    onnx_res = rep["onnx_worker_results"]
    mc = onnx_res["monte_carlo_city_shield"]

    rmses = np.asarray(mc["per_run_rmses"], dtype=np.float64)
    ax1.hist(rmses, bins=18, color="#22d3ee", alpha=0.80, edgecolor="#0f172a")
    ax1.axvline(mc["median_rmse_m"], color="#34d399", linestyle="-", linewidth=2.2, label=f"Medyan = {mc['median_rmse_m']:.2f} m")
    ax1.axvline(mc["mean_rmse_m"], color="#fbbf24", linestyle="--", linewidth=2.0, label=f"Ortalama = {mc['mean_rmse_m']:.2f} m")
    ax1.axvline(mc["p95_rmse_m"], color="#f43f5e", linestyle=":", linewidth=2.0, label=f"P95 = {mc['p95_rmse_m']:.2f} m")
    ax1.set_title("100 Koşulu 4x4 km Şehir Kalkanı EKF RMSE", fontsize=10.8, fontweight="bold")
    ax1.set_xlabel("Konum Hatası RMSE (m)")
    ax1.set_ylabel("Senaryo Sayısı")
    ax1.grid(True, linestyle="--", alpha=0.45)
    ax1.legend(fontsize=8.2)

    fa_free_lb_pct = max(0.0, 1.0 - mc["total_false_alarm_tracks"] / max(mc["num_runs"], 1)) * 100.0
    kpis = [
        ("İz Sürekliliği", mc["mean_continuity"] * 100.0, "#34d399"),
        ("OOD Jammer\nYakalama", mc["ood_quarantine_track_recall"] * 100.0, "#a78bfa"),
        (f"1 − FA/Koşu\n({mc['total_false_alarm_tracks']} FA / {mc['num_runs']} Koşu)", fa_free_lb_pct, "#22d3ee"),
    ]
    kx = np.arange(len(kpis))
    kb = ax2.bar(kx, [k[1] for k in kpis], color=[k[2] for k in kpis], width=0.52)
    for bar in kb:
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2.0, h + 1.5, f"{h:.1f}%", ha="center", va="bottom", fontsize=9.0, fontweight="bold")
    ax2.set_title(f"IMM-Kalman + ONNX Şehir Güvenilirliği\n(Stealth RMSE={mc['stealth_mean_rmse_m']:.1f}m, DSI={mc['mean_dsi_suppression_db']:.1f}dB)", fontsize=10.2, fontweight="bold")
    ax2.set_xticks(kx)
    ax2.set_xticklabels([k[0] for k in kpis], fontsize=8.4)
    ax2.set_ylabel("Başarım (%)")
    ax2.set_ylim(0, 115)
    ax2.grid(True, axis="y", linestyle="--", alpha=0.45)

    rb = onnx_res["runtime_bench"]
    fp32_std = onnx_res["fp32_unseen_standard"]
    int8_std = onnx_res["int8_unseen_standard"]
    labels = ["ONNX FP32\nBatch=1 p50", "ONNX FP32\nBatch=1 p95", "ONNX INT8\nBatch=1 p50", "ONNX INT8\nBatch=1 p95"]
    lats = [
        rb["onnx_fp32_cpu"]["b1_p50_ms"],
        rb["onnx_fp32_cpu"]["b1_p95_ms"],
        rb["onnx_int8_cpu"]["b1_p50_ms"],
        rb["onnx_int8_cpu"]["b1_p95_ms"],
    ]
    lcols = ["#22d3ee", "#0ea5e9", "#34d399", "#10b981"]
    lx = np.arange(len(labels))
    lb = ax3.bar(lx, lats, color=lcols, width=0.52)
    for bar in lb:
        h = bar.get_height()
        ax3.text(bar.get_x() + bar.get_width() / 2.0, h + 0.12, f"{h:.2f} ms", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax3.set_title(
        f"ONNX CPU Gecikme & Doğruluk\n(FP32 Op={fp32_std['op_accuracy']*100:.2f}%, INT8 Op={int8_std['op_accuracy']*100:.2f}%)",
        fontsize=10.2,
        fontweight="bold",
    )
    ax3.set_xticks(lx)
    ax3.set_xticklabels(labels, fontsize=8.0)
    ax3.set_ylabel("Gecikme (ms) — Düşük Daha İyi")
    ax3.set_ylim(0, max(lats) * 1.28)
    ax3.grid(True, axis="y", linestyle="--", alpha=0.45)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_05_executive_kpi_card(rep: Dict[str, Any], out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(14.0, 5.4), dpi=200)
    std = rep["unseen_sim_standard"]["single_frame_v3"]
    harsh = rep["unseen_sim_harsh"]["single_frame_v3"]
    conf_op = rep["unseen_sim_standard"]["conformal_operational"]
    mf_std16 = rep["unseen_multiframe_fusion"]["standard"]["K16"]
    mf_ood16 = rep["unseen_multiframe_fusion"]["ood"]["K16"]
    rml16 = rep["real_datasets_native"]["RadioML_2016_10a_220k"]
    rwc = rep["real_datasets_native"]["RadChar_Pulsed_Radar"]
    ti = rep["zero_shot_real_hardware"]["ti_iwr1642_12k"]
    rc_zs = rep["zero_shot_real_hardware"]["radchar_op_zero_shot"]
    mc = rep["onnx_worker_results"]["monte_carlo_city_shield"]

    metrics = [
        ("Standart Op.\n(>=0 dB, 84k)", std["operational_snr0_accuracy"] * 100.0, "#22d3ee"),
        ("Sert NLOS+Clip\nOp. (21k)", harsh["operational_snr0_accuracy"] * 100.0, "#38bdf8"),
        ("Conformal\nSeçici Op. " + f"(%{conf_op['selective_coverage']*100:.1f} Kaps.)", conf_op["selective_accuracy"] * 100.0, "#34d399"),
        ("Çoklu Çerçeve\nK=16 Genel (Std)", mf_std16["overall_accuracy"] * 100.0, "#fbbf24"),
        ("Open-Set OOD\nAUROC (K=16)", mf_ood16["op_auroc"] * 100.0, "#a78bfa"),
        ("RadioML 2016\nK=8 Op. (110k)", rml16["multiframe_K8"]["op_accuracy"] * 100.0, "#10b981"),
        ("RadChar Radar\nK=1 Op. (10k)", rwc["single_frame"]["op_accuracy"] * 100.0, "#c084fc"),
        ("RadChar Sıfır-Atış\nOp Yakalama", rc_zs["combined_threat_or_ood_rate"] * 100.0, "#f43f5e"),
        ("Şehir Kalkanı\nOOD Yakalama (50)", mc["ood_quarantine_track_recall"] * 100.0, "#fb923c"),
    ]
    x = np.arange(len(metrics))
    vals = [m[1] for m in metrics]
    cols = [m[2] for m in metrics]
    bars = ax.bar(x, vals, color=cols, width=0.60, edgecolor="#0f172a")
    ax.axhline(90.0, color="#e2e8f0", linestyle="--", linewidth=1.3, alpha=0.75, label="%90 Başarım Hedefi")
    for b in bars:
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2.0, h + 1.2, f"{h:.2f}%", ha="center", va="bottom", fontsize=8.6, fontweight="bold")

    ax.set_title(
        f"AegisWaveFormer (KALKAN-PASIF) — {rep['total_unseen_test_samples']:,} Görmediği Test Özet Karnesi | Op. Tehdit Kaçırma: %0.00 | Medyan RMSE: {mc['median_rmse_m']} m",
        fontsize=11.0,
        fontweight="bold",
        pad=12,
    )
    ax.set_xticks(x)
    ax.set_xticklabels([m[0] for m in metrics], fontsize=8.1)
    ax.set_ylabel("Başarım / Doğruluk (%)")
    ax.set_ylim(0, 114)
    ax.grid(True, axis="y", linestyle="--", alpha=0.45)
    ax.legend(loc="lower right", fontsize=8.8)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rep = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
    plot_01_snr_and_multiframe(rep, OUT_DIR / "01_aegis_snr_ve_coklu_cerceve.png")
    plot_02_real_datasets(rep, OUT_DIR / "02_aegis_gercek_veriler_performans.png")
    plot_03_confusion_and_ood(rep, OUT_DIR / "03_aegis_karisiklik_matrisi_ve_ood.png")
    plot_04_city_shield_and_onnx(rep, OUT_DIR / "04_aegis_sehir_kalkani_100_montecarlo.png")
    plot_05_executive_kpi_card(rep, OUT_DIR / "05_aegis_ozet_karne.png")
    print(f"Generated 5 standalone AegisWaveFormer charts in: {OUT_DIR}")


if __name__ == "__main__":
    main()
