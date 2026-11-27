"""PyTorch modellerini ONNX FP32/INT8 formatina aktaran ve sayisal parite dogrulayan modul."""

from __future__ import annotations

import os
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import onnx
import torch
import torch.nn as nn

from passive_shield.config import IQ_LENGTH, SPEC_FREQ_BINS, SPEC_TIME_FRAMES
from passive_shield.simulation.signals import RFDatasetSplit, extract_rf_handcrafted_features


# This class wraps dual-input models to export both logits and embeddings to ONNX.
class _LogitsAndEmbeddingExportWrapper(nn.Module):

    def __init__(self, base_model: nn.Module) -> None:
        super().__init__()
        self.base_model = base_model
        self.input_type = getattr(base_model, "input_type", "dual")

    # This method returns both raw logits and penultimate embeddings for ONNX tracing.
    def forward(self, iq: torch.Tensor, spec: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        emb = self.base_model.extract_embedding(iq, spec)
        logits = self.base_model.head(emb)
        return logits, emb


def _make_dummy_inputs(
    model: nn.Module,
    batch_size: int = 1,
    device: torch.device = torch.device("cpu"),
    include_embedding: bool = False,
) -> Tuple[Any, List[str], Dict]:
    in_type = getattr(model, "input_type", "iq")
    iq = torch.randn(batch_size, 2, IQ_LENGTH, dtype=torch.float32, device=device)
    spec = torch.randn(batch_size, 2, SPEC_FREQ_BINS, SPEC_TIME_FRAMES, dtype=torch.float32, device=device)
    out_dyn = {"logits": {0: "batch"}}
    if include_embedding:
        out_dyn["embedding"] = {0: "batch"}
    if in_type == "iq":
        return (iq,), ["iq"], {"iq": {0: "batch"}, **out_dyn}
    if in_type == "spec":
        return (spec,), ["spec"], {"spec": {0: "batch"}, **out_dyn}
    if in_type == "dual":
        return (iq, spec), ["iq", "spec"], {"iq": {0: "batch"}, "spec": {0: "batch"}, **out_dyn}
    raise ValueError(f"Unsupported input_type: {in_type}")


# This function exports a PyTorch model to ONNX opset-17 and verifies numerical parity.
def export_model_to_onnx(
    model: nn.Module,
    onnx_path: Path,
    opset_version: int = 17,
    export_embedding: Optional[bool] = None,
    verify_parity: bool = True,
    parity_ref_npz: Optional[Path] = None,
) -> Dict[str, Any]:
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    model_cpu = model.to("cpu").eval()
    has_emb = hasattr(model_cpu, "extract_embedding") and hasattr(model_cpu, "head") and getattr(model_cpu, "input_type", "") == "dual"
    include_emb = has_emb if export_embedding is None else bool(export_embedding and has_emb)

    export_module: nn.Module = _LogitsAndEmbeddingExportWrapper(model_cpu).eval() if include_emb else model_cpu
    output_names = ["logits", "embedding"] if include_emb else ["logits"]
    dummy_args, input_names, dynamic_axes = _make_dummy_inputs(
        model_cpu, batch_size=2, device=torch.device("cpu"), include_embedding=include_emb
    )

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            torch.onnx.export(
                export_module,
                dummy_args,
                str(onnx_path),
                export_params=True,
                opset_version=opset_version,
                do_constant_folding=True,
                input_names=input_names,
                output_names=output_names,
                dynamic_axes=dynamic_axes,
                dynamo=False,
            )
        except TypeError:
            torch.onnx.export(
                export_module,
                dummy_args,
                str(onnx_path),
                export_params=True,
                opset_version=opset_version,
                do_constant_folding=True,
                input_names=input_names,
                output_names=output_names,
                dynamic_axes=dynamic_axes,
            )

    onnx_model = onnx.load(str(onnx_path))
    onnx.checker.check_model(onnx_model)

    ref_payload: Dict[str, np.ndarray] = {}
    for bs in (1, 8):
        test_args, names, _ = _make_dummy_inputs(model_cpu, batch_size=bs, device=torch.device("cpu"), include_embedding=include_emb)
        with torch.no_grad():
            pt_res = export_module(*test_args)
        for name, t in zip(names, test_args):
            ref_payload[f"b{bs}_in_{name}"] = t.numpy()
        if include_emb:
            ref_payload[f"b{bs}_out_logits"] = pt_res[0].numpy()
            ref_payload[f"b{bs}_out_embedding"] = pt_res[1].numpy()
        else:
            ref_payload[f"b{bs}_out_logits"] = pt_res.numpy()

    if parity_ref_npz is not None:
        parity_ref_npz.parent.mkdir(parents=True, exist_ok=True)
        np.savez(parity_ref_npz, **ref_payload)

    file_size_mb = os.path.getsize(onnx_path) / (1024.0 * 1024.0)
    info: Dict[str, Any] = {
        "onnx_path": str(onnx_path),
        "onnx_size_mb": round(file_size_mb, 3),
        "outputs": output_names,
    }

    if verify_parity:
        import onnxruntime as ort

        sess_opts = ort.SessionOptions()
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        sess = ort.InferenceSession(str(onnx_path), sess_options=sess_opts, providers=["CPUExecutionProvider"])

        max_diff = 0.0
        max_emb_diff = 0.0
        for bs in (1, 8):
            ort_feed = {name: ref_payload[f"b{bs}_in_{name}"] for name in input_names}
            ort_res = sess.run(output_names, ort_feed)
            max_diff = max(max_diff, float(np.max(np.abs(ref_payload[f"b{bs}_out_logits"] - ort_res[0]))))
            if include_emb:
                max_emb_diff = max(max_emb_diff, float(np.max(np.abs(ref_payload[f"b{bs}_out_embedding"] - ort_res[1]))))
        del sess

        info["parity_max_abs_diff"] = float(f"{max_diff:.3e}")
        info["parity_passed"] = bool(max_diff < 1e-3 and max_emb_diff < 1e-3)
        if include_emb:
            info["embedding_parity_max_abs_diff"] = float(f"{max_emb_diff:.3e}")

    return info


def _percentile_stats(latencies_ms: List[float]) -> Dict[str, float]:
    arr = np.asarray(latencies_ms, dtype=np.float64)
    return {
        "mean_ms": round(float(np.mean(arr)), 3),
        "p50_ms": round(float(np.percentile(arr, 50)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "p99_ms": round(float(np.percentile(arr, 99)), 3),
    }


def benchmark_pytorch_runtimes(
    model: nn.Module,
    warmup: int = 15,
    iters_b1: int = 120,
    iters_b32: int = 40,
    use_cuda: bool = True,
) -> Dict[str, Any]:
    results: Dict[str, Any] = {}

    model_cpu = model.to("cpu").eval()
    args_b1, _, _ = _make_dummy_inputs(model_cpu, batch_size=1, device=torch.device("cpu"))
    args_b32, _, _ = _make_dummy_inputs(model_cpu, batch_size=32, device=torch.device("cpu"))

    with torch.no_grad():
        for _ in range(warmup):
            _ = model_cpu(*args_b1)
        b1_times = []
        for _ in range(iters_b1):
            t0 = time.perf_counter()
            _ = model_cpu(*args_b1)
            b1_times.append((time.perf_counter() - t0) * 1000.0)

        for _ in range(5):
            _ = model_cpu(*args_b32)
        t0 = time.perf_counter()
        for _ in range(iters_b32):
            _ = model_cpu(*args_b32)
        dt_b32 = time.perf_counter() - t0
    results["pytorch_cpu"] = {
        **_percentile_stats(b1_times),
        "throughput_b32_sps": round((iters_b32 * 32) / max(dt_b32, 1e-6), 1),
    }

    if use_cuda and torch.cuda.is_available():
        device = torch.device("cuda")
        model_gpu = model.to(device).eval()
        g_b1, _, _ = _make_dummy_inputs(model_gpu, batch_size=1, device=device)
        g_b32, _, _ = _make_dummy_inputs(model_gpu, batch_size=32, device=device)
        torch.cuda.reset_peak_memory_stats(device)

        with torch.no_grad():
            for _ in range(warmup):
                _ = model_gpu(*g_b1)
            torch.cuda.synchronize()
            gpu_b1 = []
            for _ in range(iters_b1):
                t0 = time.perf_counter()
                _ = model_gpu(*g_b1)
                torch.cuda.synchronize()
                gpu_b1.append((time.perf_counter() - t0) * 1000.0)

            for _ in range(10):
                _ = model_gpu(*g_b32)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(iters_b32 * 2):
                _ = model_gpu(*g_b32)
            torch.cuda.synchronize()
            dt_gpu_b32 = time.perf_counter() - t0

        peak_vram_mb = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)
        results["pytorch_cuda"] = {
            **_percentile_stats(gpu_b1),
            "throughput_b32_sps": round((iters_b32 * 2 * 32) / max(dt_gpu_b32, 1e-6), 1),
            "peak_vram_mb": round(peak_vram_mb, 2),
        }
        model.to("cpu")
    return results


# This function benchmarks PyTorch CPU/CUDA latency against ONNX Runtime CPU throughput.
def benchmark_neural_runtimes(
    model: nn.Module,
    onnx_path: Path,
    warmup: int = 15,
    iters_b1: int = 120,
    iters_b32: int = 40,
    use_cuda: bool = True,
) -> Dict[str, Any]:
    import onnxruntime as ort

    results = benchmark_pytorch_runtimes(model, warmup=warmup, iters_b1=iters_b1, iters_b32=iters_b32, use_cuda=use_cuda)

    model_cpu = model.to("cpu").eval()
    args_b1, names, _ = _make_dummy_inputs(model_cpu, batch_size=1, device=torch.device("cpu"))
    args_b32, _, _ = _make_dummy_inputs(model_cpu, batch_size=32, device=torch.device("cpu"))

    sess_opts = ort.SessionOptions()
    sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess_opts.intra_op_num_threads = min(8, os.cpu_count() or 4)
    sess = ort.InferenceSession(str(onnx_path), sess_options=sess_opts, providers=["CPUExecutionProvider"])
    feed_b1 = {n: t.numpy() for n, t in zip(names, args_b1)}
    feed_b32 = {n: t.numpy() for n, t in zip(names, args_b32)}

    for _ in range(warmup):
        _ = sess.run(["logits"], feed_b1)
    ort_b1 = []
    for _ in range(iters_b1):
        t0 = time.perf_counter()
        _ = sess.run(["logits"], feed_b1)
        ort_b1.append((time.perf_counter() - t0) * 1000.0)

    for _ in range(5):
        _ = sess.run(["logits"], feed_b32)
    t0 = time.perf_counter()
    for _ in range(iters_b32):
        _ = sess.run(["logits"], feed_b32)
    dt_ort_b32 = time.perf_counter() - t0
    del sess
    results["onnx_cpu"] = {
        **_percentile_stats(ort_b1),
        "throughput_b32_sps": round((iters_b32 * 32) / max(dt_ort_b32, 1e-6), 1),
        "speedup_vs_pytorch_cpu_b1": round(results["pytorch_cpu"]["p50_ms"] / max(float(np.percentile(ort_b1, 50)), 1e-6), 2),
    }
    return results


# This function applies dynamic INT8 quantization to an FP32 ONNX graph and measures accuracy.
def quantize_onnx_dynamic_int8(
    fp32_onnx_path: Path,
    int8_onnx_path: Path,
    test_split: RFDatasetSplit,
    input_type: str = "dual",
    iters_b1: int = 100,
) -> Dict[str, Any]:
    try:
        import logging
        import shutil
        import tempfile
        from onnxruntime.quantization import QuantType, quantize_dynamic
    except Exception as exc:
        return {"available": False, "error": str(exc)}

    try:
        prev_level = logging.getLogger().level
        logging.getLogger().setLevel(logging.ERROR)
        try:
            with tempfile.TemporaryDirectory(prefix="pus_ort_") as tmp_dir:
                tmp_in = Path(tmp_dir) / "model_fp32.onnx"
                tmp_out = Path(tmp_dir) / "model_int8.onnx"
                shutil.copy2(fp32_onnx_path, tmp_in)
                quantize_dynamic(
                    model_input=str(tmp_in),
                    model_output=str(tmp_out),
                    weight_type=QuantType.QUInt8,
                    op_types_to_quantize=["MatMul", "Gemm"],
                )
                int8_onnx_path.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(tmp_out, int8_onnx_path)
        finally:
            logging.getLogger().setLevel(prev_level)
    except Exception as exc:
        return {"available": False, "error": str(exc)}

    import onnxruntime as ort

    sess_opts = ort.SessionOptions()
    sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess_int8 = ort.InferenceSession(str(int8_onnx_path), sess_options=sess_opts, providers=["CPUExecutionProvider"])

    preds = []
    bs = 128
    for i in range(0, len(test_split.labels), bs):
        if input_type == "dual":
            feed = {"iq": test_split.iq[i : i + bs], "spec": test_split.spec[i : i + bs]}
        elif input_type == "iq":
            feed = {"iq": test_split.iq[i : i + bs]}
        else:
            feed = {"spec": test_split.spec[i : i + bs]}
        logits = sess_int8.run(["logits"], feed)[0]
        preds.append(np.argmax(logits, axis=1))
    preds_all = np.concatenate(preds, axis=0)
    acc = float(np.mean(preds_all == test_split.labels))

    feed_b1 = (
        {"iq": test_split.iq[:1], "spec": test_split.spec[:1]}
        if input_type == "dual"
        else ({"iq": test_split.iq[:1]} if input_type == "iq" else {"spec": test_split.spec[:1]})
    )
    for _ in range(15):
        _ = sess_int8.run(["logits"], feed_b1)
    times = []
    for _ in range(iters_b1):
        t0 = time.perf_counter()
        _ = sess_int8.run(["logits"], feed_b1)
        times.append((time.perf_counter() - t0) * 1000.0)

    return {
        "available": True,
        "int8_onnx_path": str(int8_onnx_path),
        "int8_size_mb": round(os.path.getsize(int8_onnx_path) / (1024.0 * 1024.0), 3),
        "int8_accuracy": round(acc, 4),
        **_percentile_stats(times),
    }


def benchmark_svm_cpu(svm_model: Any, sample_iq: np.ndarray, sample_feats: np.ndarray, iters: int = 80) -> Dict[str, Any]:
    iq_c = sample_iq[0, 0] + 1j * sample_iq[0, 1]
    times = []
    for _ in range(iters):
        t0 = time.perf_counter()
        f = extract_rf_handcrafted_features(iq_c)[None, :]
        _ = svm_model.predict_proba(f)
        times.append((time.perf_counter() - t0) * 1000.0)

    t0 = time.perf_counter()
    for _ in range(25):
        _ = svm_model.predict_proba(sample_feats[:32])
    dt32 = time.perf_counter() - t0
    return {
        "sklearn_cpu_e2e": {
            **_percentile_stats(times),
            "throughput_b32_sps_model_only": round((25 * 32) / max(dt32, 1e-6), 1),
        }
    }
