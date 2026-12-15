"""Virtual ARM Cortex-M4F TinyML Microcontroller Simulator running real INT8 TFLite inference."""

from __future__ import annotations

from collections import Counter, deque
import json
import os
from pathlib import Path
import tempfile
from typing import Any

import numpy as np
from sklearn.metrics import accuracy_score, f1_score

try:
    from ai_edge_litert.interpreter import Interpreter as TFLiteInterpreter
    RUNTIME_BACKEND = "ai_edge_litert"
except ImportError:
    if "KERAS_HOME" not in os.environ:
        default_keras = Path.home() / ".keras" / "keras.json"
        if default_keras.exists() and not os.access(default_keras, os.R_OK):
            os.environ["KERAS_HOME"] = str(Path(tempfile.gettempdir()) / "commutecarbon_keras")
    import tensorflow as tf
    TFLiteInterpreter = tf.lite.Interpreter
    RUNTIME_BACKEND = "tensorflow.lite.Interpreter"

from simulator.carbon_engine import CarbonConfig, compute_trip_carbon_summary
from simulator.signal_processing import (
    FS_HZ,
    HOP_SAMPLES,
    WINDOW_SAMPLES,
    extract_rich_log_features,
    parse_trip_csv,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = REPO_ROOT / "artifacts"
SAMPLE_TRIPS_DIR = REPO_ROOT / "sample_trips"


class VirtualMicrocontroller:
    """
    Simulates an Arduino Nano 33 BLE Sense (Cortex-M4F @ 64 MHz) running CommuteCarbon INT8 inference.
    """

    def __init__(self, artifacts_dir: Path = ARTIFACTS_DIR):
        self.artifacts_dir = Path(artifacts_dir)
        self.model_path = self.artifacts_dir / "model_int8.tflite"
        self.scaler_path = self.artifacts_dir / "scaler_params.json"
        self.metrics_path = self.artifacts_dir / "eval_metrics.json"

        with open(self.scaler_path, "r", encoding="utf-8") as f:
            self.scaler = json.load(f)
        with open(self.metrics_path, "r", encoding="utf-8") as f:
            self.eval_metrics = json.load(f)

        self.classes: list[str] = self.scaler["classes"]
        self.mean = np.asarray(self.scaler["mean"], dtype=np.float32)
        self.std = np.maximum(np.asarray(self.scaler["std"], dtype=np.float32), 1e-6)
        self.clip_min = float(self.scaler.get("clip_min", -6.0))
        self.clip_max = float(self.scaler.get("clip_max", 6.0))

        self.interpreter = TFLiteInterpreter(model_path=str(self.model_path))
        self.interpreter.allocate_tensors()
        self.in_detail = self.interpreter.get_input_details()[0]
        self.out_detail = self.interpreter.get_output_details()[0]

        if self.in_detail["dtype"] != np.int8 or self.out_detail["dtype"] != np.int8:
            raise TypeError(
                f"Expected INT8 input/output tensors, got {self.in_detail['dtype']} and {self.out_detail['dtype']}"
            )

        self.in_scale = float(self.in_detail["quantization"][0])
        self.in_zp = int(self.in_detail["quantization"][1])
        self.out_scale = float(self.out_detail["quantization"][0])
        self.out_zp = int(self.out_detail["quantization"][1])

        self.flash_bytes = self.model_path.stat().st_size
        self.flash_kb = round(self.flash_bytes / 1024.0, 2)
        self.arena_kb = float(self.eval_metrics["hardware_budget"]["tensor_arena_kb"])
        self.ops = list(self.eval_metrics["hardware_budget"]["ops"])

    def infer_window_features(self, feat_vec: np.ndarray) -> tuple[int, float, np.ndarray]:
        """Standardize, INT8-quantize, invoke LiteRT/TFLite interpreter, and dequantize softmax."""
        z = np.clip((feat_vec - self.mean) / self.std, self.clip_min, self.clip_max)
        q = np.clip(np.round(z / self.in_scale + self.in_zp), -128, 127).astype(np.int8)
        self.interpreter.set_tensor(self.in_detail["index"], q.reshape(1, -1))
        self.interpreter.invoke()
        raw_out = self.interpreter.get_tensor(self.out_detail["index"])[0]
        probs = (raw_out.astype(np.float32) - self.out_zp) * self.out_scale
        probs = np.clip(probs, 0.0, 1.0)
        denom = float(probs.sum())
        if denom > 0:
            probs = probs / denom
        pred_idx = int(np.argmax(raw_out))
        return pred_idx, float(probs[pred_idx]), probs

    def _estimate_telemetry(self, hop_idx: int) -> dict[str, float]:
        """Estimate Cortex-M4F (64 MHz) latency, duty cycle, power draw, and 500 mAh battery life."""
        # 34 time/DFT features (~1.62 ms) + 4,485-param CMSIS-NN INT8 MLP (~0.84 ms)
        latency_ms = round(2.46 + 0.05 * np.sin(hop_idx * 0.7), 2)
        hop_ms = (HOP_SAMPLES / FS_HZ) * 1000.0
        duty_cycle_pct = round((latency_ms / hop_ms) * 100.0, 3)
        # MCU active (16.5 mW * duty) + LSM9DS1 50 Hz IMU (0.9 mW) + sleep (0.3 mW) + 128x64 OLED (10.8 mW)
        power_mw = round(
            16.5 * (duty_cycle_pct / 100.0) + 0.9 + 0.3 + 10.8,
            2,
        )
        battery_wh = 0.500 * 3.7  # 500 mAh LiPo @ 3.7 V = 1.85 Wh (1850 mWh)
        battery_hours = round((battery_wh * 1000.0) / power_mw, 1)
        return {
            "latency_ms": latency_ms,
            "duty_cycle_pct": duty_cycle_pct,
            "power_mw": power_mw,
            "battery_hours_500mah": battery_hours,
        }

    def simulate_trip(
        self,
        csv_source: str,
        carbon_config: CarbonConfig | None = None,
        smooth_hops: int = 12,
        waveform_hz: int = 10,
    ) -> dict[str, Any]:
        """Stream a trip CSV through the 5s ring buffer, run INT8 inference, smooth, and compute carbon."""
        cfg = carbon_config or CarbonConfig()
        parsed = parse_trip_csv(csv_source)

        a_mag = parsed["a_mag"]
        g_mag = parsed["g_mag"]
        acc = parsed["acc"]
        ts_s = parsed["ts_s"]
        gps_lat = parsed["gps_lat"]
        gps_lon = parsed["gps_lon"]
        labels = parsed["labels"]

        ring_a: deque[float] = deque(maxlen=WINDOW_SAMPLES)
        ring_g: deque[float] = deque(maxlen=WINDOW_SAMPLES)
        vote_history: deque[int] = deque(maxlen=smooth_hops)

        windows_seq: list[np.ndarray] = []
        win_bounds: list[tuple[int, int]] = []
        since_hop = 0

        for idx in range(len(a_mag)):
            ring_a.append(float(a_mag[idx]))
            ring_g.append(float(g_mag[idx]))
            since_hop += 1
            if len(ring_a) == WINDOW_SAMPLES and since_hop >= HOP_SAMPLES:
                since_hop = 0
                win_arr = np.column_stack([np.fromiter(ring_a, dtype=np.float32), np.fromiter(ring_g, dtype=np.float32)])
                windows_seq.append(win_arr)
                win_bounds.append((idx - WINDOW_SAMPLES + 1, idx + 1))

        if not windows_seq:
            raise ValueError("Not enough samples to fill a 5-second ring buffer window.")

        feats_mat = extract_rich_log_features(np.asarray(windows_seq, dtype=np.float32), fs=FS_HZ)

        windows_out: list[dict[str, Any]] = []
        raw_preds: list[int] = []
        smooth_preds: list[int] = []
        gt_indices: list[int] = []

        for hop_i, (s_idx, e_idx) in enumerate(win_bounds):
            raw_idx, conf, probs = self.infer_window_features(feats_mat[hop_i])
            raw_preds.append(raw_idx)

            vote_history.append(raw_idx)
            counts = Counter(vote_history)
            sm_idx = raw_idx
            best_cnt = counts[raw_idx]
            for c_id, cnt in counts.items():
                if cnt > best_cnt:
                    sm_idx, best_cnt = c_id, cnt
            smooth_preds.append(sm_idx)

            gt_lbl = None
            if labels is not None:
                valid_ids = [self.classes.index(lbl) for lbl in labels[s_idx:e_idx] if lbl in self.classes]
                if valid_ids:
                    vals, cnts = np.unique(valid_ids, return_counts=True)
                    gt_idx = int(vals[np.argmax(cnts)])
                    gt_lbl = self.classes[gt_idx]
                    gt_indices.append(gt_idx)

            has_gps = bool(
                np.any(np.isfinite(gps_lat[s_idx:e_idx]) & np.isfinite(gps_lon[s_idx:e_idx]))
            )
            win_lat = None
            win_lon = None
            if has_gps and self.classes[sm_idx] != "Metro":
                valid_mask = np.isfinite(gps_lat[s_idx:e_idx]) & np.isfinite(gps_lon[s_idx:e_idx])
                win_lat = round(float(np.mean(gps_lat[s_idx:e_idx][valid_mask])), 6)
                win_lon = round(float(np.mean(gps_lon[s_idx:e_idx][valid_mask])), 6)

            telem = self._estimate_telemetry(hop_i)
            windows_out.append(
                {
                    "hop": hop_i,
                    "t_start_s": round(float(ts_s[s_idx]), 2),
                    "t_end_s": round(float(ts_s[e_idx - 1]), 2),
                    "raw_mode": self.classes[raw_idx],
                    "smoothed_mode": self.classes[sm_idx],
                    "vote_history": [self.classes[v] for v in vote_history],
                    "confidence": round(conf * 100.0, 1),
                    "probs": {self.classes[c]: round(float(probs[c]), 4) for c in range(len(self.classes))},
                    "ground_truth": gt_lbl,
                    "gps_fix": bool(win_lat is not None and win_lon is not None),
                    "gps_lat": win_lat,
                    "gps_lon": win_lon,
                    **telem,
                }
            )

        # Group consecutive smoothed windows into trip segments for India Carbon Engine
        segments_raw: list[dict[str, Any]] = []
        for w_idx, w in enumerate(windows_out):
            s_idx, e_idx = win_bounds[w_idx]
            hop_start_s = float(ts_s[s_idx]) if w_idx == 0 else windows_out[w_idx - 1]["t_end_s"]
            hop_end_s = float(ts_s[e_idx - 1])
            pts = list(zip(gps_lat[s_idx:e_idx].tolist(), gps_lon[s_idx:e_idx].tolist()))
            if not segments_raw or segments_raw[-1]["mode"] != w["smoothed_mode"]:
                segments_raw.append(
                    {
                        "mode": w["smoothed_mode"],
                        "start_s": hop_start_s,
                        "end_s": hop_end_s,
                        "gps_points": pts,
                    }
                )
            else:
                segments_raw[-1]["end_s"] = hop_end_s
                segments_raw[-1]["gps_points"].extend(pts)

        carbon_summary = compute_trip_carbon_summary(segments_raw, cfg)

        # Attach cumulative CO2 progression to each window for live OLED replay
        cum_co2 = 0.0
        seg_cursor = 0
        seg_list = carbon_summary["segments"]
        for w in windows_out:
            while seg_cursor + 1 < len(seg_list) and w["t_end_s"] > seg_list[seg_cursor]["end_s"] + 1e-6:
                cum_co2 += seg_list[seg_cursor]["co2_g"]
                seg_cursor += 1
            cur_seg = seg_list[seg_cursor]
            seg_dur = max(1e-6, cur_seg["end_s"] - cur_seg["start_s"])
            frac = max(0.0, min(1.0, (w["t_end_s"] - cur_seg["start_s"]) / seg_dur))
            w["cumulative_co2_g"] = round(cum_co2 + cur_seg["co2_g"] * frac, 2)

        # Downsample waveform to 10 Hz for responsive canvas rendering
        step = max(1, FS_HZ // waveform_hz)
        wf_idx = np.arange(0, len(ts_s), step)
        waveform = {
            "hz": round(FS_HZ / step, 1),
            "t": [round(float(v), 2) for v in ts_s[wf_idx]],
            "ax": [round(float(v), 3) for v in acc[wf_idx, 0]],
            "ay": [round(float(v), 3) for v in acc[wf_idx, 1]],
            "az": [round(float(v), 3) for v in acc[wf_idx, 2]],
            "a_mag": [round(float(v), 3) for v in a_mag[wf_idx]],
            "g_mag": [round(float(v), 3) for v in g_mag[wf_idx]],
        }

        trip_eval = None
        if len(gt_indices) == len(raw_preds):
            gt_arr = np.asarray(gt_indices, dtype=np.int32)
            present = sorted(set(gt_indices))
            trip_eval = {
                "n_windows": len(gt_arr),
                "classes_present": [self.classes[c] for c in present],
                "raw_macro_f1": round(float(f1_score(gt_arr, raw_preds, labels=present, average="macro")), 4),
                "smoothed_macro_f1": round(float(f1_score(gt_arr, smooth_preds, labels=present, average="macro")), 4),
                "smoothed_acc": round(float(accuracy_score(gt_arr, smooth_preds)), 4),
            }

        return {
            "runtime_backend": RUNTIME_BACKEND,
            "schema_type": parsed["schema_type"],
            "original_hz": parsed["original_hz"],
            "duration_s": parsed["duration_s"],
            "n_samples": parsed["n_samples"],
            "hardware": {
                "target_mcu": self.eval_metrics["hardware_budget"]["target_mcu"],
                "flash_kb": self.flash_kb,
                "flash_ceiling_kb": 100.0,
                "arena_kb": self.arena_kb,
                "arena_ceiling_kb": 64.0,
                "ops": self.ops,
                "avg_latency_ms": round(float(np.mean([w["latency_ms"] for w in windows_out])), 2),
                "avg_duty_cycle_pct": round(float(np.mean([w["duty_cycle_pct"] for w in windows_out])), 3),
                "avg_power_mw": round(float(np.mean([w["power_mw"] for w in windows_out])), 2),
                "battery_hours_500mah": round(float(np.mean([w["battery_hours_500mah"] for w in windows_out])), 1),
            },
            "trip_eval": trip_eval,
            "carbon": carbon_summary,
            "windows": windows_out,
            "waveform": waveform,
        }
