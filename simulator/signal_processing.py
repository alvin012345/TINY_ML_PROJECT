"""Shared orientation-invariant signal processing & Phyphox CSV input adapter."""

from __future__ import annotations

import io
import math
from typing import Any

import numpy as np
import pandas as pd

FS_HZ = 50
WINDOW_SAMPLES = 250  # 5.0 s @ 50 Hz
HOP_SAMPLES = 125     # 2.5 s (50% overlap)
GRAVITY_MPS2 = 9.80665


def _find_col(cols: list[str], candidates: list[str]) -> str | None:
    """Case-insensitive substring/exact column matcher."""
    lower_map = {c.strip().lower(): c for c in cols}
    for cand in candidates:
        if cand in lower_map:
            return lower_map[cand]
    for cand in candidates:
        for lc, orig in lower_map.items():
            if cand in lc:
                return orig
    return None


def parse_trip_csv(csv_source: str | io.StringIO) -> dict[str, Any]:
    """
    Parse a held-out public trip CSV or a standard Phyphox CSV export into uniform 50 Hz arrays.

    Supports:
    - CommuteCarbon / SHL trip schema: `timestamp_s, ax, ay, az, gx, gy, gz, [gps_lat, gps_lon, label]`
    - Phyphox Acceleration with g: `Time (s), Acceleration x/y/z (m/s^2), Gyroscope x/y/z (rad/s)`
    - Phyphox Acceleration without g: `Time (s), Linear Acceleration x/y/z (m/s^2), Gyroscope x/y/z (rad/s)`
    """
    if isinstance(csv_source, str) and ("\n" in csv_source or "\r" in csv_source):
        df = pd.read_csv(io.StringIO(csv_source))
    else:
        df = pd.read_csv(csv_source)

    cols = list(df.columns)
    t_col = _find_col(cols, ["timestamp_s", "time (s)", "time t (s)", "time", "timestamp"])
    if t_col is None:
        raise ValueError(f"Could not find a timestamp column in CSV headers: {cols}")

    is_phyphox_linacc = False
    ax_col = _find_col(cols, ["ax", "linear acceleration x", "acceleration x"])
    ay_col = _find_col(cols, ["ay", "linear acceleration y", "acceleration y"])
    az_col = _find_col(cols, ["az", "linear acceleration z", "acceleration z"])
    if ax_col is None or ay_col is None or az_col is None:
        raise ValueError(f"Missing 3-axis accelerometer columns in CSV headers: {cols}")

    if "linear acceleration" in ax_col.lower() or "without g" in ax_col.lower():
        is_phyphox_linacc = True

    gx_col = _find_col(cols, ["gx", "gyroscope x"])
    gy_col = _find_col(cols, ["gy", "gyroscope y"])
    gz_col = _find_col(cols, ["gz", "gyroscope z"])

    ts_raw = pd.to_numeric(df[t_col], errors="coerce").to_numpy(dtype=np.float64)
    acc_raw = df[[ax_col, ay_col, az_col]].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float32)

    if gx_col and gy_col and gz_col:
        gyr_raw = df[[gx_col, gy_col, gz_col]].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float32)
    else:
        gyr_raw = np.zeros_like(acc_raw, dtype=np.float32)

    valid_mask = np.isfinite(ts_raw) & np.all(np.isfinite(acc_raw), axis=1) & np.all(np.isfinite(gyr_raw), axis=1)
    ts_raw = ts_raw[valid_mask]
    acc_raw = acc_raw[valid_mask]
    gyr_raw = gyr_raw[valid_mask]

    if len(ts_raw) < WINDOW_SAMPLES:
        raise ValueError(f"Trip must contain at least {WINDOW_SAMPLES} valid samples (got {len(ts_raw)}).")

    # Normalize timestamps to relative seconds starting at 0.0
    if np.median(np.diff(ts_raw)) > 5.0:  # heuristic if milliseconds were supplied
        ts_raw = ts_raw / 1000.0
    ts_rel = ts_raw - ts_raw[0]
    median_dt = float(np.median(np.diff(ts_rel)))
    orig_hz = (1.0 / median_dt) if median_dt > 0 else float(FS_HZ)

    # Detect Acceleration without g even if generic header names were used
    raw_a_mag_med = float(np.median(np.linalg.norm(acc_raw, axis=1)))
    if not is_phyphox_linacc and raw_a_mag_med < 4.5:
        is_phyphox_linacc = True

    if is_phyphox_linacc:
        # Reconstruct gravity-referenced vector for consistent magnitude variance with trained ACC model
        acc_raw = acc_raw.copy()
        acc_raw[:, 2] += GRAVITY_MPS2

    lat_col = _find_col(cols, ["gps_lat", "latitude", "lat"])
    lon_col = _find_col(cols, ["gps_lon", "longitude", "lon"])
    lbl_col = _find_col(cols, ["label", "mode", "activity"])

    gps_lat_raw = (
        pd.to_numeric(df[lat_col], errors="coerce").to_numpy(dtype=np.float64)[valid_mask]
        if lat_col else np.full(len(ts_rel), np.nan, dtype=np.float64)
    )
    gps_lon_raw = (
        pd.to_numeric(df[lon_col], errors="coerce").to_numpy(dtype=np.float64)[valid_mask]
        if lon_col else np.full(len(ts_rel), np.nan, dtype=np.float64)
    )
    labels_raw = (
        df[lbl_col].astype(str).to_numpy()[valid_mask]
        if lbl_col else None
    )

    # Resample to uniform 50 Hz if input sample rate differs materially from 50 Hz
    if abs(orig_hz - FS_HZ) > 1.5 or np.max(np.diff(ts_rel)) > (1.5 / FS_HZ):
        duration_s = float(ts_rel[-1])
        ts_uni = np.arange(0.0, duration_s + 1e-6, 1.0 / FS_HZ, dtype=np.float64)
        acc_uni = np.column_stack([np.interp(ts_uni, ts_rel, acc_raw[:, k]) for k in range(3)]).astype(np.float32)
        gyr_uni = np.column_stack([np.interp(ts_uni, ts_rel, gyr_raw[:, k]) for k in range(3)]).astype(np.float32)
        idx_nn = np.clip(np.searchsorted(ts_rel, ts_uni), 0, len(ts_rel) - 1)
        gps_lat = gps_lat_raw[idx_nn]
        gps_lon = gps_lon_raw[idx_nn]
        labels = labels_raw[idx_nn] if labels_raw is not None else None
    else:
        ts_uni = ts_rel
        acc_uni = acc_raw
        gyr_uni = gyr_raw
        gps_lat = gps_lat_raw
        gps_lon = gps_lon_raw
        labels = labels_raw

    schema_type = (
        "phyphox_linear_acc" if is_phyphox_linacc
        else ("phyphox_acc" if any("acceleration" in c.lower() for c in cols) else "commutecarbon_shl")
    )

    return {
        "ts_s": ts_uni,
        "acc": acc_uni,
        "gyro": gyr_uni,
        "a_mag": np.linalg.norm(acc_uni, axis=1).astype(np.float32),
        "g_mag": np.linalg.norm(gyr_uni, axis=1).astype(np.float32),
        "gps_lat": gps_lat,
        "gps_lon": gps_lon,
        "labels": labels,
        "schema_type": schema_type,
        "original_hz": round(orig_hz, 2),
        "fs_hz": FS_HZ,
        "duration_s": round(float(ts_uni[-1]), 2),
        "n_samples": int(len(ts_uni)),
    }


def extract_rich_log_features(seq: np.ndarray, fs: int = FS_HZ) -> np.ndarray:
    """
    Extract exact 34 orientation-invariant time + multi-band FFT features from (M, 250, 2) windows.
    Matches the Colab training pipeline bit-for-bit.
    """
    if len(seq) == 0:
        return np.empty((0, 34), dtype=np.float32)
    feats = []
    for ch in range(2):
        W = seq[:, :, ch].astype(np.float64)
        n = W.shape[1]
        Wc = W - W.mean(axis=1, keepdims=True)
        std = np.log1p(Wc.std(axis=1))
        q75, q25, p90, p10 = np.percentile(Wc, [75.0, 25.0, 90.0, 10.0], axis=1)
        iqr = np.log1p(q75 - q25)
        p90_p10 = np.log1p(p90 - p10)
        max_abs = np.log1p(np.max(np.abs(Wc), axis=1))

        jerk = np.diff(W, axis=1) * fs
        abs_j = np.abs(jerk)
        j_mean = np.log1p(abs_j.mean(axis=1))
        j_std = np.log1p(abs_j.std(axis=1))
        j_rms = np.log1p(np.sqrt((jerk * jerk).mean(axis=1)))

        signs = Wc >= 0.0
        zcr = (signs[:, 1:] != signs[:, :-1]).sum(axis=1) / max(1, n - 1)

        spec = np.fft.rfft(Wc, axis=1)[:, 1:]
        power = spec.real ** 2 + spec.imag ** 2
        freqs = np.fft.rfftfreq(n, d=1.0 / fs)[1:]
        tot = power.sum(axis=1)
        safe_tot = np.where(tot > 1e-12, tot, 1.0)
        dom_f = np.where(tot > 1e-12, freqs[np.argmax(power, axis=1)], 0.0)
        spec_e = np.where(tot > 1e-12, np.log1p(tot / n), 0.0)
        p = power / safe_tot[:, None]
        spec_ent = np.where(
            tot > 1e-12,
            -(p * np.log2(p + 1e-12)).sum(axis=1) / math.log2(power.shape[1]),
            0.0,
        )

        b0 = np.log1p(power[:, (freqs >= 0.2) & (freqs < 0.8)].sum(axis=1) / n)
        b1 = np.log1p(power[:, (freqs >= 0.8) & (freqs < 3.0)].sum(axis=1) / n)
        b2 = np.log1p(power[:, (freqs >= 3.0) & (freqs < 8.0)].sum(axis=1) / n)
        b3 = np.log1p(power[:, (freqs >= 8.0) & (freqs < 16.0)].sum(axis=1) / n)
        b4 = np.log1p(power[:, (freqs >= 16.0) & (freqs <= 25.0)].sum(axis=1) / n)

        ch_feats = [
            std, iqr, p90_p10, max_abs, j_mean, j_std, j_rms,
            zcr, dom_f, spec_e, spec_ent, b0, b1, b2, b3, b4,
        ]
        if ch == 1:
            ch_feats = [np.log1p(W.mean(axis=1)), np.log1p(np.sqrt((W * W).mean(axis=1)))] + ch_feats
        feats.append(np.stack(ch_feats, axis=1).astype(np.float32))
    return np.concatenate(feats, axis=1)
