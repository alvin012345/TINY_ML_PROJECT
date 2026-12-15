# CommuteCarbon — TinyML Pocket Carbon Tracker (UN SDG 11)

**CommuteCarbon** is an edge TinyML transport-mode recognition and India urban carbon-footprint estimation system deployed as a **Virtual Pocket Microcontroller Simulation**, aligning with **UN SDG 11** (*Target 11.2: Sustainable Public Transport* & *Target 11.6: Reducing Per-Capita Urban Environmental Impact*).

Using orientation-invariant smartphone/IMU motion features (`50 Hz`) and a **full-integer INT8 LiteRT Micro (`TFLite Micro`)** model, it classifies commutes offline into `Still`, `Walk`, `Bus`, `Metro`, and `Car_Auto`, accounts for underground Metro GPS blackouts (`34 km/h` speed fallback), and computes real-time **Auto-Rickshaw vs. Passenger Car** emissions and **Bus/Metro shift savings**.

---

## Key Highlights & Hardware Budgets

| Metric / Gate | Result | Hard Ceiling | Status |
| :--- | :---: | :---: | :---: |
| **Quantized Model Size (`model_int8.tflite`)** | **9.55 KB** (`9,776 B`) | `<= 100 KB` (`<= 50 KB` target) | **PASS** (`10.5x` under) |
| **Tensor Arena SRAM** | **6.60 KB** (`12 KB` static C++ arena) | `<= 64 KB` | **PASS** (`9.7x` under) |
| **FP32 -> INT8 Macro-F1 Drop** | **-0.38%** (`0.7538 -> 0.7576`) | `<= 2.5%` | **PASS** |
| **Continuous U3 Hips F1 (30s Smoothed)** | **0.8273** (`+6.97 pp` over raw 5s) | Zero-leakage unseen User 3 | **Verified** |
| **Simulated Cortex-M4F Telemetry** | **`~2.46 ms` latency • `12.0 mW` • `~154 h`** | 500 mAh 3.7V LiPo | **Verified** |

---

## Project Structure

- `notebooks/commutecarbon_train.ipynb` — Colab Tesla T4 training, zero-leakage User ID splits (`Users 1+2` -> `User 3`), XGBoost / DS-1D-CNN / Feature-MLP ablations, and full-integer INT8 export
- `artifacts/` — Exported `model_int8.tflite` (`9.55 KB`), `model_data.h`, `scaler_params.json`, and `eval_metrics.json`
- `firmware/` — Ready-to-compile Arduino/ESP32 C++ firmware sketch (`commutecarbon_mcu.ino`) + `model_data.h` (`MicroMutableOpResolver<2>` for `FULLY_CONNECTED` + `SOFTMAX`)
- `simulator/` — Virtual Cortex-M4F MCU runtime (`virtual_mcu.py`), orientation-invariant 34-feature extractor & Phyphox CSV adapter (`signal_processing.py`), India Carbon Engine (`carbon_engine.py`), and HTTP server (`server.py`)
- `web/` — Interactive **Tactile Pocket Field Instrument UI** with dual `Nano 33 BLE` / `ESP32` 2D PCB view, live `128x64` OLED canvas, IMU ring buffer scope, route/tunnel map, Phyphox drag-and-drop upload, and Benchmarks tab
- `sample_trips/` — Held-out unseen `User 3` multi-modal trips + Phyphox `Acceleration without g` sample CSV
- `tests/` — Automated verification script checking INT8 bounds, Colab-to-local F1 parity, Phyphox parsing, and carbon counterfactuals
- `docs/` — Technical summary (`REPORT_SUMMARY.md`) and 5-slide project presentation (`CommuteCarbon_Presentation.pptx`)
- `video_summary/` — Google Drive link & overview for the [3-minute project video walkthrough](video_summary/README.md)

---

## Quick Start (Local Simulator & Verification)

1. **Install dependencies** (Python 3.10+):
   ```bash
   pip install numpy pandas scikit-learn tensorflow
   ```
   *(Or `ai-edge-litert` instead of full `tensorflow` if preferred.)*

2. **Run automated verification:**
   ```bash
   python tests/verify_commutecarbon.py
   ```

3. **Launch the Interactive Virtual TinyML Simulator:**
   ```bash
   python simulator/server.py --host 127.0.0.1 --port 8765
   ```
   Open **http://127.0.0.1:8765** in your browser.

---

## Proxy Notice & Limitations
- **`Car_Auto` Proxy:** No large public smartphone IMU dataset isolates Indian three-wheeled auto-rickshaws. `Car_Auto` maps to SHL `Car` kinematics as a documented proxy while exposing live India-specific emission toggles (`68.0 g CO2/pkm` for Auto-Rickshaw vs. `125.0 g CO2/pkm` scaled by occupancy `1-4` for Passenger Car).
- **See Full Details:** [docs/REPORT_SUMMARY.md](docs/REPORT_SUMMARY.md)
