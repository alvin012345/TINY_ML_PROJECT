# CommuteCarbon: Technical Report & SDG 11 Evaluation Summary

## 1. Executive Summary & SDG 11 Alignment

**CommuteCarbon** is an edge TinyML transport-mode recognition and India urban carbon-footprint estimation system deployed as a **Virtual Pocket Microcontroller Simulation** targeting an **ARM Cortex-M4F (`Arduino Nano 33 BLE Sense`: 256 KB SRAM / 1 MB Flash)**.

- **SDG Target 11.2 (Sustainable, Accessible Public Transport):** Automatically segments daily commutes into `Still`, `Walk`, `Bus`, `Metro`, and `Car_Auto` without cloud round-trips, quantifying mode share and promoting bus/metro shifts.
- **SDG Target 11.6 (Reducing Urban Per-Capita Environmental Impact):** Converts on-device IMU classifications into India-specific passenger-kilometer emissions ($\text{g CO}_2\text{/pkm}$) and real-time counterfactual savings.

---

## 2. Public Dataset & Zero-Leakage Protocol

- **Dataset:** **Sussex-Huawei Locomotion-Transportation (SHL) Preview v1** (public HTTP Range stream, zero credential barriers, zero personal data collection).
- **Signal Processing:** Downsampled uniformly from `100 Hz` to `50 Hz`, converted to orientation-invariant vector magnitudes ($a_{\text{mag}} = \sqrt{a_x^2 + a_y^2 + a_z^2}$, DC-centered per window to eliminate static gravity orientation and per-phone calibration bias; $g_{\text{mag}} = \sqrt{g_x^2 + g_y^2 + g_z^2}$), and sliced into **5-second sliding windows** (`250` samples) with **50% overlap** (`125`-sample / `2.5s` hop). Each window yields **34 log-compressed time-domain & multi-band FFT features**.
- **Strict Zero-Leakage Split (by User ID prior to windowing):**
  - **Train:** `User1` + `User2` (`Hips` placement, **47,699 windows**)
  - **Held-Out Test (Unseen User):** `User3` (`Hips`: **25,449 windows**, plus `Hand`: **19,588 windows** and `Bag`: **19,588 windows** for zero-shot Cross-Placement evaluation)

---

## 3. Model Benchmarks & Hard TinyML Ceilings

All models were trained on the Colab Tesla T4 GPU (`notebooks/commutecarbon_train.ipynb`) and quantized to full-integer **INT8** (`int8` input & output tensors).

| Model | Features / Input | Flash (Bytes / KB) | Arena SRAM (KB) | TFLM Ops | U3 Hips FP32 F1 | U3 Hips INT8 F1 | FP32 → INT8 Drop |
| :--- | :--- | :---: | :---: | :--- | :---: | :---: | :---: |
| **XGBoost Baseline** | 34 Time+FFT (`a_mag, g_mag`) | N/A (Host) | N/A | Tree Ensemble | 0.7385 | — | — |
| **DS-1D-CNN (TinyML)** | `250 × 2` Waveform | 27,224 B (**26.59 KB**) | 13.34 KB | `Conv2D, DepthwiseConv2D, AvgPool2D, Reshape, FC, Softmax` | 0.6895 | 0.7039 | **-1.44%** |
| **Feature-MLP (Selected)** | 34 Time+FFT (`a_mag, g_mag`) | 9,776 B (**9.55 KB**) | **6.60 KB** | **`FULLY_CONNECTED`, `SOFTMAX`** | 0.7538 | **0.7576** | **-0.38%** |

### Hard Hardware Gate Verification
- **Quantized Model Size (`<= 100 KB` ceiling, `<= 50 KB` target):** **9.55 KB** (`9,776 bytes`) — **PASS** (10.5× below ceiling).
- **Tensor Arena SRAM (`<= 64 KB` ceiling):** **6.60 KB** (`12 KB` static arena allocated in `firmware/commutecarbon_mcu.ino`) — **PASS** (9.7× below ceiling).
- **FP32 → INT8 Macro-F1 Drop (`<= 2.5%` ceiling):** **-0.38%** (INT8 outperforms FP32 on unseen `User3`) — **PASS**.

### Selected Model (`TinyML_Feature_MLP_INT8`) Per-Class F1 on Unseen `User3 Hips`
| Class | Per-Class F1 | Support (Windows) |
| :--- | :---: | :---: |
| `Still` | **0.8707** | 7,048 |
| `Walk` | **0.9126** | 4,493 |
| `Bus` | **0.5122** | 1,982 |
| `Metro` | **0.7798** | 9,912 |
| `Car_Auto` | **0.7129** | 2,014 |
| **Macro Avg / Accuracy** | **0.7576 / 0.7944** | **25,449** |

**Confusion Matrix (`User3 Hips`, rows = True, cols = Pred `[Still, Walk, Bus, Metro, Car_Auto]`):**
```text
[[6567,   79,  116,  253,   33],
 [ 403, 3861,  189,   34,    6],
 [   5,    1, 1348,  130,  498],
 [1014,   20, 1520, 6618,  740],
 [  48,    8,  109,   26, 1823]]
```

---

## 4. Ablation Studies

### A. Cross-Placement Robustness (Train on `Users 1+2 Hips` → Zero-Shot Unseen `User3`)
| Model & Representation | `User3 Hips` F1 | `User3 Hand` F1 | `User3 Bag` F1 |
| :--- | :---: | :---: | :---: |
| `XGBoost Raw 3-Axis (66 feat)` | 0.3521 | 0.3876 | 0.5302 |
| `XGBoost Orientation-Invariant (34 feat)` | 0.7385 | 0.5962 | **0.6454** |
| **`TinyML Feature-MLP INT8 (34 feat)`** | **0.7576** | **0.6051** | 0.5059 |
| `TinyML DS-1D-CNN INT8 (250×2)` | 0.7039 | 0.5563 | 0.5043 |

Orientation-invariant magnitudes + DC centering deliver a **+40.55 percentage-point gain** on unseen `User3 Hips` (`0.7576` vs `0.3521`) and **+21.75 pp** on zero-shot `User3 Hand` (`0.6051` vs `0.3876`) over raw 3-axis features, which break when smartphone pocket orientation differs across users.

### B. 30-Second Majority-Vote Temporal Smoothing
- On continuous `User3 Hips` sessions, a **30-second rolling majority-vote smoother** (`12` hops of `2.5s`) boosts Macro-F1 from **0.7576** (raw 5s) to **0.8273** (**+6.97 pp**), suppressing isolated traffic-light stops and rail-joint transients.
- On short synthetic multi-modal stitches containing 45s transitions (`trip_1`, `trip_2`, `trip_3`), raw 5s Macro-F1 reaches **0.9033–0.9544** while 30s causal smoothing records **0.8308–0.8773** due to the ~15s causal lag at segment boundaries.

### C. Held-Out Unseen `User3` Test Trips (Colab & Local INT8 Parity)
| Test Trip CSV | Windows | Raw 5s Macro-F1 | 30s Smoothed Macro-F1 | Smoothed Accuracy |
| :--- | :---: | :---: | :---: | :---: |
| `trip_1_walk_car_metro.csv` | 203 | 0.9033 | 0.8773 | 87.19% |
| `trip_2_walk_bus_walk.csv` | 155 | 0.9544 | 0.8308 | 87.74% |
| `trip_3_metro_commute.csv` | 155 | 0.9474 | 0.8553 | 85.16% |
| `sample_phyphox_commute.csv` *(Linear Acc without g)* | 131 | 0.7412 | 0.6758 | 58.02% |

---

## 5. India Carbon Engine & `Car_Auto` Proxy Limitations

### Published India Emission Factors (`simulator/carbon_engine.py`)
- `Still` / `Walk`: **0.0 g CO₂/pkm**
- `Bus`: **15.16 g CO₂/pkm** (India GHG Program / WRI India Mumbai city bus LCA range 15.16–17.2)
- `Metro`: **18.5 g CO₂/pkm** (Indian metro rail grid-mix LCA range ~12–25; uses urban speed `34.0 km/h × duration` when underground GPS blacks out)
- `Car_Auto` (Live UI Toggle):
  - **Auto-Rickshaw:** **68.0 g CO₂/pkm** (range ~60–78 g/pkm)
  - **Passenger Car:** **125.0 g CO₂/pkm** solo (range ~110–140 g/pkm), scaled inversely by occupancy (`1–4` passengers)

### Documented Limitations
1. **`Car_Auto` Kinematic Proxy:** No large public smartphone IMU dataset isolates Indian three-wheeled CNG/petrol auto-rickshaws. `Car_Auto` is trained on the SHL `Car` class as a proxy; real auto-rickshaws exhibit stronger high-frequency 2-stroke/4-stroke engine vibration and sharper suspension impulses on uneven roads, which can be fine-tuned later with local field samples.
2. **Phyphox `Acceleration without g`:** Because SHL total acceleration (`with g`) yielded higher cross-user generalization (`0.7576` vs `0.6798` on `linacc`), the Phyphox adapter reconstructs gravity along the Z-axis (`+9.80665 m/s²`) when `Linear Acceleration` (`Acceleration without g`) exports are uploaded. Users exporting Phyphox `Acceleration with g` match the training schema directly with zero approximation.
