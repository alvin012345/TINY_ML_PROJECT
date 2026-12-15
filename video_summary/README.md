# CommuteCarbon — 3-Minute Video Summary

- **Video Link (Google Drive):** [Watch the CommuteCarbon Project Video](https://drive.google.com/file/d/1Y_9WBkxXXCJ-y-haAnzzHP4O5IQ4a6MH/view?usp=sharing)
- Direct URL: https://drive.google.com/file/d/1Y_9WBkxXXCJ-y-haAnzzHP4O5IQ4a6MH/view?usp=sharing

---

## What the Video Covers
1. **Problem & UN SDG 11 Alignment:** Automatic, offline transport-mode classification (`Still`, `Walk`, `Bus`, `Metro`, `Car_Auto`) using motion sensors without cloud GPS tracking (`SDG Targets 11.2 & 11.6`).
2. **Signal Processing & Zero-Leakage Protocol:** `50 Hz` orientation-invariant 3D magnitudes ($a_{\text{mag}}, g_{\text{mag}}$), `34` time/FFT features, strict `Users 1+2` → unseen `User 3` evaluation, and the `30s` (`12`-hop) majority-vote smoother.
3. **TinyML INT8 Benchmarks:** Full-integer INT8 `Feature-MLP` fitting in **`9.55 KB` Flash** and **`6.60 KB` Arena SRAM** using only **`FULLY_CONNECTED` + `SOFTMAX`**, with **`-0.38%`** quantization drop (`0.7576` raw / `0.8273` smoothed Macro-F1 on unseen `User 3 Hips`).
4. **Live Virtual Device & India Carbon Engine Demo:** Switching `Nano 33 BLE Sense` vs. `ESP32` 2D hardware assemblies, live `128×64` OLED telemetry, underground Metro GPS blackout modeling (`34 km/h`), **Auto-Rickshaw vs. Passenger Car** toggles, counterfactual Bus/Metro savings, and **Phyphox CSV** compatibility.

---

## Companion Materials
- [5-Slide Presentation](../docs/CommuteCarbon_Presentation.pptx)
- [Technical Evaluation Summary](../docs/REPORT_SUMMARY.md)
