"""Automated verification suite for CommuteCarbon INT8 TinyML model, simulator, and carbon engine."""

from __future__ import annotations

import json
from pathlib import Path
import re
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from simulator.carbon_engine import CarbonConfig
from simulator.virtual_mcu import SAMPLE_TRIPS_DIR, VirtualMicrocontroller


def main() -> None:
    mcu = VirtualMicrocontroller()

    # 1. Hard Flash & SRAM ceilings + INT8 tensor checks
    assert mcu.flash_bytes <= 100 * 1024, f"Model exceeds 100 KB: {mcu.flash_bytes} bytes"
    assert mcu.flash_bytes <= 50 * 1024, f"Model exceeds 50 KB target: {mcu.flash_bytes} bytes"
    assert mcu.arena_kb <= 64.0, f"Arena exceeds 64 KB: {mcu.arena_kb} KB"
    assert mcu.eval_metrics["models"]["TinyML_Feature_MLP"]["evals"]["u3_hips"]["f1_drop_pct"] <= 2.5

    # Verify C header byte array matches .tflite byte size
    header_text = (REPO_ROOT / "firmware" / "model_data.h").read_text(encoding="utf-8")
    m = re.search(r"g_commutecarbon_model_data_len\s*=\s*(\d+);", header_text)
    assert m and int(m.group(1)) == mcu.flash_bytes, "firmware/model_data.h length mismatch"

    print(
        f"[PASS] INT8 Model Budget: {mcu.flash_bytes} bytes ({mcu.flash_kb} KB) Flash | "
        f"{mcu.arena_kb} KB Arena | Ops={mcu.ops}"
    )

    # 2. Verify exact Macro-F1 parity with Colab reported metrics on held-out User3 trips
    colab_trips = mcu.eval_metrics["held_out_trip_metrics"]
    for csv_name in ("trip_1_walk_car_metro.csv", "trip_2_walk_bus_walk.csv", "trip_3_metro_commute.csv"):
        sim_res = mcu.simulate_trip(str(SAMPLE_TRIPS_DIR / csv_name), CarbonConfig(car_auto_variant="auto_rickshaw"))
        te = sim_res["trip_eval"]
        expected = colab_trips[csv_name]
        assert te is not None, f"Missing trip_eval for {csv_name}"
        assert te["n_windows"] == expected["n_windows"], f"Window count mismatch on {csv_name}"
        assert abs(te["raw_macro_f1"] - expected["raw_macro_f1"]) < 1e-4, (
            f"Raw Macro-F1 parity mismatch on {csv_name}: local={te['raw_macro_f1']} vs colab={expected['raw_macro_f1']}"
        )
        assert abs(te["smoothed_macro_f1"] - expected["smoothed_macro_f1"]) < 1e-4, (
            f"Smoothed Macro-F1 parity mismatch on {csv_name}: local={te['smoothed_macro_f1']} vs colab={expected['smoothed_macro_f1']}"
        )
        print(
            f"[PASS] {csv_name:28s} | local_raw_F1={te['raw_macro_f1']} == colab={expected['raw_macro_f1']} | "
            f"local_sm_F1={te['smoothed_macro_f1']} == colab={expected['smoothed_macro_f1']} | "
            f"CO2={sim_res['carbon']['total_co2_g']} g"
        )

    # 3. Verify Phyphox CSV adapter (Acceleration without g / Gyroscope)
    phy_res = mcu.simulate_trip(str(SAMPLE_TRIPS_DIR / "sample_phyphox_commute.csv"))
    assert phy_res["schema_type"] == "phyphox_linear_acc", f"Unexpected schema: {phy_res['schema_type']}"
    assert phy_res["duration_s"] > 300.0
    print(
        f"[PASS] Phyphox CSV Adapter: schema={phy_res['schema_type']} | "
        f"windows={len(phy_res['windows'])} | CO2={phy_res['carbon']['total_co2_g']} g"
    )

    # 4. Verify Car vs Auto-Rickshaw Carbon Toggle & Underground Metro Fallback on Trip 1
    auto_res = mcu.simulate_trip(
        str(SAMPLE_TRIPS_DIR / "trip_1_walk_car_metro.csv"),
        CarbonConfig(car_auto_variant="auto_rickshaw"),
    )
    car_res = mcu.simulate_trip(
        str(SAMPLE_TRIPS_DIR / "trip_1_walk_car_metro.csv"),
        CarbonConfig(car_auto_variant="passenger_car", car_occupancy=1),
    )
    car_pool = mcu.simulate_trip(
        str(SAMPLE_TRIPS_DIR / "trip_1_walk_car_metro.csv"),
        CarbonConfig(car_auto_variant="passenger_car", car_occupancy=2),
    )
    assert car_res["carbon"]["total_co2_g"] > auto_res["carbon"]["total_co2_g"], (
        "Expected solo passenger car CO2 > auto-rickshaw CO2"
    )
    assert car_res["carbon"]["total_co2_g"] > car_pool["carbon"]["total_co2_g"], (
        "Expected carpool (occ=2) CO2 < solo car CO2"
    )
    assert any(
        s["distance_source"] == "underground_metro_model"
        for s in auto_res["carbon"]["segments"]
    ), "Expected underground_metro_model distance fallback for Metro segment without GPS"
    assert auto_res["carbon"]["counterfactual"]["savings_g"] > 0.0
    print(
        f"[PASS] Carbon Engine: Auto={auto_res['carbon']['total_co2_g']} g | "
        f"SoloCar={car_res['carbon']['total_co2_g']} g | Car2={car_pool['carbon']['total_co2_g']} g | "
        f"CF_Savings={auto_res['carbon']['counterfactual']['savings_g']} g "
        f"({auto_res['carbon']['counterfactual']['reduction_pct']}%)"
    )


if __name__ == "__main__":
    main()
