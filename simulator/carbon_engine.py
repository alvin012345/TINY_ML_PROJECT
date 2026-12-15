"""India-specific urban transport carbon emission engine and SDG 11 counterfactual calculator."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable, Literal

CarAutoVariant = Literal["auto_rickshaw", "passenger_car"]

# Published India urban emission factors (g CO2 / passenger-km)
# - Still / Walk: zero tailpipe & operational commute emissions
# - Bus: 15.16 g CO2/pkm (WRI India / India GHG Program / Mumbai BEST LCA: 15.16-17.2)
# - Metro: 18.5 g CO2/pkm (Indian Metro Rail LCA range ~12-25 g CO2/pkm)
# - Auto-Rickshaw: 68.0 g CO2/pkm (range ~60-78 g CO2/pkm)
# - Passenger Car (solo): 125.0 g CO2/pkm (range ~110-140 g CO2/pkm, scaled by occupancy)
DEFAULT_EMISSION_FACTORS_G_PER_PKM: dict[str, float] = {
    "Still": 0.0,
    "Walk": 0.0,
    "Bus": 15.16,
    "Metro": 18.5,
    "auto_rickshaw": 68.0,
    "passenger_car": 125.0,
}

# Representative Indian urban corridor speeds (km/h) used when GPS is absent
# (e.g., underground Metro tunnels or inertial-only Phyphox recordings).
DEFAULT_URBAN_SPEED_KMH: dict[str, float] = {
    "Still": 0.0,
    "Walk": 4.8,
    "Bus": 18.0,
    "Metro": 34.0,
    "auto_rickshaw": 22.0,
    "passenger_car": 24.0,
}


@dataclass(frozen=True)
class CarbonConfig:
    """Configuration for India carbon-footprint estimation."""

    car_auto_variant: CarAutoVariant = "auto_rickshaw"
    car_occupancy: int = 1
    monthly_commute_trips: int = 44  # 22 workdays x 2 trips/day
    metro_factor_g_per_pkm: float = DEFAULT_EMISSION_FACTORS_G_PER_PKM["Metro"]
    bus_factor_g_per_pkm: float = DEFAULT_EMISSION_FACTORS_G_PER_PKM["Bus"]
    auto_factor_g_per_pkm: float = DEFAULT_EMISSION_FACTORS_G_PER_PKM["auto_rickshaw"]
    car_solo_factor_g_per_pkm: float = DEFAULT_EMISSION_FACTORS_G_PER_PKM["passenger_car"]

    def emission_factor_for(self, mode: str) -> float:
        """Return effective g CO2 / pkm for a recognized transport mode."""
        if mode in ("Still", "Walk"):
            return 0.0
        if mode == "Bus":
            return self.bus_factor_g_per_pkm
        if mode == "Metro":
            return self.metro_factor_g_per_pkm
        if mode == "Car_Auto":
            if self.car_auto_variant == "auto_rickshaw":
                return self.auto_factor_g_per_pkm
            occ = max(1, min(6, int(self.car_occupancy)))
            return self.car_solo_factor_g_per_pkm / occ
        raise ValueError(f"Unsupported transport mode: {mode}")

    def fallback_speed_kmh(self, mode: str) -> float:
        """Return urban average speed (km/h) when GPS coordinates are unavailable."""
        if mode == "Car_Auto":
            return DEFAULT_URBAN_SPEED_KMH[self.car_auto_variant]
        if mode in DEFAULT_URBAN_SPEED_KMH:
            return DEFAULT_URBAN_SPEED_KMH[mode]
        raise ValueError(f"Unsupported transport mode: {mode}")


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Compute great-circle distance in kilometers between two WGS84 coordinates."""
    r_km = 6371.0088
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = (
        math.sin(dphi / 2.0) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2.0) ** 2
    )
    return 2.0 * r_km * math.atan2(math.sqrt(a), math.sqrt(max(0.0, 1.0 - a)))


def estimate_segment_distance_km(
    mode: str,
    duration_s: float,
    gps_points: Iterable[tuple[float | None, float | None]] | None,
    config: CarbonConfig,
) -> tuple[float, str]:
    """
    Estimate segment distance in km.

    Uses Haversine path length across valid GPS points when present (unless mode is Still),
    and falls back to mode-average urban speed * duration when GPS is unavailable
    (such as underground Metro tunnels or Phyphox inertial-only logs).
    """
    if duration_s <= 0.0 or mode == "Still":
        return 0.0, "stationary"

    if mode != "Metro" and gps_points is not None:
        valid = [
            (float(lat), float(lon))
            for lat, lon in gps_points
            if lat is not None and lon is not None and math.isfinite(lat) and math.isfinite(lon)
        ]
        if len(valid) >= 2:
            dist = 0.0
            for (lat1, lon1), (lat2, lon2) in zip(valid[:-1], valid[1:]):
                step = haversine_km(lat1, lon1, lat2, lon2)
                # Guard against single-sample GPS jump artifacts (> 1.5 km per step)
                if step < 1.5:
                    dist += step
            if dist > 0.002:
                return dist, "gps_haversine"

    speed_kmh = config.fallback_speed_kmh(mode)
    return speed_kmh * (duration_s / 3600.0), (
        "underground_metro_model" if mode == "Metro" else "mode_speed_model"
    )


def compute_trip_carbon_summary(
    segments: list[dict],
    config: CarbonConfig,
) -> dict:
    """
    Compute per-segment emissions, cumulative trip CO2, and SDG 11 counterfactual savings.

    Each input segment dictionary must provide `mode`, `start_s`, `end_s`, and optional
    `gps_points` (list of `(lat, lon)` tuples) or precomputed `distance_km` / `distance_source`.
    """
    enriched_segments: list[dict] = []
    total_co2_g = 0.0
    total_distance_km = 0.0
    car_auto_co2_g = 0.0
    car_auto_distance_km = 0.0

    for seg in segments:
        mode = seg["mode"]
        duration_s = max(0.0, float(seg["end_s"]) - float(seg["start_s"]))
        if "distance_km" in seg and seg["distance_km"] is not None:
            dist_km = float(seg["distance_km"])
            dist_source = str(seg.get("distance_source", "provided"))
        else:
            dist_km, dist_source = estimate_segment_distance_km(
                mode=mode,
                duration_s=duration_s,
                gps_points=seg.get("gps_points"),
                config=config,
            )

        factor = config.emission_factor_for(mode)
        co2_g = dist_km * factor
        total_distance_km += dist_km
        total_co2_g += co2_g

        if mode == "Car_Auto":
            car_auto_co2_g += co2_g
            car_auto_distance_km += dist_km

        enriched_segments.append(
            {
                "mode": mode,
                "start_s": round(float(seg["start_s"]), 2),
                "end_s": round(float(seg["end_s"]), 2),
                "duration_s": round(duration_s, 2),
                "distance_km": round(dist_km, 4),
                "distance_source": dist_source,
                "emission_factor_g_per_pkm": round(factor, 2),
                "co2_g": round(co2_g, 2),
            }
        )

    # Counterfactuals: replace Car_Auto segments with Metro or Bus over the same distance
    other_co2_g = total_co2_g - car_auto_co2_g
    metro_cf_total_g = other_co2_g + car_auto_distance_km * config.metro_factor_g_per_pkm
    bus_cf_total_g = other_co2_g + car_auto_distance_km * config.bus_factor_g_per_pkm

    best_cf_mode = "Bus" if bus_cf_total_g <= metro_cf_total_g else "Metro"
    best_cf_total_g = min(bus_cf_total_g, metro_cf_total_g)

    metro_savings_g = max(0.0, total_co2_g - metro_cf_total_g)
    bus_savings_g = max(0.0, total_co2_g - bus_cf_total_g)
    best_savings_g = max(0.0, total_co2_g - best_cf_total_g)

    metro_pct = (metro_savings_g / total_co2_g * 100.0) if total_co2_g > 0 else 0.0
    bus_pct = (bus_savings_g / total_co2_g * 100.0) if total_co2_g > 0 else 0.0
    best_pct = (best_savings_g / total_co2_g * 100.0) if total_co2_g > 0 else 0.0

    return {
        "car_auto_variant": config.car_auto_variant,
        "car_occupancy": config.car_occupancy,
        "total_distance_km": round(total_distance_km, 4),
        "total_co2_g": round(total_co2_g, 2),
        "car_auto_distance_km": round(car_auto_distance_km, 4),
        "car_auto_co2_g": round(car_auto_co2_g, 2),
        "segments": enriched_segments,
        "counterfactual": {
            "recommended_shift": best_cf_mode,
            "savings_g": round(best_savings_g, 2),
            "reduction_pct": round(best_pct, 1),
            "monthly_savings_kg": round(
                (best_savings_g * config.monthly_commute_trips) / 1000.0, 2
            ),
            "if_metro": {
                "counterfactual_co2_g": round(metro_cf_total_g, 2),
                "savings_g": round(metro_savings_g, 2),
                "reduction_pct": round(metro_pct, 1),
                "monthly_savings_kg": round(
                    (metro_savings_g * config.monthly_commute_trips) / 1000.0, 2
                ),
            },
            "if_bus": {
                "counterfactual_co2_g": round(bus_cf_total_g, 2),
                "savings_g": round(bus_savings_g, 2),
                "reduction_pct": round(bus_pct, 1),
                "monthly_savings_kg": round(
                    (bus_savings_g * config.monthly_commute_trips) / 1000.0, 2
                ),
            },
        },
    }
