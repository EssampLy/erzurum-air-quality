from __future__ import annotations

import math
from collections.abc import Mapping


POLLUTANT_ORDER = ("pm25", "pm10", "o3", "no2", "so2", "co")
AQI_METHOD_VERSION = "epa-us-aqi-confirmed-units-daily-mean-v2"
UNIT_BASIS_NOTE = (
    "Kullanıcının doğruladığı birimler kullanılır: PM2.5/PM10 µg/m³, O₃/SO₂/NO₂ "
    "ppb, CO ppm. CSV ölçümleri günlük ortalamadır; bu süre EPA'nın kirleticiye "
    "özgü AQI pencerelerinin yerini tutmadığından sonuç resmî AQI değildir."
)

CATEGORIES = (
    (50, "İyi"),
    (100, "Orta"),
    (150, "Hassas Gruplar İçin Sağlıksız"),
    (200, "Sağlıksız"),
    (300, "Çok Sağlıksız"),
    (500, "Tehlikeli"),
)

# EPA U.S. AQI breakpoints in pollutant-native units. Daily mean inputs are
# illustrative/non-regulatory because EPA uses pollutant-specific time windows.
BREAKPOINTS = {
    "pm25": (
        (0.0, 9.0, 0, 50),
        (9.1, 35.4, 51, 100),
        (35.5, 55.4, 101, 150),
        (55.5, 125.4, 151, 200),
        (125.5, 225.4, 201, 300),
        (225.5, 325.4, 301, 400),
        (325.5, 500.4, 401, 500),
    ),
    "pm10": (
        (0, 54, 0, 50),
        (55, 154, 51, 100),
        (155, 254, 101, 150),
        (255, 354, 151, 200),
        (355, 424, 201, 300),
        (425, 504, 301, 400),
        (505, 604, 401, 500),
    ),
    "o3_8h": (
        (0.000, 0.054, 0, 50),
        (0.055, 0.070, 51, 100),
        (0.071, 0.085, 101, 150),
        (0.086, 0.105, 151, 200),
        (0.106, 0.200, 201, 300),
    ),
    "o3_1h": (
        (0.125, 0.164, 101, 150),
        (0.165, 0.204, 151, 200),
        (0.205, 0.404, 201, 300),
        (0.405, 0.504, 301, 400),
        (0.505, 0.604, 401, 500),
    ),
    "no2": (
        (0, 53, 0, 50),
        (54, 100, 51, 100),
        (101, 360, 101, 150),
        (361, 649, 151, 200),
        (650, 1249, 201, 300),
        (1250, 1649, 301, 400),
        (1650, 2049, 401, 500),
    ),
    "so2": (
        (0, 35, 0, 50),
        (36, 75, 51, 100),
        (76, 185, 101, 150),
        (186, 304, 151, 200),
        (305, 604, 201, 300),
        (605, 804, 301, 400),
        (805, 1004, 401, 500),
    ),
    "co": (
        (0.0, 4.4, 0, 50),
        (4.5, 9.4, 51, 100),
        (9.5, 12.4, 101, 150),
        (12.5, 15.4, 151, 200),
        (15.5, 30.4, 201, 300),
        (30.5, 40.4, 301, 400),
        (40.5, 50.4, 401, 500),
    ),
}


def _interpolate(concentration: float, breakpoints) -> int | None:
    if not math.isfinite(concentration):
        raise ValueError("AQI concentration must be finite.")
    concentration = max(0.0, concentration)
    if concentration < breakpoints[0][0]:
        return None
    for low_c, high_c, low_i, high_i in breakpoints:
        if low_c <= concentration <= high_c:
            index = (high_i - low_i) / (high_c - low_c) * (
                concentration - low_c
            ) + low_i
            return int(math.floor(index + 0.5))
    return 500


def _truncate(concentration: float, decimal_places: int) -> float:
    factor = 10**decimal_places
    return math.floor(concentration * factor + 1e-9) / factor


def _gas_concentrations_in_epa_units(values: Mapping[str, float]) -> dict[str, float]:
    """Convert confirmed gas units to EPA-native breakpoint units."""
    conversions = {"o3": 1 / 1000, "no2": 1.0, "so2": 1.0, "co": 1.0}
    return {
        pollutant: values[pollutant] * factor
        for pollutant, factor in conversions.items()
        if pollutant in values
    }


def pollutant_subindices(concentrations: Mapping[str, float | None]) -> dict[str, int | None]:
    """Calculate illustrative U.S.-AQI indices from the user-confirmed units."""
    values: dict[str, float] = {}
    for pollutant in POLLUTANT_ORDER:
        raw = concentrations.get(pollutant)
        if raw is None or not math.isfinite(float(raw)):
            continue
        values[pollutant] = max(0.0, float(raw))
    gases = _gas_concentrations_in_epa_units(values)
    subindices: dict[str, int | None] = {pollutant: None for pollutant in POLLUTANT_ORDER}

    if "pm25" in values:
        c = _truncate(values["pm25"], 1)
        subindices["pm25"] = _interpolate(c, BREAKPOINTS["pm25"])
    if "pm10" in values:
        c = _truncate(values["pm10"], 0)
        subindices["pm10"] = _interpolate(c, BREAKPOINTS["pm10"])
    if "o3" in gases:
        c_ppm = _truncate(gases["o3"], 3)
        one_hour_index = _interpolate(c_ppm, BREAKPOINTS["o3_1h"])
        subindices["o3"] = max(
            _interpolate(c_ppm, BREAKPOINTS["o3_8h"]),
            one_hour_index if one_hour_index is not None else 0,
        )
    if "no2" in gases:
        c = _truncate(gases["no2"], 0)
        subindices["no2"] = _interpolate(c, BREAKPOINTS["no2"])
    if "so2" in gases:
        c = _truncate(gases["so2"], 0)
        subindices["so2"] = _interpolate(c, BREAKPOINTS["so2"])
    if "co" in gases:
        c = _truncate(gases["co"], 1)
        subindices["co"] = _interpolate(c, BREAKPOINTS["co"])
    return subindices


def overall_aqi(subindices: Mapping[str, int | None]) -> dict:
    present = {
        pollutant: int(value)
        for pollutant, value in subindices.items()
        if value is not None
    }
    if not present:
        raise ValueError("At least one pollutant subindex is required.")
    raw_value = max(present.values())
    value = min(raw_value, 500)
    category = next(name for limit, name in CATEGORIES if value <= limit)
    dominant = [
        pollutant for pollutant in POLLUTANT_ORDER if present.get(pollutant) == raw_value
    ]
    return {"aqi": value, "category": category, "dominant_pollutants": dominant}


def calculate_aqi(concentrations: Mapping[str, float | None]) -> dict:
    subindices = pollutant_subindices(concentrations)
    overall = overall_aqi(subindices)
    return {**overall, "subindices": subindices}
