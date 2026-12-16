import pytest

from air_quality.aqi import calculate_aqi, overall_aqi, pollutant_subindices


@pytest.mark.parametrize(
    ("concentration", "expected"),
    [(0.0, 0), (9.0, 50), (9.1, 51), (35.4, 100), (55.5, 151), (500.4, 500)],
)
def test_pm25_uses_us_aqi_breakpoint_interpolation(concentration, expected):
    indices = pollutant_subindices({"pm25": concentration})
    assert indices["pm25"] == expected


@pytest.mark.parametrize(
    ("concentration", "expected"),
    [(0.0, 0), (54.0, 50), (55.0, 51), (154.0, 100), (604.0, 500)],
)
def test_pm10_uses_integer_truncation_and_breakpoints(concentration, expected):
    indices = pollutant_subindices({"pm10": concentration})
    assert indices["pm10"] == expected


def test_confirmed_gas_units_match_epa_breakpoint_units():
    indices = pollutant_subindices(
        {
            "o3": 55.0,
            "no2": 100.0,
            "so2": 76.0,
            "co": 4.5,
        }
    )
    assert indices["o3"] == 51
    assert indices["no2"] == 100
    assert indices["so2"] == 101
    assert indices["co"] == 51


def test_overall_index_selects_the_highest_subindex_and_reports_ties():
    result = overall_aqi(
        {"pm25": 100, "pm10": 50, "o3": 100, "no2": None, "so2": 0, "co": 3}
    )
    assert result == {
        "aqi": 100,
        "category": "Orta",
        "dominant_pollutants": ["pm25", "o3"],
    }


def test_categories_cover_standard_aqi_bands():
    cases = [
        (50, "İyi"),
        (51, "Orta"),
        (101, "Hassas Gruplar İçin Sağlıksız"),
        (151, "Sağlıksız"),
        (201, "Çok Sağlıksız"),
        (301, "Tehlikeli"),
        (501, "Tehlikeli"),
    ]
    for aqi_value, expected in cases:
        assert overall_aqi({"pm25": aqi_value})["category"] == expected


def test_missing_values_are_omitted_but_empty_index_is_rejected():
    result = calculate_aqi({"pm25": None, "pm10": 10.0})
    assert result["subindices"]["pm25"] is None
    assert result["aqi"] == 9
    with pytest.raises(ValueError, match="At least one"):
        calculate_aqi({"pm25": None, "pm10": None})
