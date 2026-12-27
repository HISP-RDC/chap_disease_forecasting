from __future__ import annotations

import pandas as pd
import pytest

from chap_disease_forecasting.data import (
    DataValidationError,
    ValidationConfig,
    add_iso_weeks,
    normalize_week,
    pad_to_common_end,
    validate_history,
)


def _history() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "time_period": ["2020-W53", "2021-W01"],
            "location": ["A", "A"],
            "disease_cases": [0.0, None],
            "rainfall": [10.0, 5.0],
            "mean_temperature": [22.0, 23.0],
            "population": [1000.0, 1000.0],
        }
    )


def test_iso_week_crosses_year_correctly() -> None:
    assert normalize_week("2020-W53") == pd.Timestamp("2020-12-28")
    assert add_iso_weeks("2020-W53", 1) == pd.Timestamp("2021-01-04")
    assert normalize_week("2021-W01") == pd.Timestamp("2021-01-04")


def test_validation_preserves_zero_and_missing_cases() -> None:
    result = validate_history(_history())
    assert result.loc[0, "disease_cases"] == 0.0
    assert pd.isna(result.loc[1, "disease_cases"])


@pytest.mark.parametrize(
    ("column", "value", "message"),
    [
        ("disease_cases", -1, "negative"),
        ("rainfall", -0.1, "negative"),
        ("population", 0, "strictly positive"),
    ],
)
def test_validation_rejects_impossible_values(column: str, value: float, message: str) -> None:
    frame = _history()
    frame.loc[0, column] = value
    with pytest.raises(DataValidationError, match=message):
        validate_history(frame)


def test_validation_rejects_duplicate_and_missing_week() -> None:
    duplicate = pd.concat([_history(), _history().iloc[[0]]], ignore_index=True)
    with pytest.raises(DataValidationError, match="duplicate"):
        validate_history(duplicate)
    gap = _history()
    gap.loc[1, "time_period"] = "2021-W02"
    with pytest.raises(DataValidationError, match="non-contiguous"):
        validate_history(gap)


def test_unknown_location_policy_is_explicit() -> None:
    with pytest.raises(DataValidationError, match="unknown location"):
        validate_history(
            _history(),
            ValidationConfig(
                known_locations=frozenset({"B"}),
                allow_unknown_locations=False,
            ),
        )


def test_validation_rejects_missing_required_covariates() -> None:
    frame = _history().drop(columns=["rainfall", "population"])
    validate_history(frame)  # optional for the library, required by the service
    with pytest.raises(DataValidationError, match="rainfall, population"):
        validate_history(
            frame,
            ValidationConfig(required_covariates=("rainfall", "mean_temperature", "population")),
        )


def test_validation_counts_every_row_with_an_invalid_period() -> None:
    frame = pd.concat([_history()] * 2, ignore_index=True)
    frame["location"] = ["A", "A", "B", "B"]
    frame["time_period"] = ["not a week", "2021-W01", "not a week", None]
    with pytest.raises(DataValidationError, match=r"invalid or missing in 3 row\(s\)"):
        validate_history(frame)


def test_late_location_is_padded_with_missing_values_never_zeros() -> None:
    weeks = ["2020-W52", "2020-W53", "2021-W01", "2021-W02"]
    frame = pd.DataFrame(
        {
            "time_period": [*weeks, *weeks[:2]],
            "location": ["A"] * 4 + ["B"] * 2,
            "disease_cases": [1, 2, 3, 4, 5, 6],
            "rainfall": [10.0] * 6,
            "mean_temperature": [22.0] * 6,
            "population": [1000] * 4 + [500] * 2,
            "parent": ["P1"] * 4 + ["P2"] * 2,
        }
    )
    history = validate_history(frame)
    padded, weeks_added = pad_to_common_end(history)

    assert weeks_added == {"B": 2}
    validate_history(padded)  # still contiguous, without duplicates
    added = padded.loc[padded["location"].eq("B")].tail(2)
    assert added["time_period"].tolist() == [
        pd.Timestamp("2021-01-04"),
        pd.Timestamp("2021-01-11"),
    ]
    assert added[["disease_cases", "rainfall", "mean_temperature"]].isna().all().all()
    assert added["population"].tolist() == [500, 500]
    assert added["parent"].tolist() == ["P2", "P2"]
    observed = padded.dropna(subset=["disease_cases"]).reset_index(drop=True)
    pd.testing.assert_frame_equal(observed, history, check_dtype=False)


def test_locations_that_end_together_are_left_untouched() -> None:
    history = validate_history(_history())
    padded, weeks_added = pad_to_common_end(history)
    assert weeks_added == {}
    assert padded is history
