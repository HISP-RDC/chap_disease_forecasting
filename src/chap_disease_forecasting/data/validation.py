"""Validation for the tabular weekly data consumed by the ML core."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from .weeks import normalize_week

REQUIRED_COLUMNS = ("time_period", "location", "disease_cases")
NUMERIC_COLUMNS = (
    "disease_cases",
    "rainfall",
    "mean_temperature",
    "population",
    "completeness",
)
# Known for a location whatever the week, unlike cases and climate.
STATIC_COLUMNS = ("population", "parent")


class DataValidationError(ValueError):
    """Raised when an input table violates the forecasting data contract."""

    def __init__(self, messages: Iterable[str]):
        self.messages = tuple(messages)
        super().__init__("; ".join(self.messages))


@dataclass(frozen=True)
class ValidationConfig:
    """Controls validation without silently modifying observations."""

    # Columns that must exist, besides the ones every history needs.
    required_covariates: tuple[str, ...] = ()
    require_contiguous_weeks: bool = True
    allow_missing_cases: bool = True
    require_population: bool = False
    known_locations: frozenset[str] | None = None
    allow_unknown_locations: bool = True


def _normalize_periods(values: pd.Series) -> tuple[pd.DatetimeIndex, int]:
    """Normalize each distinct label once and count the invalid or missing rows.

    A national history repeats about 200 weeks for every location, and it is
    validated again at each training and backtest step.
    """

    codes, labels = pd.factorize(values)
    normalized: list[Any] = []
    for label in labels:
        try:
            normalized.append(normalize_week(label))
        except ValueError:
            normalized.append(pd.NaT)
    # Missing values have code -1, which selects this last entry.
    periods = pd.DatetimeIndex([*normalized, pd.NaT])[codes]
    return periods, int(np.count_nonzero(periods.isna()))


def _missing_week_messages(frame: pd.DataFrame) -> list[str]:
    ordered = frame[["location", "time_period"]].sort_values("time_period", kind="stable")
    deltas = ordered.groupby("location", sort=False, observed=True)["time_period"].diff().dt.days
    broken = ordered.loc[deltas.notna() & deltas.ne(7), "location"].value_counts()
    return [
        f"location {location!r} has {int(broken[location])} non-contiguous weekly interval(s)"
        for location in frame["location"].dropna().unique()
        if location in broken.index
    ]


def validate_history(
    data: pd.DataFrame,
    config: ValidationConfig | None = None,
) -> pd.DataFrame:
    """Validate and canonicalize weekly history.

    Missing observations remain missing; in particular, missing disease cases
    are never converted to zero. A defensive copy sorted by location and week
    is returned.
    """

    config = config or ValidationConfig()
    if not isinstance(data, pd.DataFrame):
        raise TypeError("data must be a pandas DataFrame")
    required = dict.fromkeys((*REQUIRED_COLUMNS, *config.required_covariates))
    missing_columns = [name for name in required if name not in data.columns]
    if missing_columns:
        raise DataValidationError([f"missing required column(s): {', '.join(missing_columns)}"])

    frame = data.copy(deep=True)
    messages: list[str] = []
    if frame.empty:
        raise DataValidationError(["history is empty"])

    location_missing = frame["location"].isna() | frame["location"].astype(str).str.strip().eq("")
    if location_missing.any():
        messages.append(f"location is missing in {int(location_missing.sum())} row(s)")
    frame["location"] = frame["location"].astype("string")

    frame["time_period"], invalid_periods = _normalize_periods(frame["time_period"])
    if invalid_periods:
        messages.append(f"time_period is invalid or missing in {invalid_periods} row(s)")

    for column in NUMERIC_COLUMNS:
        if column not in frame.columns:
            continue
        original_not_missing = frame[column].notna()
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
        newly_missing = original_not_missing & frame[column].isna()
        if newly_missing.any():
            messages.append(f"{column} is non-numeric in {int(newly_missing.sum())} row(s)")
        if np.isinf(frame[column].to_numpy(dtype=float, na_value=np.nan)).any():
            messages.append(f"{column} contains non-finite value(s)")

    if not config.allow_missing_cases and frame["disease_cases"].isna().any():
        messages.append("disease_cases contains missing value(s)")
    if (frame["disease_cases"].dropna() < 0).any():
        messages.append("disease_cases contains negative value(s)")
    if "rainfall" in frame and (frame["rainfall"].dropna() < 0).any():
        messages.append("rainfall contains negative value(s)")
    if "population" in frame:
        if (frame["population"].dropna() <= 0).any():
            messages.append("population must be strictly positive when provided")
    elif config.require_population:
        messages.append("population is required")
    if "completeness" in frame:
        valid_completeness = frame["completeness"].dropna().between(0.0, 1.0)
        if not valid_completeness.all():
            messages.append("completeness must be between 0 and 1")

    if frame.duplicated(["location", "time_period"], keep=False).any():
        messages.append("duplicate (location, time_period) rows")

    if config.known_locations is not None:
        observed = set(frame["location"].dropna().astype(str))
        unknown = sorted(observed.difference(config.known_locations))
        if unknown and not config.allow_unknown_locations:
            preview = ", ".join(unknown[:5])
            messages.append(f"unknown location identifier(s): {preview}")

    if not invalid_periods and config.require_contiguous_weeks:
        messages.extend(_missing_week_messages(frame))
    if messages:
        raise DataValidationError(messages)

    return frame.sort_values(["location", "time_period"], kind="stable").reset_index(drop=True)


def pad_to_common_end(history: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Extend locations that stop reporting early to the last week of the dataset.

    Every forecast starts after the last week of the dataset, so a location that
    is a week late would otherwise have no forecast for the last requested week.
    Added weeks have missing cases and climate, never zeros; only ``population``
    and ``parent``, which do not depend on the week, are carried forward.
    ``history`` must come from :func:`validate_history`. Returns the history and
    the number of weeks added per late location.
    """

    last = history.groupby("location", sort=False, observed=True).tail(1)
    end = history["time_period"].max()
    late = last.loc[last["time_period"] < end]
    if late.empty:
        return history, {}
    static = [name for name in STATIC_COLUMNS if name in history.columns]
    added: list[pd.DataFrame] = []
    weeks_added: dict[str, int] = {}
    for _, row in late.iterrows():
        weeks = pd.date_range(row["time_period"] + pd.Timedelta(weeks=1), end, freq="7D")
        weeks_added[str(row["location"])] = len(weeks)
        added.append(
            pd.DataFrame(
                {
                    "time_period": weeks,
                    "location": row["location"],
                    **{name: row[name] for name in static},
                }
            )
        )
    padding = pd.concat(added, ignore_index=True).reindex(columns=history.columns)
    padding = padding.astype(
        {
            name: dtype
            for name, dtype in history.dtypes.items()
            if name in ("location", "time_period") or pd.api.types.is_float_dtype(dtype)
        }
    )
    padded = pd.concat([history, padding], ignore_index=True)
    return (
        padded.sort_values(["location", "time_period"], kind="stable", ignore_index=True),
        weeks_added,
    )
