from __future__ import annotations

import asyncio
import pickle

import numpy as np
import pandas as pd
import pytest
from chapkit.data import DataFrame
from fastapi.testclient import TestClient
from geojson_pydantic import FeatureCollection

from chap_disease_forecasting.chapkit_adapter.service import (
    DiseaseModelConfig,
    _thread_count,
    create_app,
    on_predict,
    on_train,
    on_validate_predict,
    on_validate_train,
)
from chap_disease_forecasting.data import DataValidationError, add_iso_weeks
from chap_disease_forecasting.synthetic import (
    SyntheticConfig,
    generate_synthetic_history,
    synthetic_geojson,
)


def _small_history(n_locations: int = 2) -> pd.DataFrame:
    # Two backtest splits give n_locations * 2 residuals per horizon and
    # n_locations * 6 selection observations.
    return generate_synthetic_history(
        SyntheticConfig(
            n_locations=n_locations,
            n_weeks=36,
            missing_rate=0.0,
            short_history_fraction=0.0,
            seed=71,
        )
    )


def _future_from(history: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for location, group in history.groupby("location", observed=True):
        last = group.sort_values("time_period").iloc[-1]
        for horizon in (1, 2, 3):
            rows.append(
                {
                    "location": str(location),
                    "time_period": add_iso_weeks(last["time_period"], horizon),
                    "rainfall": float(last["rainfall"]),
                    "mean_temperature": float(last["mean_temperature"]),
                    "population": float(last["population"]),
                }
            )
    return pd.DataFrame.from_records(rows)


def test_service_contract_exposes_health_info_and_config_schema(tmp_path, monkeypatch):
    monkeypatch.setenv("DATABASE_URL", f"sqlite+aiosqlite:///{tmp_path / 'chapkit.db'}")
    application = create_app()

    with TestClient(application) as client:
        health = client.get("/health")
        info = client.get("/api/v1/info")
        schema = client.get("/api/v1/configs/$schema")

    assert health.status_code == 200
    assert info.status_code == 200
    assert info.json()["id"] == "chap-disease-forecasting"
    assert info.json()["period_type"] == "weekly"
    assert schema.status_code == 200
    engine_schema = schema.json()["properties"]["engine"]
    assert engine_schema["enum"] == ["xgboost", "lightgbm", "auto"]


def _small_config(engine: str) -> DiseaseModelConfig:
    return DiseaseModelConfig(
        engine=engine,
        n_estimators=10,
        n_threads=1,
        selection_backtest_splits=2,
        selection_min_train_weeks=26,
        selection_min_observations=20,
        prediction_samples=10,
        minimum_residuals_per_horizon=10,
    )


@pytest.mark.asyncio
async def test_callbacks_train_real_model_and_return_chap_samples(tmp_path, monkeypatch):
    # CHAPKit copies the working directory into every workspace zip, so the
    # callbacks must not write model files under it.
    monkeypatch.chdir(tmp_path)
    history = _small_history(n_locations=6)
    config = _small_config("xgboost")

    descriptor = await on_train(config, DataFrame.from_pandas(history))
    # CHAPKit persists the training result with pickle and reloads it for predict.
    restored = pickle.loads(pickle.dumps(descriptor))  # noqa: S301 - self-produced bytes
    prediction = await on_predict(
        config,
        restored,
        DataFrame.from_pandas(history),
        DataFrame.from_pandas(_future_from(history)),
    )
    output = prediction.to_pandas()

    assert list(tmp_path.iterdir()) == []
    assert descriptor["selection"]["policy"] == "manual"
    assert descriptor["models"].keys() == {"xgboost"}
    assert descriptor["uncertainty"]["calibrated"] is False
    assert len(output) == 18
    sample_columns = [column for column in output.columns if column.startswith("sample_")]
    assert sample_columns == [f"sample_{index}" for index in range(10)]
    assert output[sample_columns].notna().all().all()
    assert (output[sample_columns] >= 0).all().all()


@pytest.mark.asyncio
async def test_auto_engine_trains_both_and_records_selection():
    history = _small_history(n_locations=6)
    descriptor = await on_train(_small_config("auto"), DataFrame.from_pandas(history))

    selection = descriptor["selection"]
    assert descriptor["models"].keys() == {"xgboost", "lightgbm"}
    assert selection["policy"] == "auto_select"
    assert selection["reason"] in {
        "lowest eligible historical out-of-sample MAE",
        "incumbent retained to avoid a switch below the hysteresis margin",
    }
    assert {score["model_name"] for score in selection["scores"]} == {"xgboost", "lightgbm"}


@pytest.mark.asyncio
async def test_auto_engine_retains_champion_when_evidence_is_insufficient():
    history = _small_history(n_locations=2)
    config = _small_config("auto").model_copy(update={"champion": "lightgbm"})

    descriptor = await on_train(config, DataFrame.from_pandas(history))
    prediction = await on_predict(
        config,
        descriptor,
        DataFrame.from_pandas(history),
        DataFrame.from_pandas(_future_from(history)),
    )

    assert descriptor["selection"]["selected_models"] == ["lightgbm"]
    assert "insufficient historical out-of-sample evidence" in descriptor["selection"]["reason"]
    assert len(prediction.to_pandas()) == 6


@pytest.mark.asyncio
async def test_training_does_not_block_the_event_loop():
    # /health and the ServiceKit keepalive share the loop that awaits on_train;
    # Core drops a service whose keepalive is silent for 30 seconds.
    history = DataFrame.from_pandas(_small_history())
    done = asyncio.Event()
    ticks = 0

    async def ticker() -> None:
        nonlocal ticks
        while not done.is_set():
            await asyncio.sleep(0.01)
            if not done.is_set():
                ticks += 1

    async def train() -> None:
        await on_train(_small_config("xgboost"), history)
        done.set()

    await asyncio.gather(ticker(), train())

    assert ticks >= 3


@pytest.mark.asyncio
async def test_training_uses_chap_polygons_for_neighbour_features():
    config_data = SyntheticConfig(
        n_locations=6, n_weeks=36, missing_rate=0.0, short_history_fraction=0.0, seed=71
    )
    history = generate_synthetic_history(config_data)
    geo = FeatureCollection.model_validate(synthetic_geojson(config_data))

    descriptor = await on_train(_small_config("xgboost"), DataFrame.from_pandas(history), geo)
    # CHAP sends polygons again at predict time, but the graph stored at training suffices.
    prediction = await on_predict(
        _small_config("xgboost"),
        descriptor,
        DataFrame.from_pandas(history),
        DataFrame.from_pandas(_future_from(history)),
    )

    assert descriptor["spatial"]["locations_with_neighbours"] == 6
    assert len(prediction.to_pandas()) == 18


@pytest.mark.asyncio
async def test_predict_beyond_trained_horizon_asks_for_retraining():
    history = _small_history(n_locations=2)
    descriptor = await on_train(_small_config("xgboost"), DataFrame.from_pandas(history))
    future = _future_from(history)
    last = future.groupby("location").tail(1).copy()
    last["time_period"] = last["time_period"].map(lambda period: add_iso_weeks(period, 1))

    with pytest.raises(ValueError, match="trained for 3 week"):
        await on_predict(
            _small_config("xgboost"),
            descriptor,
            DataFrame.from_pandas(history),
            DataFrame.from_pandas(pd.concat([future, last], ignore_index=True)),
        )


@pytest.mark.asyncio
async def test_predict_rejects_descriptor_from_previous_format():
    history = DataFrame.from_pandas(_small_history())
    legacy = {"format_version": 1, "service_id": "chap-disease-forecasting", "artifacts": {}}

    with pytest.raises(ValueError, match="retrain"):
        await on_predict(_small_config("xgboost"), legacy, history, history)


def test_values_sent_to_chap_never_need_exponent_notation():
    # DHIS2 rejected a whole prediction import over one value, 6.584875126557921e-7
    # (E8122 value_not_numeric): JavaScript writes numbers below 1e-6 as "6.58e-7".
    from chap_disease_forecasting.chapkit_adapter.service import _align_to_future

    future = pd.DataFrame({"location": ["A", "B", "C"], "time_period": ["2026-W40"] * 3})
    predictions = pd.DataFrame(
        {
            "location": ["A", "B", "C"],
            "time_period": ["2026-W40"] * 3,
            "sample_0": [6.584875126557921e-7, 0.004, 12.3456],
            "sample_1": [0.0049, 3.333333, 1e-12],
        }
    )
    output = _align_to_future(future, predictions)

    assert output["sample_0"].tolist() == [0.0, 0.0, 12.35]
    assert output["sample_1"].tolist() == [0.0, 3.33, 0.0]
    values = output[["sample_0", "sample_1"]].to_numpy().ravel()
    assert not ((values > 0) & (values < 0.01)).any()


@pytest.mark.asyncio
@pytest.mark.parametrize("engine", ["xgboost", "lightgbm"])
async def test_case_free_zones_yield_no_quantile_dhis2_would_reject(engine):
    # Zones without any case get near-zero forecasts; before 0.4.1 the log-scale
    # samples around them reached 1e-7, and so did the quantiles CHAP computes
    # (np.quantile at the Modeling App's 0.1/0.25/0.5/0.75/0.9) for DHIS2.
    config_data = SyntheticConfig(
        n_locations=12, n_weeks=80, disease="cholera", missing_rate=0.0, seed=11
    )
    history = generate_synthetic_history(config_data)
    case_free = sorted(history["location"].unique())[:4]
    history.loc[history["location"].isin(case_free), "disease_cases"] = 0.0
    config = _small_config(engine).model_copy(update={"prediction_periods": 3})

    descriptor = await on_train(config, DataFrame.from_pandas(history))
    output = (
        await on_predict(
            config,
            descriptor,
            DataFrame.from_pandas(history),
            DataFrame.from_pandas(_future_from(history)),
        )
    ).to_pandas()

    samples = output[[c for c in output.columns if c.startswith("sample_")]].to_numpy(float)
    quantiles = np.quantile(samples, [0.1, 0.25, 0.5, 0.75, 0.9], axis=1)
    assert not ((quantiles > 0) & (quantiles < 1e-6)).any()
    assert not ((samples > 0) & (samples < 0.01)).any()


@pytest.mark.asyncio
@pytest.mark.parametrize("column", ["rainfall", "mean_temperature", "population"])
async def test_missing_required_column_is_rejected_before_training(column):
    config = _small_config("xgboost")
    history = _small_history()
    incomplete = DataFrame.from_pandas(history.drop(columns=[column]))

    with pytest.raises(DataValidationError, match=f"missing required column.*{column}"):
        await on_train(config, incomplete)
    diagnostics = await on_validate_train(config, incomplete)
    assert [item.code for item in diagnostics] == ["invalid_weekly_history"]

    descriptor = await on_train(config, DataFrame.from_pandas(history))
    with pytest.raises(DataValidationError, match=f"missing required column.*{column}"):
        await on_predict(
            config, descriptor, incomplete, DataFrame.from_pandas(_future_from(history))
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("engine", ["xgboost", "lightgbm"])
async def test_one_late_location_does_not_fail_the_whole_prediction(engine):
    # Before 0.4.2 one location ending a week early failed every location with
    # "no forecast produced for future rows".
    history = _small_history(n_locations=6)
    future = _future_from(history)
    late = sorted(history["location"].unique())[0]
    last_weeks = sorted(history["time_period"].unique())[-2:]
    history = history[~(history["location"].eq(late) & history["time_period"].isin(last_weeks))]
    config = _small_config(engine)

    descriptor = await on_train(config, DataFrame.from_pandas(history))
    output = (
        await on_predict(
            config, descriptor, DataFrame.from_pandas(history), DataFrame.from_pandas(future)
        )
    ).to_pandas()

    assert len(output) == len(future) == 18
    samples = output[[column for column in output if column.startswith("sample_")]]
    assert samples.shape[1] == 10
    assert np.isfinite(samples.to_numpy(dtype=float)).all()
    codes = [
        item.code
        for item in (
            await on_validate_train(config, DataFrame.from_pandas(history))
            + await on_validate_predict(
                config, DataFrame.from_pandas(history), DataFrame.from_pandas(future)
            )
        )
    ]
    assert codes.count("late_location_history") == 2


@pytest.mark.asyncio
async def test_covariate_without_any_value_is_reported():
    history = _small_history().assign(rainfall=np.nan)
    diagnostics = await on_validate_train(_small_config("xgboost"), DataFrame.from_pandas(history))
    assert "required_covariate_empty" in [item.code for item in diagnostics]


@pytest.mark.parametrize(
    ("configured", "granted", "expected"),
    [(0, "4", 4), (0, "4,2", 4), (0, None, 1), (0, "auto", 1), (0, "64", 12), (2, "4", 2)],
)
def test_threads_follow_the_container_unless_configured(monkeypatch, configured, granted, expected):
    monkeypatch.delenv("OMP_NUM_THREADS", raising=False)
    if granted is not None:
        monkeypatch.setenv("OMP_NUM_THREADS", granted)
    assert _thread_count(DiseaseModelConfig(n_threads=configured)) == expected


def test_configuration_schema_does_not_depend_on_the_environment(monkeypatch):
    # CHAP stores the schema with the template: it must be the same everywhere.
    schemas = []
    for granted in ("1", "8"):
        monkeypatch.setenv("OMP_NUM_THREADS", granted)
        schemas.append(DiseaseModelConfig.model_json_schema())
    assert schemas[0] == schemas[1]
