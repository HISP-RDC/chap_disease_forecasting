from __future__ import annotations

import importlib.util
import random
import urllib.error
import urllib.parse
from email.message import Message
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from chap_disease_forecasting.evaluation import empirical_crps

ROOT = Path(__file__).resolve().parents[2]


def _module() -> Any:
    spec = importlib.util.spec_from_file_location(
        "compare_backtests", ROOT / "deploy" / "compare_backtests.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _backtest(
    spread: float, bias: float, truth: dict[tuple[str, str], float]
) -> list[dict[str, Any]]:
    """Rows as CHAP's evaluation-entry returns them; the split is the first forecast week."""
    rng = random.Random(int(spread * 10 + bias))  # noqa: S311
    return [
        {
            "orgUnit": zone,
            "period": period,
            "splitPeriod": "2026W31",
            "quantile": quantile,
            "value": max(0.0, rng.gauss(value + bias, spread)),
        }
        for (zone, period), value in truth.items()
        for quantile in range(100)
    ]


def _truth() -> dict[tuple[str, str], float]:
    rng = random.Random(1)  # noqa: S311
    return {
        (f"Z{zone:02d}", f"2026W{week}"): float(rng.randint(0, 40))
        for zone in range(30)
        for week in (31, 32, 33)
    }


def test_crps_matches_the_library_and_periods_order_across_years() -> None:
    module = _module()
    samples = [0.0, 1.0, 4.0, 9.0, 2.5]
    assert module.crps(samples, 3.0) == pytest.approx(empirical_crps([3.0], np.array([samples])))
    # 2026 has 53 ISO weeks, 2025 has 52.
    assert module.week_index("2027W01") - module.week_index("2026W53") == 1
    assert module.week_index("2026W01") - module.week_index("2025W52") == 1
    assert module.week_index("2026-W05") == module.week_index("2026W5")


def test_sign_test_values() -> None:
    module = _module()
    assert module.sign_test(10, 10) == pytest.approx(1.0)
    assert module.sign_test(9, 1) == pytest.approx(0.021484375)
    assert module.sign_test(0, 0) == 1.0


def test_a_clearly_better_backtest_is_detected() -> None:
    module = _module()
    truth = _truth()
    observed = {"data": [{"ou": z, "pe": p, "value": v} for (z, p), v in truth.items()]}
    good = module.forecasts_by_key(_backtest(2.0, 0.0, truth))
    poor = module.forecasts_by_key(_backtest(15.0, 8.0, truth))
    result = module.compare(good, poor, module.observed_by_key(observed), resamples=300)
    low, high = result["crps_ratio_ci95"]
    assert result["matched_forecasts"] == 90 and result["zones"] == 30
    assert high < 1.0 and low > 0.0
    assert result["zones_won"][0] > 25 and result["sign_test_p"] < 0.001
    assert set(result["crps_by_horizon"]) == {1, 2, 3}
    assert "95% CI" in module.report(result, ("good", "poor"))


def test_equivalent_backtests_are_not_declared_different() -> None:
    module = _module()
    truth = _truth()
    observed = module.observed_by_key(
        {"data": [{"ou": z, "pe": p, "value": v} for (z, p), v in truth.items()]}
    )
    first = module.forecasts_by_key(_backtest(5.0, 0.0, truth))
    second = module.forecasts_by_key(_backtest(5.0, 0.0, truth))
    low, high = module.compare(first, second, observed, resamples=300)["crps_ratio_ci95"]
    assert low <= 1.0 <= high


def test_forecasts_are_read_split_by_split_from_the_quantile_endpoint(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    module = _module()
    truth = _truth()
    calls: list[str] = []

    def fake_get(url: str, token: str | None) -> Any:
        assert token == "secret"  # noqa: S105
        calls.append(url)
        parts = urllib.parse.urlsplit(url)
        if parts.path.endswith("/info"):
            return {"modelId": parts.path.split("/")[-2], "splitPeriods": ["2026W32", "2026W31"]}
        if parts.path == "/v1/analytics/evaluation-entry":
            query = urllib.parse.parse_qs(parts.query)
            assert len(query["quantiles"]) == 100
            good = query["backtestId"] == ["71"]
            rows = _backtest(2.0 if good else 15.0, 0.0 if good else 8.0, truth)
            return rows if query["splitPeriod"] == ["2026W31"] else []
        assert parts.path.startswith("/v1/analytics/actual-cases/")
        return {"data": [{"ou": z, "pe": p, "value": v} for (z, p), v in truth.items()]}

    monkeypatch.setattr(module, "_get", fake_get)
    monkeypatch.setenv("CHAP_API_TOKEN", "secret")
    assert module.main(["71", "72"]) == 0
    assert "matched forecasts: 90 in 30 zones" in capsys.readouterr().out
    assert not any(url.endswith("/full") for url in calls)  # /full carries no forecast


def test_a_refused_request_is_explained(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    module = _module()

    def refuse(url: str, token: str | None) -> Any:
        raise urllib.error.HTTPError(url, 401, "Unauthorized", Message(), None)

    monkeypatch.setattr(module, "_get", refuse)
    assert module.main(["71", "72"]) == 1
    assert "CHAP_API_TOKEN" in capsys.readouterr().err
