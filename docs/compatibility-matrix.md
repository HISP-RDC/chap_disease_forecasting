# CHAP Core and chapkit compatibility

What this service relies on in CHAP, with links to the tagged source.

- **Reference target:** CHAP Core `v2.4.0`, commit
  `7c95b2a7df62e32cc19393468ab6b111926655ce`.
- **Sources read:** 2026-10-25. Source links checked again: 2026-12-27.

## Summary

The model is a standalone chapkit service that registers itself with CHAP Core.
It exposes **one service and one model template**, with an `engine` option and
three configured models (XGBoost, LightGBM, Best of both).

| Claim | Evidence |
|---|---|
| Accepted by CHAP Core 2.4.0 | Run on a live instance: installation with `chap-admin`, backtests and predictions from the Modeling App (0.3 on 519 zones, 0.4 on 63 zones) |
| Forecasts can be imported into DHIS2 | Yes since 0.4.1. With 0.4.0, near-zero forecasts could reach DHIS2 in exponent notation, which it rejects (E8122) |
| chapkit 2.4.1 in the service, 2.1.0 in Core | Both tags compared; integration tests replay Core's requests |
| Compose overlay (path B) | Merged configuration validated against the 2.4.0 files; not run on a live server |
| Other CHAP Core versions | Not tested |

## Versions

| Component | What CHAP Core 2.4.0 declares | This service |
|---|---|---|
| Python | `>=3.13,<3.15` ([pyproject](https://github.com/dhis2-chap/chap-core/blob/v2.4.0/pyproject.toml#L1-L6)) | 3.13 |
| chapkit | `>=2.1.0,<3` ([dependency](https://github.com/dhis2-chap/chap-core/blob/v2.4.0/pyproject.toml#L54-L62)), locked to 2.1.0 ([uv.lock](https://github.com/dhis2-chap/chap-core/blob/v2.4.0/uv.lock#L563-L577)) | `>=2.4.1,<3`, locked to 2.4.1 |

The declared range does not guarantee that every future chapkit 2.x works. The
lockfile and the tests decide which version ships.

## Train and predict contract

chapkit's functional runner expects these `async` functions
([runner.py](https://github.com/dhis2-chap/chapkit/blob/v2.1.0/src/chapkit/ml/runner.py#L32-L44),
[Core's own test model](https://github.com/dhis2-chap/chap-core/blob/v2.4.0/tests/fixtures/chapkit_test_model/main.py#L50-L98)):

```python
async def on_train(config, data, geo=None) -> Any: ...


async def on_predict(config, model, historic, future, geo=None) -> DataFrame: ...


async def on_validate_train(config, data, geo=None) -> list[ValidationDiagnostic]: ...


async def on_validate_predict(config, historic, future, geo=None) -> list[ValidationDiagnostic]: ...
```

| Operation | Route | Input | Result |
|---|---|---|---|
| Info | `GET /api/v1/info` | none | identity and capabilities of the template |
| Config schema | `GET /api/v1/configs/$schema` | none | JSON Schema, the source of `userOptions` in Core |
| Create config | `POST /api/v1/configs` | name, options | config id (ULID) used by `$train` |
| Train | `POST /api/v1/ml/$train` | `config_id`, `data`, `run_info`, `geo?` | `job_id` and `artifact_id`; the artifact is ready when the job ends |
| Predict | `POST /api/v1/ml/$predict` | `artifact_id`, `historic`, `future`, `run_info`, `geo?` | same, with a DataFrame artifact |
| Validate | `POST /api/v1/ml/$validate` | `type` is `train` or `predict` | `valid`, `diagnostics[]` |

See the [chapkit schemas](https://github.com/dhis2-chap/chapkit/blob/v2.1.0/src/chapkit/ml/schemas.py#L38-L168)
and Core's client ([routes](https://github.com/dhis2-chap/chap-core/blob/v2.4.0/chap_core/models/chapkit_rest_api_wrapper.py#L148-L201),
[payloads](https://github.com/dhis2-chap/chap-core/blob/v2.4.0/chap_core/models/chapkit_rest_api_wrapper.py#L237-L281)).
Train and predict are asynchronous: HTTP 202 means accepted, not succeeded, and
Core polls the job until it ends.

No call to `$validate` was found in Core 2.4.0, so `on_train` and `on_predict`
repeat the checks that must not be bypassed.

### Input

A DataFrame travels as `columns` and row-oriented `data`
([chapkit DataFrame](https://github.com/dhis2-chap/chapkit/blob/v2.1.0/src/chapkit/data/dataframe.py#L146-L171)).
Core converts `time_period` to text and `NaN` to `null`
([`_prepare_dataframe`](https://github.com/dhis2-chap/chap-core/blob/v2.4.0/chap_core/models/chapkit_rest_api_wrapper.py#L67-L75)):

```json
{
  "columns": ["location", "time_period", "disease_cases"],
  "data": [["OU_1", "2026-W01", 12.0]]
}
```

- **Covariates.** The service declares `rainfall`, `mean_temperature` and
  `population` as required, rejects a request without one of them, and accepts no
  additional ones.
- **Polygons.** `geo` is an optional FeatureCollection. The service declares
  `requires_geo=False` and uses polygons for its neighbour features when CHAP
  sends them.
- **`parent`.** Not a field that chapkit guarantees. The service uses it when
  present.
- **Horizon.** `run_info.prediction_periods` sets it; `prediction_length` is an
  accepted older alias. Core passes the requested horizon through to the model
  ([test](https://github.com/dhis2-chap/chap-core/blob/v2.4.0/tests/integration/test_chapkit_e2e.py#L233-L254))
  and asks for 12 weeks on weekly data when a prediction sets none
  ([`_get_n_periods`](https://github.com/dhis2-chap/chap-core/blob/v2.4.0/chap_core/rest_api/db_worker_functions.py#L294-L297)).
  The service therefore declares 1 to 12 weekly periods.

### Output

Core expects the index columns of `future` plus `sample_0`, `sample_1`, and so
on without a gap, and rejects non-finite values
([`Samples.from_pandas`](https://github.com/dhis2-chap/chap-core/blob/v2.4.0/chap_core/datatypes.py#L321-L354)).
A single `sample_0` is valid
([runner contract](https://github.com/dhis2-chap/chapkit/blob/v2.1.0/docs/guides/shell-runner-contract.md#L104-L114)).

This service adds stricter rules: exactly one row per requested location and
week, non-negative values rounded to two decimals, a fixed seed, and no point
forecast copied into several samples to imitate uncertainty.

### chapkit 2.4.1 in the service, 2.1.0 in Core

Core reads a prediction back with its own chapkit 2.1.0
([client](https://github.com/dhis2-chap/chap-core/blob/v2.4.0/chap_core/models/chapkit_rest_api_wrapper.py#L197-L201)).
chapkit 2.4.1 adds a `schema` to the DataFrame, which 2.1.0 accepts, and both
use the same artifact keys. `tests/integration/test_chapkit_http_lifecycle.py`
replays Core's requests against 2.4.1: flat options, `YYYY-Wnn` periods, `NaN`
as `null`, job polling, polygons, and a restart between train and predict.

## Configurations and identities

These identifiers are easy to confuse:

| Identity | Set by | Stable? |
|---|---|---|
| `MLServiceInfo.id` | this service: `chap-disease-forecasting` | yes |
| `ModelTemplate.id` | Core database (integer) | no, always read it from the API |
| Configured model name | Core: `<template>:<name>` | yes, while both parts stay the same |
| `ConfiguredModel.id` | Core database (integer) | no |
| `config_id`, `artifact_id` | chapkit in the service (ULID) | opaque |

- Registration creates or updates the template but **no configured model**
  ([test](https://github.com/dhis2-chap/chap-core/blob/v2.4.0/tests/integration/rest_api/test_chapkit_self_registration.py#L118-L127)).
  `chap-admin` creates them from the marketplace entry. Otherwise, use
  `POST /v1/crud/configured-models`
  ([body](https://github.com/dhis2-chap/chap-core/blob/v2.4.0/chap_core/rest_api/data_models.py#L381-L393),
  [route](https://github.com/dhis2-chap/chap-core/blob/v2.4.0/chap_core/rest_api/v1/routers/crud.py#L966-L1000)).
- Send the short name (`xgboost`), not the full one: Core adds the template name
  ([source](https://github.com/dhis2-chap/chap-core/blob/v2.4.0/chap_core/database/database.py#L238-L268)).
- Core validates options against the template's `userOptions` and refuses
  unknown ones
  ([source](https://github.com/dhis2-chap/chap-core/blob/v2.4.0/chap_core/database/model_templates_and_config_tables.py#L275-L286)).
  It also checks that the service stored exactly the options it was sent.
- Core does not accept a different commit under an already registered version:
  every model change needs a new `MLServiceInfo.version`.

## Artifacts and state

| Topic | What chapkit does | What this service does |
|---|---|---|
| Training artifact | Pickles the object returned by `on_train` ([source](https://github.com/dhis2-chap/chapkit/blob/v2.1.0/src/chapkit/ml/runner.py#L406-L435)) | Returns a plain `dict` (descriptor format 3) that embeds native XGBoost JSON and LightGBM text with SHA-256 checksums |
| Prediction artifact | Stores the DataFrame, and an archived workspace for debugging | Nothing more |
| Working directory | 2.4.1 copies it into every workspace, except databases, virtual environments and caches | Writes nothing there except the database |
| Database | SQLite at `DATABASE_URL` ([template](https://github.com/dhis2-chap/chapkit/blob/v2.1.0/src/chapkit/cli/templates/main.py.jinja2#L238-L258)) | `/work/data/chapkit.db` on its own volume, its only state |
| Callbacks | 2.4.1 awaits them on the event loop that also serves `/health` and the keepalive, one job at a time | Heavy work runs in a thread, so the registration stays alive |

An artifact written in an older descriptor format is refused with a message
asking to retrain. Loading a pickle can run code, so keep the volume private
and never import artifacts from an untrusted source.

## Registration and authentication

| Variable | Role |
|---|---|
| `SERVICEKIT_ORCHESTRATOR_URL` | turns on self-registration, usually `http://chap:8000/v2/services/$register` (`$$register` in a Compose file) |
| `SERVICEKIT_REGISTRATION_KEY` | sent as `X-Service-Key`; required when Core sets `CHAP_API_TOKEN` |
| `SERVICEKIT_HOST`, `SERVICEKIT_PORT` | address announced to Core; optional, port 8000 by default |
| `DATABASE_URL` | the service's SQLite database |
| `GIT_REVISION` | build commit, reported by `/api/v1/info` |
| `CHAP_API_TOKEN` | Core's general bearer token |

The ServiceKit variables are described in chapkit's
[deployment guide](https://github.com/dhis2-chap/chapkit/blob/v2.1.0/docs/guides/deploying-to-chap-core.md#L45-L63).
Core accepts the registration key on `/v2/services` only, and keeps `/health`,
`/health/ready` and `/system/info` public
([settings](https://github.com/dhis2-chap/chap-core/blob/v2.4.0/chap_core/rest_api/auth.py#L23-L43),
[rules](https://github.com/dhis2-chap/chap-core/blob/v2.4.0/chap_core/rest_api/auth.py#L86-L131)).
The README explains the [two ways to set the key](../README.md#authentication).

A registration expires after 30 seconds without a ping
([orchestrator](https://github.com/dhis2-chap/chap-core/blob/v2.4.0/chap_core/rest_api/services/orchestrator.py#L28-L59)).
The service pings every 5 seconds. A healthy container that is missing from
`GET /v2/services` points to a wrong URL, network, key or keepalive.

A model appears in the Modeling App only when each of these holds, in order:

1. `GET <service>/health` answers 200.
2. `GET <service>/api/v1/info` shows the expected id, version and commit.
3. `GET <core>/v2/services` lists the service with a URL that Core can reach.
4. `GET <core>/v1/crud/model-templates` lists the template, without
   `revision_mismatch`.
5. `GET <core>/v1/crud/configured-models` lists the configured models with
   `healthStatus` `live`; the Modeling App's list comes from this route
   ([source](https://github.com/dhis2-chap/chap-core/blob/v2.4.0/chap_core/rest_api/v1/routers/crud.py#L912-L938)).

## `chap-admin` and the marketplace entry

Sources: [`marketplace.py`](https://github.com/dhis2-chap/chap-core/blob/v2.4.0/chap_core/cli_endpoints/marketplace.py),
[`model_marketplace.py`](https://github.com/dhis2-chap/chap-core/blob/v2.4.0/chap_core/services/model_marketplace.py),
[Running your own model](https://github.com/dhis2-chap/chap-core/blob/v2.4.0/docs/modeling-app/running-your-own-model.md).

| `chap-admin` rule | In this repository |
|---|---|
| Registry with `schema_version: 2`; `CHAP_MARKETPLACE_URL` overrides its address | `marketplace/registry.yaml` |
| `service_id` is `id` with `_` replaced by `-` | `chap_disease_forecasting` and `chap-disease-forecasting` |
| Installs only `channels.stable`, with `status: verified` | written by `deploy/pin_release.py` |
| `image_tag` is `sha-` plus at least 7 characters of the commit | published by CI |
| The running service must report `git_revision` equal to the pinned commit | set at build time by CI |
| One configured model per `configurations` entry | `xgboost`, `lightgbm`, `best_of_both` |
| `--accept-risk` is required for a registry other than the official one | documented in the README |
| A failed update restores the previous service | automatic |

`tests/contracts/test_marketplace_entry.py` reproduces the identity, pinning and
configuration rules.

In the 2.4.0 Compose file, `chap` and `worker` are on `default` and `backend`,
and PostgreSQL and Valkey on `backend` only. Model services stay on `default`
([compose.ghcr.yml](https://github.com/dhis2-chap/chap-core/blob/v2.4.0/compose.ghcr.yml)).

## What to check again for another CHAP version

- The chapkit range that Core declares, and the version it locks.
- The `/v2/services` routes, which the
  [official documentation](https://chap.dhis2.org/chap-modeling-platform/webapi/service-registration/)
  presents as experimental.
- The whole test suite, then registration, a backtest and a prediction for each
  configuration on a staging instance.
- That a model trained before a restart can still predict after it.

A software contract says nothing about forecast quality. For that, see
[MODEL_IMPROVEMENTS.md](MODEL_IMPROVEMENTS.md).
