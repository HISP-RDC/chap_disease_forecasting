# Changelog

Notable changes to the service, newest first. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

A new version is needed for every change to the model, because CHAP refuses a
different commit under a version it already knows.

## 0.4.3 - 2026-12-27

Forecasts are identical to 0.4.2, and models trained with 0.4.0 to 0.4.2 still
predict.

### Added

- Contribution guide, security policy, code of conduct, changelog and citation
  file.

### Changed

- CHAP shows Ebed Meleck Makoso as author and the HISP RDC Engineering Team as
  organisation. The citation file, the package metadata, the README and the
  marketplace entry say the same, and the copyright line names the author.

### Fixed

- `deploy/compare_backtests.py` works against CHAP 2.4.0: it reads the forecasts
  from the endpoint that returns them, and numbers horizons from 1.
- CI no longer runs on tags, so tagging a release cannot replace its published
  image.

## 0.4.2 - 2026-12-27

Models trained with 0.4.0 or 0.4.1 still predict. On complete data, forecasts are
identical to 0.4.1.

### Fixed

- A request without the `rainfall`, `mean_temperature` or `population` column is
  rejected. The model was trained without those features before.
- One location that ends earlier than the others no longer fails the whole
  prediction. Its absent last weeks count as missing.
- Training uses the CPUs granted to the container: `n_threads` defaults to `0`,
  which follows `OMP_NUM_THREADS`.

### Changed

- Checking a national history is 26 times faster.
- The documentation is in English. Several outdated claims are corrected.

### Removed

- The unused `joblib` and `psutil` dependencies, and two unused classes.

### Security

- Update `dnspython` (CVE-2026-128089) and OpenTelemetry (CVE-2026-126360).

## 0.4.1 - 2026-10-27

### Fixed

- Forecasts are rounded to hundredths of a case. Near-zero values could reach
  DHIS2 in exponent notation, which blocked the import of a whole prediction
  (E8122).

## 0.4.0 - 2026-10-25

The service is now `chap-disease-forecasting`, for malaria and cholera. CHAP sees
it as a new model, not as an update of `chap-malaria-forecasting`; see
[Migrating](README.md#migrating-from-chap-malaria-forecasting).

### Added

- Features from neighbouring locations, when the dataset has polygons.
- Rainfall and temperature of the last observed week, 16-week averages and
  anomalies; case growth and current incidence.
- `chap-disease-compare`, an out-of-sample comparison of model variants, and
  cholera-like synthetic data.

### Changed

- Uncertainty scales with the forecast level.
- Tweedie is the default objective. Poisson remains available.

### Fixed

- The service loses its registration less easily while CHAP is busy: it pings
  more often and waits longer for an answer.

## 0.3.0 - 2026-10-25

### Added

- Forecasts up to 12 weeks ahead, the horizon CHAP uses for weekly predictions
  that set none.

## 0.2.1 - 2026-10-25

### Changed

- Clearer model names and descriptions in the Modeling App. The `auto`
  configuration is now called `best_of_both`.

## 0.2.0 - 2026-10-25

First version: weekly malaria forecasts with XGBoost, LightGBM or automatic
selection between them, as a chapkit service for CHAP Core 2.4.0.
