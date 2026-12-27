# Security policy

## Supported versions

Only the latest release receives security fixes. It is the version under
`channels.stable` in the
[marketplace entry](marketplace/models/chap_disease_forecasting.yaml).

## Report a vulnerability

Do not open a public issue. Use GitHub's private form instead:
[report a vulnerability](https://github.com/HISP-RDC/chap_disease_forecasting/security/advisories/new).
If you cannot use it, write to the maintainer address listed under `maintainers`
in the marketplace entry.

Include the version, what an attacker could do, and the steps to reproduce it on
synthetic data. Never send surveillance data, tokens or `.env` files.

A vulnerability in CHAP Core or chapkit should go to
[those projects](https://github.com/dhis2-chap).

## What the service expects from its environment

These are known properties, not vulnerabilities:

- **The API has no authentication of its own.** Keep it on CHAP's internal Docker
  network and never publish its port.
- **chapkit stores training results as Python pickles.** Loading a pickle can run
  code, so never import a database or an artifact from a source you do not
  control. The models inside are also checked against their SHA-256.

[docs/OPERATIONS.md](docs/OPERATIONS.md#security) lists the other safeguards.

## Known advisory without a fix

CI audits the locked dependencies and fails on any known vulnerability, with one
exception. CVE-2026-92786 affects LightGBM up to 4.7.0, which has no fixed
release yet. It needs a crafted model file and a SHAP prediction. This service
never computes SHAP values and loads only the models it trained itself. The
exception will be removed once a fixed LightGBM is available.
