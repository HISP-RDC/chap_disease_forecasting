# Contributing

Bug reports, corrections, new evaluations and code are welcome. Everyone taking
part agrees to follow the [Code of Conduct](CODE_OF_CONDUCT.md).

**Never share surveillance data here.** Issues, pull requests, logs and test
files are public. Do not post case counts, organisation unit names or
identifiers, DHIS2 exports, chapkit databases, tokens or `.env` files. Reproduce
the problem on synthetic data instead, as shown below.

## Report a problem

Open an [issue](https://github.com/HISP-RDC/chap_disease_forecasting/issues)
with:

- the service version and commit, from `/api/v1/info`, and the CHAP Core version;
- the configured model and the options you changed;
- the number of locations and weeks, and the horizon;
- the error message or log event, with any data removed;
- if you can, a `chap-disease-benchmark` command that shows the same problem.

Report a security problem privately, as described in [SECURITY.md](SECURITY.md).

## Set up

You need [uv](https://docs.astral.sh/uv/). CHAP, DHIS2 and Docker are not needed.

```bash
git clone https://github.com/HISP-RDC/chap_disease_forecasting.git
cd chap_disease_forecasting
uv sync --frozen
```

The README describes the
[code layout](README.md#develop-and-release).

## Make a change

1. Discuss a large change in an issue first.
2. Create a branch from `main`.
3. Add a test that fails without your change.
4. Run the checks that CI runs:

   ```bash
   uv run ruff format --check . && uv run ruff check .
   uv run mypy src
   uv run pytest -q
   ```

5. Describe user-visible changes under `Unreleased` in
   [CHANGELOG.md](CHANGELOG.md), and update the documentation. Everything in the
   repository is written in English.
6. Open a pull request that says what changes, why, and how you checked it.

Rules that reviews look for:

- **No look-ahead.** A feature for a forecast made in week `t` uses data up to
  week `t` only.
- **Missing is not zero.** Missing cases stay missing.
- **Nothing silent.** A fallback, a rejected input or a degraded forecast appears
  in the logs or fails with a clear message.
- **chapkit stays at the edge.** Only `chapkit_adapter/` imports it; the
  benchmark's `--through-service` mode is the one exception.
- **Trained models stay readable.** If a change alters what is stored after
  training, increase `DESCRIPTOR_VERSION` and say in the changelog that users
  must retrain.

## Change the model

A change to features, objective, selection or uncertainty needs evidence. Compare
before and after on both synthetic diseases, with at least two seeds:

```bash
uv run chap-disease-compare --disease cholera --zones 100 --weeks 196 --seed 20261025
uv run chap-disease-compare --disease malaria --zones 100 --weeks 196 --seed 20261025
```

Report MAE, CRPS, interval score and coverage, including the runs where the
change does not help. A CHAP backtest on real data is worth more than any
synthetic result: `deploy/compare_backtests.py` compares two of them. Share the
aggregate scores only, and only if the owner of the data agrees.

## License

Contributions are accepted under the project's license, the
[GNU AGPL, version 3 or later](LICENSE).
