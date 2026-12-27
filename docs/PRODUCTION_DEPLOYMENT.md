# Production deployment runbook

How to add the `chap-disease-forecasting` service to a CHAP deployment that is
already running, check it, and scale up to national data. It changes nothing in
CHAP Core, its worker, PostgreSQL or Valkey.

CHAP 2.4.0 supports two installation paths, compared in the README
([Deploy in CHAP](../README.md#deploy-in-chap)). Use one, never both: they
register the same service id.

- **A. `chap-admin` and the marketplace entry (recommended).** This path has
  been used on a live CHAP 2.4.0.
- **B. The Compose overlay `compose.chap-disease-forecasting.yml`.** The merged
  Compose configuration has been validated against the CHAP 2.4.0 files, but
  this path has not been run on a live server yet.

Backups, incidents and security are in [OPERATIONS.md](OPERATIONS.md).

## 1. Before you start

Do not continue until all of these are true:

1. The server is `x86_64` (`uname -m`). CI publishes `linux/amd64` images only.
2. CHAP Core is 2.4.0. For another version, read
   [compatibility-matrix.md](compatibility-matrix.md) first.
3. You know the Compose project name and the exact list of `-f` files used to
   run CHAP, including your own overlays.
4. You have a PostgreSQL backup of CHAP that you know how to restore.
5. The release you want is pinned in
   `marketplace/models/chap_disease_forecasting.yaml` (path A), or you have its
   image digest from the CI job summary (path B).

## 2. Read-only diagnostics

From the directory that contains `compose.ghcr.yml`:

```bash
FILES=(-f compose.ghcr.yml)          # add each of your overlays, in order
CHAP=http://127.0.0.1:8000
AUTH=()                              # if CHAP_API_TOKEN is set:
                                     # AUTH=(-H "Authorization: Bearer $CHAP_API_TOKEN")

uname -m; uname -sr
docker version --format '{{.Server.Version}}'; docker compose version
docker info --format 'CPUs={{.NCPU}} Memory={{.MemTotal}} Root={{.DockerRootDir}}'
free -h; df -hT / /var/lib/docker; swapon --show

docker compose "${FILES[@]}" config --services
docker compose "${FILES[@]}" ps
docker compose "${FILES[@]}" images
docker compose "${FILES[@]}" config --format json | jq -r .name     # project name

curl -fsS "$CHAP/health"
curl -fsS "${AUTH[@]}" "$CHAP/v2/services" | jq '.services[] | {id, url}'
curl -fsS "${AUTH[@]}" "$CHAP/v1/crud/model-templates" \
  | jq '.[] | {id, name, version, healthStatus}'
grep -c '^SERVICEKIT_REGISTRATION_KEY=' .env; grep -c '^CHAP_API_TOKEN=' .env   # presence only
```

Never print `.env`, a container's `.Config.Env`, or `docker compose config`
without `--quiet` or a filter: they contain secrets.

Check the networks. In the standard 2.4.0 setup, `chap` is on `default` and
`backend`, and PostgreSQL and Valkey are on `backend` only:

```bash
docker compose "${FILES[@]}" config --format json \
  | jq '.services | to_entries[] | {service: .key, networks: ((.value.networks // {}) | keys)}'
```

If `CHAP_API_TOKEN` is set, the service needs a registration key. Without one,
registration gets 401 and `chap-admin` rolls the installation back. Set it up
now, following [Authentication](../README.md#authentication) in the README.

## 3A. Install with `chap-admin`

```bash
uv tool install chap-core==2.4.0 --python 3.13       # same version as CHAP Core
export CHAP_MARKETPLACE_URL=https://raw.githubusercontent.com/HISP-RDC/chap_disease_forecasting/main/marketplace
# Only if CHAP sets a token; chap-admin does not read .env:
# export CHAP_API_TOKEN="$(grep '^CHAP_API_TOKEN=' .env | cut -d= -f2-)"

# Repeat --compose-file for each of your overlays, in the same order as FILES
chap-admin install chap_disease_forecasting --compose-file compose.ghcr.yml --accept-risk
```

A server without access to GitHub can serve the registry from a local clone, as
the README shows. If the image, the startup, the registration or the commit
check fails, `chap-admin` removes the service and does not write
`compose.marketplace.yml`.

After a successful installation, **every** Compose command for this deployment
must include `-f compose.marketplace.yml`. Without it, Compose no longer knows
the service.

Then add resource limits to `marketplace-chap-disease-forecasting` in
`compose.marketplace.yml` (later `chap-admin update` runs keep them):

```yaml
cpus: "4.0"
mem_limit: 16g
pids_limit: 512
environment:
  OMP_NUM_THREADS: "4"
  MALLOC_ARENA_MAX: "2"
logging:
  driver: json-file
  options: { max-size: 20m, max-file: "5" }
```

and recreate that service only:

```bash
FILES+=(-f compose.marketplace.yml)
docker compose "${FILES[@]}" config --quiet
docker compose "${FILES[@]}" up -d --no-deps marketplace-chap-disease-forecasting
```

`chap-admin` has already created the three configured models. Go to section 4.

## 3B. Install with the Compose overlay

```bash
git clone https://github.com/HISP-RDC/chap_disease_forecasting.git ~/chap-disease-forecasting
cp ~/chap-disease-forecasting/compose.chap-disease-forecasting.yml .
cat ~/chap-disease-forecasting/deploy/runtime.env.example >> .env
${EDITOR:-vi} .env    # DISEASE_FORECASTING_IMAGE=ghcr.io/hisp-rdc/chap_disease_forecasting@sha256:<digest>

FILES+=(-f compose.chap-disease-forecasting.yml)
docker compose "${FILES[@]}" config --quiet
docker compose "${FILES[@]}" pull chap-disease-forecasting
docker compose "${FILES[@]}" up -d --no-deps chap-disease-forecasting
```

Registration creates the template only. Create the three configured models with
the API calls in the README
([With the Compose overlay](../README.md#b-with-the-compose-overlay)).

## 4. Verify

```bash
SERVICE=marketplace-chap-disease-forecasting     # path B: chap-disease-forecasting
CID=$(docker compose "${FILES[@]}" ps -q "$SERVICE"); test -n "$CID"

docker inspect "$CID" --format 'status={{.State.Status}} health={{.State.Health.Status}} user={{.Config.User}} ro={{.HostConfig.ReadonlyRootfs}} privileged={{.HostConfig.Privileged}}'
docker inspect "$CID" --format '{{json .NetworkSettings.Ports}}'          # no host binding
docker inspect "$CID" --format '{{range $n, $_ := .NetworkSettings.Networks}}{{println $n}}{{end}}'  # <project>_default only
docker compose "${FILES[@]}" logs --tail=200 "$SERVICE" | grep -E 'registration|keepalive|service_start'

curl -fsS "${AUTH[@]}" "$CHAP/v2/services" | jq '.services[] | select(.id == "chap-disease-forecasting")'
curl -fsS "${AUTH[@]}" "$CHAP/v1/crud/model-templates" \
  | jq '.[] | select(.name == "chap-disease-forecasting") | {id, version, healthStatus}'
curl -fsS "${AUTH[@]}" "$CHAP/v1/crud/configured-models" | jq -r '.[].name' | grep chap-disease-forecasting
```

Expected:

- the service is listed, and its template has `healthStatus` `live`;
- the three configured models exist. The third is
  `chap-disease-forecasting:best_of_both` with path A, and
  `chap-disease-forecasting:auto` with the README's path B loop.

Then refresh the model list in the DHIS2 Modeling App and run a small backtest
with each model. The service logs must show `disease_models_trained`, then
`disease_predictions_created` with the selected engine and `used_fallback`.

## 5. Scale up in steps

For each step, record the CHAP job id, image digest or commit, configured
model, zones and weeks, splits, horizon, duration, peak memory, CPU and errors.
Move to the next step only after the current one succeeds.

| Step | Purpose | Must hold |
|---|---|---|
| 10 zones | contract and complete flow | every horizon returned, values finite and non-negative, no zone lost, service healthy |
| 100 zones, full history | resources | 7 splits, no error, below the Compose limits |
| all zones, full history | target capacity | 7 splits, every zone covered, no OOM or restart, registration stable |

Timing references:

- One train and one predict call at 514 zones, outside CHAP: see the table in
  [Operate it](../README.md#operate-it).
- A complete CHAP backtest: version 0.3 took 13 min 24 s for 519 zones and 196
  weeks, with 7 splits, horizon 3 and Best of both, on a live CHAP 2.4.0.

A CPU limit alone does not make training faster. Each engine uses the number of
threads in the container's `OMP_NUM_THREADS`, or one thread if it is not set, so
keep that variable equal to the CPU limit. The `n_threads` option of a
configured model overrides it. The number of threads used appears in the
`disease_models_trained` log event.

To measure on your own server, run this while the service is idle, because it
shares the service's CPU and memory:

```bash
docker compose "${FILES[@]}" exec -T "$SERVICE" \
  chap-disease-benchmark --zones 514 --engine auto --through-service --n-estimators 120 --threads 4
```

Watch each step:

```bash
docker stats --no-stream "$CID"
docker inspect "$CID" --format 'oom={{.State.OOMKilled}} restarts={{.RestartCount}} health={{.State.Health.Status}}'
docker compose "${FILES[@]}" logs --since=30m "$SERVICE" | grep -E 'error|keepalive.ping_failed|fallback'
curl -fsS "${AUTH[@]}" "$CHAP/v2/services" | jq '.services[].id'
```

Occasional `keepalive.ping_failed` events happen when CHAP's single web worker
is busy; the service registers again by itself. If the service stays absent
from `/v2/services`, stop and investigate before the next step.

## 6. Update and roll back

**Path A.** Once the new release is pinned in the registry:

```bash
chap-admin update chap_disease_forecasting --compose-file compose.ghcr.yml --accept-risk
```

If the new container does not start or register, `chap-admin` restores the
previous one. To leave a release that works but forecasts badly, serve a copy
of the registry in which `channels.stable` is the previous version, and run
`update` again. Earlier template versions and their backtests stay in CHAP.

**Path B.** Back up the volume ([OPERATIONS.md](OPERATIONS.md#back-up-and-restore)),
change `DISEASE_FORECASTING_IMAGE`, then run `config --quiet`, `pull` and
`up -d --no-deps chap-disease-forecasting`. To roll back, put the previous
digest back and run the same commands.

In both cases, a release that changes the training descriptor format (2 before
0.4.0, 3 since) requires retraining. The service refuses an older artifact with
an explicit message. After any change, check health, registration, the
configured models and one prediction.

Moving from the older `chap-malaria-forecasting` service is described in the
README ([Migrating](../README.md#migrating-from-chap-malaria-forecasting)). To
compare the two on the same zones and splits, use `deploy/compare_backtests.py`.

**Never run** `docker compose down -v` or `chap-admin uninstall --delete-data`,
and never delete the CHAP, PostgreSQL, Valkey or model volumes.
