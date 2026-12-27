# Operations and security

For a service already installed with one of the two paths of the
[production deployment runbook](PRODUCTION_DEPLOYMENT.md). The commands below
use these variables, set from the CHAP deployment directory:

```bash
FILES=(-f compose.ghcr.yml -f compose.marketplace.yml)   # add your overlays; path B: compose.chap-disease-forecasting.yml
SERVICE=marketplace-chap-disease-forecasting             # path B: chap-disease-forecasting
PROJECT=$(docker compose "${FILES[@]}" config --format json | jq -r .name)
MODEL_VOLUME="${PROJECT}_${SERVICE}-data"                # check with: docker volume ls
CID=$(docker compose "${FILES[@]}" ps -q "$SERVICE")
```

## Monitor

`/metrics` (Prometheus) is reachable only on the internal Docker network. Do
not publish a port to collect it. Follow these structured log events:

| Event | Meaning |
|---|---|
| `disease_models_trained` | engines trained, selected model, whether uncertainty is available |
| `late_locations_padded` | some locations end before the last week of the dataset; their absent weeks count as missing |
| `required_covariates_empty` | rainfall, temperature or population has no value at all in the dataset |
| `model_backtest_failed`, `model_training_failed` | no evidence for an engine, or the engine is unavailable |
| `uncertainty_unavailable` | too few errors: the forecast has a single sample |
| `disease_predictions_created` | requested and selected model, `used_fallback` and its reason |
| `primary_artifact_unavailable` | the selected model could not be loaded; a fallback is used |
| `keepalive.ping_failed`, `keepalive.re_registered` | health of the registration with CHAP |

Treat these as blocking: any out-of-memory kill, a non-finite output, a lost
zone, an unexplained fallback, or a lasting absence from `/v2/services`. Set
duration and memory thresholds from your own measurements at each scale-up step.

Read-only checks:

```bash
docker compose "${FILES[@]}" ps "$SERVICE"
docker stats --no-stream "$CID"
docker inspect "$CID" --format 'oom={{.State.OOMKilled}} restarts={{.RestartCount}} health={{.State.Health.Status}}'
docker system df -v | grep -E "VOLUME NAME|${SERVICE}"
docker compose "${FILES[@]}" logs --since=15m --tail=500 "$SERVICE"
```

The service runs one chapkit job at a time, because of SQLite. The Celery queue
belongs to CHAP Core and its worker, not to this service.

## Back up and restore

The service's volume holds one thing: the chapkit SQLite database
(`/work/data/chapkit.db`), with configurations, training artifacts (native
models with their SHA-256 checksums) and predictions. Stop only the model
service to get a consistent copy; CHAP, PostgreSQL and Valkey keep running.

```bash
BACKUP_HELPER_IMAGE='docker.io/library/alpine:3.22@sha256:dc92f017beea8e7f43263073d717f7bc011228c95d5312e440deb4d035bb4eec'
BACKUP_DIR=/srv/backups/chap-disease        # choose your own location
BACKUP_NAME="chap-disease-$(date -u +%Y%m%dT%H%M%SZ).tar.gz"
sudo install -d -m 0750 "$BACKUP_DIR"

docker compose "${FILES[@]}" stop --timeout 90 "$SERVICE"
docker run --rm --read-only --network none \
  --mount type=volume,src="$MODEL_VOLUME",dst=/source,readonly \
  --mount type=bind,src="$BACKUP_DIR",dst=/backup \
  "$BACKUP_HELPER_IMAGE" tar -C /source -czf "/backup/$BACKUP_NAME" .
sudo sh -c "cd '$BACKUP_DIR' && sha256sum '$BACKUP_NAME' > '$BACKUP_NAME.sha256'"
docker compose "${FILES[@]}" up -d --no-deps "$SERVICE"
```

The helper image is pinned to the Linux AMD64 digest of Alpine 3.22 inspected
on 2026-10-25. Update the digest deliberately; do not replace it with a mutable
tag.

To restore, first back up the current state as above, then:

```bash
RESTORE=chap-disease-YYYYmmddTHHMMSSZ.tar.gz      # the backup to restore
sudo sh -c "cd '$BACKUP_DIR' && sha256sum --check '$RESTORE.sha256'" || echo "STOP: the backup is damaged"

# Continue only if the checksum is OK
docker compose "${FILES[@]}" stop --timeout 90 "$SERVICE"
docker run --rm --read-only --network none \
  --mount type=bind,src="$BACKUP_DIR",dst=/backup,readonly \
  --mount type=volume,src="$MODEL_VOLUME",dst=/restore \
  "$BACKUP_HELPER_IMAGE" sh -c 'rm -f /restore/chapkit.db /restore/chapkit.db-wal /restore/chapkit.db-shm && tar -C /restore -xzf "/backup/$0"' "$RESTORE"
docker compose "${FILES[@]}" up -d --no-deps "$SERVICE"
```

Then check health, registration, the configured models and one prediction.

A backup works only with an image that uses the same training descriptor format
(3 since version 0.4.0, 2 before), so restore the image and the database
together. Test a restore regularly on a staging machine. CHAP's PostgreSQL
backups follow your existing procedure; this service cannot reach PostgreSQL.

## Diagnose an incident

1. Note the image and commit (`/api/v1/info`, through `docker compose exec`),
   the time, the CHAP job and the configured model.
2. Check health, out-of-memory kills, restarts, CPU, memory and disk.
3. Read the logs for that time window. Do not publish them if they contain data.
4. Check `/v2/services`, the template's `healthStatus` and the configured models.
5. Classify the cause: registration, data contract (`DataValidationError`
   message), engine, artifact (checksum, or an older format that needs
   retraining), or capacity.
6. Reproduce it on synthetic data with the same image (`chap-disease-benchmark`).
7. Roll back if the new image caused it.

A model that cannot predict is never replaced silently: either the fallback
appears in the logs, or the job fails with a structured error.

## Upgrade CHAP Core

- Read the new version's release notes and its accepted chapkit range.
- Back up PostgreSQL and the model volume.
- Install the same version of `chap-admin`:
  `uv tool install chap-core==<version> --python 3.13`.
- On a staging instance, check registration, `userOptions`, the configured
  models, and a backtest and a prediction for each of the three configurations.
- Keep the previous image until the observation period ends.
- Always pass the same `-f` files, `compose.marketplace.yml` included.

## Security

- **No published port.** CHAP reaches the service by its DNS name on the
  `default` network. PostgreSQL and Valkey stay on `backend`, out of its reach.
- **No authentication of its own.** Network isolation is the control for the
  service's API.
- **Hardened container.** Non-root `chapkit` user, read-only root filesystem, no
  capabilities, `no-new-privileges`, `/tmp` in tmpfs.
- **Registration key.** `SERVICEKIT_REGISTRATION_KEY` is required as soon as CHAP
  sets `CHAP_API_TOKEN` (see
  [Authentication](../README.md#authentication)). Keep it in CHAP's `.env`, with
  `chmod 600`. `deploy/start.sh` also accepts a secret mounted at
  `/run/secrets/servicekit_registration_key`.
- **Artifacts.** chapkit pickles the training artifact, and loading a pickle can
  run code: never import a database or an artifact from a source you do not
  control. The embedded models are checked against their SHA-256 before loading.
- **Repository.** Never commit `.env` files, keys, DHIS2 data, real SQLite
  databases or sensitive logs.
- **Releases.** Check the digest, the SBOM and the `pip-audit` report from CI
  before promoting an image.

## Log rotation and retention

The Compose overlay limits Docker logs to 5 files of 20 MiB. With `chap-admin`,
add the same `logging` block to the generated service (see the
[runbook](PRODUCTION_DEPLOYMENT.md#3a-install-with-chap-admin)).

The database grows with every training and prediction. At 514 zones, one
training stores about 1.5 to 3 MiB of models for 3 weeks ahead and 11 MiB for
12 weeks, plus the workspace that chapkit archives. Watch the size of the
volume. Delete artifacts only through the chapkit API
(`DELETE /api/v1/artifacts/{id}`), and only those that are backed up and not
needed for a rollback. Never delete the volume to free space.
