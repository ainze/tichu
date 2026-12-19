# Deploy the inference service

`tichu-inference` runs on the usolan VM, in the same compose project as usolan
(`~/usolan/docker-compose.yml`), next to the Nuxt backend `tichu_production`
that calls it at `http://tichu-inference:8000`. Images live in ECR repository
`tichu`. `scripts/deploy.py` (a port of usolan's `scripts/deploy.mjs`) builds,
pushes and points the service at a new tag. Stdlib Python only, no venv needed.

```powershell
python scripts/deploy.py --model cotrain_v8_rulesfix_iter37376            # build HEAD + that export, push, then ask
python scripts/deploy.py --model cotrain_v8_rulesfix_iter37376 --deploy   # build, push, deploy
python scripts/deploy.py --tag <yyyyMMdd>-<sha>-cotrain_v8_rulesfix_iter37376   # promote / roll back, no build
```

- **The image is code + weights.** Code is `HEAD` (a dirty tree is refused;
  a branch other than `main` or behind `origin/main` asks first). Weights are
  an export dir under `C:\workbench\tichu\data\export` (override with
  `--export-root`), passed as a BuildKit named context.
  The dir must hold `policy.pt`, `schupfen.pt`, `tichu_call.pt`,
  `grand_tichu_call.pt` and `ranges.safetensors`. The last one is the ranges
  net trained for that export (ADR-0051); the README pipeline shows how to
  make it. Without it the script stops before it builds.
- **Tags** are `yyyyMMdd-<git short sha>-<model>`. No `:latest`; the VM pins exact tags.
- Built for `linux/amd64` with `docker buildx build --push`.
- **Every question comes first** (branch warning, deploy menu, retyping the
  tag); after that, build and deploy run unattended.
- On the VM the script prints the current `/health`, pulls the image *before*
  editing anything, changes `TICHU_INFERENCE_TAG` in `~/usolan/.env` (keeping
  `.env.bak`), restarts only `tichu-inference`, waits up to 90s for `/health`,
  and checks the running container uses the new image. It prints the tag it
  replaced, so a rollback is `--tag <previous>`.
- **Check the client contract.** `/health` reports `featurizer_version`,
  `model_id` and `requires_v7` / `requires_v8`. Strict input is on in the
  image: when tichu-nuxt leaves out a field the service answers 400, and the
  website plays its own simple safe move (`bot_error` counts them). To undo it
  without a new image, set `TICHU_REQUIRE_V7: 0` and `TICHU_REQUIRE_V8: 0` in
  the compose block; a missing field is then read as zeros and the bot plays
  worse without an error. Healthy is not enough; compare these before and
  after.
- **Grandmaster** (ADR-0049): watch `tichu_search_total` (timeouts and errors
  serve Master's move) and `tichu_search_latency_p95_ms` on `/metrics` after a
  deploy. The website offers the level only when an admin switches it on.
- **The image is the Rust service** (`rust/`) and holds one binary: no shell, no
  Python. Ask it for its health with
  `docker compose exec tichu-inference /tichu-service health`. Before the first
  deploy of this image, check that the `tichu-inference` block in `~/usolan/docker-compose.yml`
  has no `command:` or `healthcheck:` written for the Python image. The server
  needs a CPU with AVX2; the script checks that before it builds.

## One-time setup

Steps 1–3 are the same as usolan's README → Deploy (ssh alias `uso`, AWS SSO
profile `admin`, Docker + the ECR credential helper on Windows). Override the
ssh alias with `TICHU_SSH_HOST` and the AWS profile with `AWS_PROFILE`.

**4. VM: inference tag in `.env`.** In `~/usolan/docker-compose.yml` the
`tichu-inference` image line must read

```yaml
  tichu-inference:
    image: 746783052363.dkr.ecr.eu-west-1.amazonaws.com/tichu:${TICHU_INFERENCE_TAG}
```

with the currently running tag in `~/usolan/.env`:

```
TICHU_INFERENCE_TAG=<yyyyMMdd>-<sha>-<model>
```

The deploy script refuses to run until both are in place.
