# Deploy the inference service

`tichu-inference` runs on the usolan VM, in the same compose project as usolan
(`~/usolan/docker-compose.yml`), next to the Nuxt backend `tichu_production`
that calls it at `http://tichu-inference:8000`. Images live in ECR repository
`tichu`. `scripts/deploy.py` (a port of usolan's `scripts/deploy.mjs`) builds,
pushes and points the service at a new tag. Stdlib Python only, no venv needed.
It deploys the same tag to the VM and to the [home server](#home-server).

```powershell
python scripts/deploy.py --model cotrain_v8_rulesfix_iter37376_b20m            # build HEAD + that export, push, then ask
python scripts/deploy.py --model cotrain_v8_rulesfix_iter37376_b20m --deploy   # build, push, deploy
python scripts/deploy.py --tag <yyyyMMdd>-<sha>-cotrain_v8_rulesfix_iter37376_b20m   # promote / roll back, no build
```

Add `--target vm` or `--target home` to deploy to one of them only.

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
- **Wider search** (ADR-0054): the image sets `TICHU_SEARCH_WIDE=1`, 3 to 4 times the
  work a move. If too many searches time out, set `TICHU_SEARCH_WIDE: 0` in the
  compose block; that needs no new image.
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

**5. VM: the bot token.** The service answers `/act`, `/call` and `/metrics`
only with `Authorization: Bearer <TICHU_API_TOKEN>` when that is set; `/health`
stays open. In `~/usolan/docker-compose.yml` give `tichu-inference`

```yaml
    environment:
      TICHU_API_TOKEN: ${BOT_API_TOKEN}
```

and set `BOT_API_TOKEN` in `~/usolan/.env` to a long random value
(`openssl rand -hex 32`). The website already sends `BOT_API_TOKEN`, so both
sides change together with one `docker compose up -d`.

## Home server

A second copy of the service runs on a home server (Unraid) and the website
asks it first, falling back to `tichu-inference` on the VM. The two are joined
by a WireGuard tunnel that the home side dials out; nothing is opened on the
home router.

**Tunnel.** Subnet `10.77.0.0/24`: the VM is `10.77.0.1`, the home bot
`10.77.0.2`. The VM runs WireGuard on the host (`/etc/wireguard/wg0.conf`,
`wg-quick@wg0`), listening on UDP 51820, which is the one port the AWS
security group opens. Containers on the VM reach the bot at
`http://10.77.0.2:8000` through the host's tunnel; Docker masquerades them as
`10.77.0.1`, the only address the home side lets in.

**Home containers.** The tunnel does not end on the Unraid host, which would
put the Unraid web UI, SSH and shares within reach of the VM. It ends in a
container, and the bot shares that container's network:

- `tichu-bot-wg`: image `lscr.io/linuxserver/wireguard`, bridge network, no
  ports, `--cap-add=NET_ADMIN --sysctl net.ipv4.conf.all.src_valid_mark=1`,
  `/mnt/user/appdata/tichu-bot-wg` mapped to `/config`. Its
  `/config/wg_confs/wg0.conf` is the client side: `Address = 10.77.0.2/32`,
  one peer (the VM) with `AllowedIPs = 10.77.0.1/32`, `Endpoint = <VM>:51820`
  and `PersistentKeepalive = 25`. Its `PostUp` drops everything arriving on
  `wg0` except TCP 8000.
- `tichu-bot`: made by the deploy script, with
  `--network container:tichu-bot-wg`, read-only, no capabilities, and
  `--env-file /mnt/user/appdata/tichu-bot/bot.env`. That file holds
  `TICHU_API_TOKEN=<the VM's BOT_API_TOKEN>` and `TICHU_SEARCH_WORKERS=<cores
  for Grandmaster>`.

If `tichu-bot-wg` is restarted, restart `tichu-bot` after it: a container
that shares another's network loses it when that one restarts. The website
plays through the VM meanwhile.

**Deploying.** `deploy.py` deploys to the VM first and the home server second
(`--target both`, the default). It reaches the home server through the ssh
alias `tower` (root on Unraid); override it with `TICHU_HOME_SSH_HOST`. Before
it builds or changes anything it checks that the home server answers, that
`tichu-bot-wg` runs, that the token file is there and that the CPU has AVX2. If
the home server is down, that check stops the deploy; `--target vm` deploys
without it. If the VM deploy fails, the home server is not touched. If the home
deploy fails after the VM's, the script prints the `--target home` command that
brings the home server to the same tag; run it soon, because the website only
skips a home server with another `model_id`, not one with older code and the
same model. The ECR login for the home pull is made on your machine and used in a
throwaway docker config on the server, so the home server holds no AWS
credentials.
