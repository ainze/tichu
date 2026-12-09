# CPU jobs on the Unraid server

The desktop (AINZE-DESKTOP, Ryzen 7600X + GPU) keeps training. Long CPU-only
work runs on the Unraid box instead (i9-9900K, 8 cores / 16 threads, no GPU):
self-play evals, seat-swapped A/B matches and belief-search tests.

There are two pieces:

* `docker/jobs/`: a CPU-only runtime image (Python 3.15 + torch 2.15 CPU +
  the third-party deps, pinned to the desktop's versions). It holds **no repo
  code**.
* `scripts/remote_job.py`: a stdlib launcher on the desktop that ships a
  code snapshot, uploads the data a job needs, starts the container over
  ssh, and brings the results back.

No registry is involved. The image is built on the desktop and streamed to the
server with `docker save | ssh docker load`, only when its content changes.

## One-time setup

1. **A key for the desktop.** In PowerShell on the desktop:

   ```powershell
   ssh-keygen -t ed25519 -N '""' -C tichu-jobs -f $HOME\.ssh\tichu_tower
   Get-Content $HOME\.ssh\tichu_tower.pub
   ```

   Paste the printed line into Unraid: Users → root → **SSH authorized keys**
   → Apply. Unraid keeps it on the flash drive, so it survives reboots.
   SSH itself is on by default (Settings → Management Access → Use SSH).
2. **SSH alias on the desktop.** Append to `C:\Users\<you>\.ssh\config`:

   ```
   Host tower
       HostName tower
       User root
       IdentityFile ~/.ssh/tichu_tower
       IdentitiesOnly yes
       ServerAliveInterval 30
   ```

   Then connect once interactively (`ssh tower`) to accept the host key, and
   check `ssh -o BatchMode=yes tower docker version`. The launcher uses
   BatchMode, so it fails rather than hanging on a password prompt.
3. **A share.** Create a share named `tichu` (Shares → Add Share). The default
   root is `/mnt/user/tichu`. Set `TICHU_JOBS_ROOT` if you use another path.
   The cache pool is the better home if you have one, because jobs read exports
   repeatedly.
4. **Docker** must be enabled (Settings → Docker). Nothing else is installed
   on the server. The jobs never appear in Unraid's Docker tab as templates,
   but you can see them there while they run (`tichu-job-*`).

Defaults can be overridden with environment variables on the desktop:

| Variable | Default | Meaning |
|---|---|---|
| `TICHU_JOBS_HOST` | `tower` | ssh host or alias; `local` = this machine's Docker (testing) |
| `TICHU_JOBS_ROOT` | `/mnt/user/tichu` | root dir on the server |
| `TICHU_JOBS_USER` | `99:100` | uid:gid the container runs as (Unraid `nobody:users`), `""` = root |
| `TICHU_DATA` | main checkout's `data/` | local data dir |

## Running a job

Write the command exactly as you would run it on the desktop, after `--`:

```powershell
python scripts/remote_job.py submit --name ab-v8 --cpus 15 -- python -m scripts.run_export_ab --a C:\workbench\tichu\data\export\cotrain_v8_rulesfix_iter9728 --b C:\workbench\tichu\data\export\cotrain_v8_reanchor_all_iter12160 --pool C:\workbench\tichu\data\full_position_pool_s0_n20000.parquet --n-deals 5000 --workers 15 --out {out}/result.json
```

Add `--dry-run` first to see the rewritten command and the upload plan
without starting anything. `submit` prints the job id on stdout and does the
following:

1. **Code.** It snapshots every tracked file and every untracked file that is not
   ignored in the checkout you run it from, so uncommitted edits ride along. The
   snapshot goes to `jobs/<job>/code/` and is mounted at `/work`. A branch never
   needs an image rebuild. `job.json` records the git sha, the branch and the dirty
   files.
2. **Paths.** It rewrites `C:\workbench\tichu\data\...` (any slash style) to
   `/work/data/...`, both in the command and in every `.py`/`.yaml`/`.json` in
   the snapshot. Configs with absolute Windows paths therefore work unchanged.
   `{out}` becomes `/work/out`, the job's own output dir.
3. **Data.** It uploads every data path that the command, or a config the
   command names, refers to. Only missing or changed files go (size + mtime),
   so the second job against the same exports uploads nothing. Config
   comments are ignored. A submit refuses to upload more than 5 GiB
   (`--max-upload-gib` to raise it), so a config that names a whole `runs\`
   dir or a materialised corpus can't stream tens of GB unattended. Use
   `--input data/...` for paths that only a script's hardcoded default mentions,
   or upload them ahead of time with `push` (no ceiling).
4. **Image.** It builds the image locally if needed and ships it if the server
   lacks that tag. The first time is about 2 GB, and after that nothing goes.
5. **Run.** It starts a detached container `tichu-job-<job>` with
   `/work/data` = the server's `data/` mirror and `/work/out` =
   `jobs/<job>/out/`.

Then:

```powershell
python scripts/remote_job.py list                 # job, state, started, finished
python scripts/remote_job.py logs <job> -n 50     # add -f to follow
python scripts/remote_job.py wait <job>           # block until it ends, fetch, exit 0/1
python scripts/remote_job.py fetch <job>          # -> data\remote_jobs\<job>\ (out\ + job.json)
python scripts/remote_job.py pull data/export/X   # something a job wrote under data/
python scripts/remote_job.py kill <job>
python scripts/remote_job.py rm <job>             # delete container + job dir on the server
```

States: `running`, `done`, `failed(N)` (the command's real exit code, from
`out/exit_code`), `killed(N)` (the container stopped before the command
finished, e.g. `kill` or OOM), and `lost` (no container and no exit code).

### Claude on the desktop

To hand off a job and get woken when it ends, submit it and then run `wait`
as a background task:

```powershell
python scripts/remote_job.py wait <job>
```

`wait` polls with backoff (15 s growing to 5 min), so it is cheap to leave
running for days. When it returns, the results are in
`data\remote_jobs\<job>\out\`. A desktop restart only kills the wait, not the
job. Run `wait` again or `fetch` it later.

### Sizing on the i9-9900K

* `--workers` defaults to 11 in most scripts, which is sized for the desktop. On the
  server, use `--workers 15` and leave a thread for Unraid itself. Give the
  container a matching `--cpus 15`.
* The image sets `OMP_NUM_THREADS=1`. Eval workers are processes, so one
  BLAS thread each avoids oversubscription.
* Two jobs at once means splitting: e.g. `--cpus 8 --workers 8` each.
* `--memory 24g` caps a job if the box also runs other services.

Measured on tower (2026-12-09, `run_export_ab`, v8 exports):

| Run | Wall time | Deals/s |
|---|---|---|
| 200 deals, `--workers 8` | 31 s | ~6.5 |
| 2,000 deals, `--workers 15` | 4m44s | ~7.0 |
| desktop, native CPU-only, 200 deals, 8 workers (for reference) | 2m27s | ~1.4 |

The 200-deal result was bit-identical to the desktop's. Going from 8 to 15
workers barely helps (hyperthreads on 8 physical cores), so two 8-worker
jobs side by side are likely the better use of the box. A 5,000-deal A/B
takes about 12 minutes.

## Testing without the server

`TICHU_JOBS_HOST=local` runs the identical flow against Docker Desktop
(through Git for Windows' bash), with `TICHU_JOBS_ROOT` pointing at a local
folder such as `C:/tmp/unraid`. The launcher was checked this way. A 200-deal
`run_export_ab` gave a bit-identical result in the container and natively on the
desktop. A run as `--user 99:100`, `kill`, `rm`, `pull`, an incremental `push`,
and loading the `docker save` output into a clean daemon also worked. Docker
Desktop is slow for this (6m55s for the 200-deal job), so use it only to
test the launcher, not to time jobs.

## Limits and gotchas

* **Paths with spaces** in a data path are not rewritten. Keep data paths
  space-free.
* **Outputs under `data/`** land in the server's `data/` mirror. Bring them
  back with `pull`. Prefer `--out {out}/...` where a script has one.
* **Pins.** When the desktop moves to a new torch, bump `TORCH_VERSION` and
  the other pins in `docker/jobs/Dockerfile`. The image tag is a hash of
  `docker/jobs/`, so the next `submit` rebuilds and reships automatically.
* **Disk.** Old job dirs hold a ~3 MB code snapshot plus outputs. Clear them
  with `rm`. Unused images can be cleared with `docker image prune` on the
  server.
