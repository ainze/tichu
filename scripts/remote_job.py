r"""Run long CPU-only jobs on the Unraid box in Docker. Stdlib only.

The desktop keeps the GPU for training; evals, seat-swap A/B matches and
belief-search tests can run on the Unraid server instead. Setup and the full
walkthrough are in docs/unraid-jobs.md.

    python scripts/remote_job.py submit --name ab-v8 --cpus 15 -- `
        python -m scripts.run_export_ab --a C:\workbench\tichu\data\export\A `
        --b C:\workbench\tichu\data\export\B `
        --pool C:\workbench\tichu\data\full_position_pool_s0_n20000.parquet `
        --n-deals 5000 --workers 15 --out {out}/result.json
    python scripts/remote_job.py list
    python scripts/remote_job.py logs <job> [-n 50]
    python scripts/remote_job.py wait <job>        # blocks until done, then fetches
    python scripts/remote_job.py fetch <job>       # -> data/remote_jobs/<job>/
    python scripts/remote_job.py pull data/export/X  # a path a job wrote under data/
    python scripts/remote_job.py kill <job>
    python scripts/remote_job.py push data/export/X  # upload without a job
    python scripts/remote_job.py image             # build + ship the image only

What `submit` does:
  1. Snapshots the code: every tracked + untracked-not-ignored file of THIS
     checkout (so uncommitted edits ride along), into jobs/<job>/code on the
     server. The image has no code in it, so a branch never needs a rebuild.
  2. Rewrites Windows data paths (C:\workbench\tichu\data\...) in the command
     AND in the snapshot's .py/.yaml/.json files to /work/data/..., so configs
     with absolute paths work unchanged. `{out}` in the command becomes the
     job's own output dir (/work/out), which `fetch` brings back.
  3. Uploads every data path the command or a config it names refers to that
     exists locally and is missing or changed on the server (size + mtime).
  4. Makes sure the image is on the server (docker save | ssh docker load).
  5. Starts a detached container; its real exit code lands in out/exit_code.

Server layout under TICHU_JOBS_ROOT (default /mnt/user/tichu):
    data/                    mirror of the desktop data/ subset jobs need
    jobs/<job>/job.json      what ran: command, git sha, dirty files, image
    jobs/<job>/code/         the code snapshot, mounted at /work
    jobs/<job>/out/          mounted at /work/out: log.txt, exit_code, results

Environment:
    TICHU_JOBS_HOST   ssh host or alias (default "unraid"); "local" runs the
                      same commands on this machine's Docker (for testing).
    TICHU_JOBS_ROOT   root dir on the host (default /mnt/user/tichu).
    TICHU_JOBS_USER   uid:gid the container runs as and owns files as
                      (default 99:100 = Unraid nobody:users; "" = root).
    TICHU_DATA        local data dir (default: data/ of the main checkout).
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import io
import json
import os
import re
import shlex
import subprocess
import sys
import tarfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
IMAGE_DIR = ROOT / "docker" / "jobs"
IMAGE_REPO = "tichu-jobs"
CONTAINER_PREFIX = "tichu-job-"
LOCAL_JOBS_DIR = "remote_jobs"  # fetched job outputs land in <data>/remote_jobs/<job>/
TEXT_SUFFIXES = {".py", ".yaml", ".yml", ".json", ".toml", ".cfg", ".ini", ".txt", ".sh"}
JOB_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,100}$")


def fail(message: str) -> None:
    print(f"\nERROR: {message}", file=sys.stderr)
    sys.exit(1)


def info(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


# --------------------------------------------------------------------------- #
# Config
# --------------------------------------------------------------------------- #


def main_checkout_data() -> Path:
    """data/ of the MAIN checkout: worktrees share it rather than owning one."""
    try:
        common = subprocess.run(
            ["git", "rev-parse", "--path-format=absolute", "--git-common-dir"],
            cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
        return Path(common).parent / "data"
    except (OSError, subprocess.CalledProcessError):
        return ROOT / "data"


def local_bash() -> str:
    """Git-for-Windows bash on Windows (plain `bash` there is WSL's, which
    cannot see Docker Desktop or C:/ paths); the system bash elsewhere."""
    if os.name != "nt":
        return "bash"
    try:
        exec_path = Path(subprocess.run(["git", "--exec-path"], capture_output=True,
                                        text=True, check=True).stdout.strip())
        for parent in exec_path.parents:
            cand = parent / "bin" / "bash.exe"
            if cand.is_file():
                return str(cand)
    except (OSError, subprocess.CalledProcessError):
        pass
    fail("local mode needs Git for Windows' bash.exe")
    return ""


class Host:
    """Where jobs run: a remote box over ssh, or this machine ("local")."""

    def __init__(self, name: str, root: str, user: str):
        self.name = name
        self.local = name == "local"
        self.root = root.rstrip("/")
        self.user = user

    def _argv(self, script: str) -> list[str]:
        if self.local:
            return [local_bash(), "-c", script]
        # BatchMode: never hang on a password prompt; fail instead.
        return ["ssh", "-o", "BatchMode=yes", self.name, script]

    def _env(self) -> dict[str, str]:
        env = dict(os.environ)
        if self.local:
            env["MSYS_NO_PATHCONV"] = "1"  # git-bash must not mangle /work paths
        return env

    def run(self, script: str, *, check: bool = True, capture: bool = True,
            stdin: bytes | None = None) -> subprocess.CompletedProcess:
        res = subprocess.run(self._argv(script), input=stdin, capture_output=capture,
                             env=self._env())
        if check and res.returncode != 0:
            err = res.stderr.decode("utf-8", "replace").strip() if capture else ""
            fail(f"command on {self.name} failed (exit {res.returncode}):\n  {script}\n{err}")
        return res

    def out(self, script: str, *, check: bool = True) -> str:
        return self.run(script, check=check).stdout.decode("utf-8", "replace")

    def popen(self, script: str, **kw) -> subprocess.Popen:
        return subprocess.Popen(self._argv(script), env=self._env(), **kw)

    def chown(self, *paths: str) -> str:
        if not self.user or self.local:
            return ""
        return " && chown -R " + shlex.quote(self.user) + " " + " ".join(shlex.quote(p) for p in paths)

    @property
    def data(self) -> str:
        return f"{self.root}/data"

    def job_dir(self, job: str) -> str:
        return f"{self.root}/jobs/{job}"


# --------------------------------------------------------------------------- #
# Path rewriting: Windows data paths -> /work/data
# --------------------------------------------------------------------------- #


def data_path_regex(data_root: Path) -> re.Pattern:
    """Matches `<data_root>` + an optional path tail, in either slash style.

    `C:\\workbench\\tichu\\data\\export\\x`, `C:/workbench/tichu/data/x` and the
    doubled-backslash form inside a non-raw Python string all match.
    """
    parts = [re.escape(p) for p in re.split(r"[\\/]+", str(data_root)) if p]
    sep = r"[\\/]+"
    head = sep.join(parts)
    tail = r"(?P<tail>(?:" + sep + r"[^\s'\"`,;|<>(){}\[\]]+)*)"
    return re.compile(head + r"(?=[\\/\s'\"`,;|<>(){}\[\]]|$)" + tail, re.IGNORECASE)


def rewrite_text(text: str, rx: re.Pattern) -> tuple[str, list[str]]:
    """Return text with data paths remapped to /work/data, plus the data-relative paths seen."""
    seen: list[str] = []

    def sub(m: re.Match) -> str:
        rel = "/".join(p for p in re.split(r"[\\/]+", m.group("tail")) if p)
        if rel:
            seen.append(rel)
        return "/work/data" + (("/" + rel) if rel else "")

    return rx.sub(sub, text), seen


def config_inputs(text: str, rx: re.Pattern) -> list[str]:
    """Data paths a config refers to, ignoring `#` comments (configs often
    note the command that produced an export, naming big runs/ dirs)."""
    found: list[str] = []
    for line in text.splitlines():
        line = line.split("#", 1)[0]
        _, seen = rewrite_text(line, rx)
        found += seen
        for tok in line.split():
            r = rel_data_arg(tok.strip("'\","))
            if r:
                found.append(r)
    return found


def rel_data_arg(arg: str) -> str | None:
    """`data/x/y` (repo-relative, as a job would see it from /work) -> `x/y`."""
    a = arg.replace("\\", "/")
    if a.startswith("./"):
        a = a[2:]
    if a.startswith("data/") and len(a) > 5:
        return a[5:].rstrip("/")
    if a.startswith("/work/data/"):
        return a[len("/work/data/"):].rstrip("/")
    return None


# --------------------------------------------------------------------------- #
# Uploads (tar over ssh; the server has tar/find but no rsync or python)
# --------------------------------------------------------------------------- #


def local_manifest(data_root: Path, rel: str) -> dict[str, tuple[int, int]]:
    p = data_root / rel
    files = [p] if p.is_file() else [f for f in p.rglob("*") if f.is_file()]
    out = {}
    for f in files:
        st = f.stat()
        out[f.relative_to(data_root).as_posix()] = (st.st_size, int(st.st_mtime))
    return out


def remote_manifest(host: Host, rels: list[str]) -> dict[str, tuple[int, int]]:
    if not rels:
        return {}
    q = " ".join(shlex.quote(r) for r in rels)
    txt = host.out(f"mkdir -p {shlex.quote(host.data)} && cd {shlex.quote(host.data)} && "
                   f"find {q} -type f -printf '%p\\t%s\\t%T@\\n' 2>/dev/null; true")
    out = {}
    for line in txt.splitlines():
        try:
            path, size, mtime = line.split("\t")
            out[path.removeprefix("./")] = (int(size), int(float(mtime)))
        except ValueError:
            continue
    return out


def send_tar(host: Host, dest: str, files: list[tuple[Path, str]], *, owner_paths: list[str] | None = None) -> None:
    """Stream (local file, archive name) pairs into `dest` on the host."""
    script = (f"mkdir -p {shlex.quote(dest)} && cd {shlex.quote(dest)} && "
              f"tar --no-same-owner -xf -")
    if owner_paths:
        script += host.chown(*owner_paths)
    proc = host.popen(script, stdin=subprocess.PIPE)
    try:
        with tarfile.open(fileobj=proc.stdin, mode="w|", format=tarfile.PAX_FORMAT) as tar:
            for src, name in files:
                tar.add(str(src), arcname=name, recursive=False)
    except BrokenPipeError:
        pass
    finally:
        proc.stdin.close()
    if proc.wait() != 0:
        fail(f"upload to {host.name}:{dest} failed (exit {proc.returncode})")


def sync_data(host: Host, data_root: Path, rels: list[str], *, max_gib: float = 5.0,
              dry_run: bool = False) -> None:
    rels = sorted({r for r in rels if (data_root / r).exists()})
    if not rels:
        return
    local: dict[str, tuple[int, int]] = {}
    for r in rels:
        local.update(local_manifest(data_root, r))
    remote = remote_manifest(host, rels)
    todo = sorted(k for k, v in local.items() if remote.get(k) != v)
    if not todo:
        info(f"data: {len(local)} file(s) already on {host.name}")
        return
    size = sum(local[k][0] for k in todo)
    mb = size / 2**20
    for r in rels:
        r_mb = sum(local[k][0] for k in todo if k == r or k.startswith(r + "/")) / 2**20
        if r_mb:
            info(f"  data/{r}: {r_mb:,.1f} MiB to upload")
    if dry_run:
        info(f"data: would upload {len(todo)}/{len(local)} file(s), {mb:,.1f} MiB")
        return
    # A config that names a whole runs/ dir or a materialised corpus would
    # otherwise stream tens of GB unattended.
    if size > max_gib * 2**30:
        fail(f"refusing to upload {mb / 1024:,.1f} GiB (limit {max_gib} GiB). Check the paths "
             f"above; raise --max-upload-gib if this is intended.")
    info(f"data: uploading {len(todo)}/{len(local)} file(s), {mb:,.1f} MiB")
    send_tar(host, host.data, [(data_root / k, k) for k in todo],
             owner_paths=[host.data + "/" + r.split("/")[0] for r in rels])


# --------------------------------------------------------------------------- #
# Image
# --------------------------------------------------------------------------- #


def image_tag() -> str:
    """Content-addressed: editing the Dockerfile or entry script forces a rebuild."""
    h = hashlib.sha256()
    for f in sorted(IMAGE_DIR.iterdir()):
        if f.is_file():
            h.update(f.name.encode())
            h.update(f.read_bytes().replace(b"\r\n", b"\n"))
    return f"{IMAGE_REPO}:{h.hexdigest()[:12]}"


def ensure_image(host: Host) -> str:
    tag = image_tag()
    have_local = subprocess.run(["docker", "image", "inspect", tag], capture_output=True).returncode == 0
    if not have_local:
        info(f"image: building {tag} (first build takes a few minutes)")
        if subprocess.run(["docker", "build", "-t", tag, str(IMAGE_DIR)]).returncode != 0:
            fail("docker build failed")
    if host.local:
        return tag
    if host.run(f"docker image inspect {shlex.quote(tag)} >/dev/null 2>&1", check=False).returncode == 0:
        return tag
    info(f"image: shipping {tag} to {host.name} (docker save | docker load, ~2 GB)")
    save = subprocess.Popen(["docker", "save", tag], stdout=subprocess.PIPE)
    load = host.popen("docker load", stdin=save.stdout)
    save.stdout.close()
    if load.wait() != 0 or save.wait() != 0:
        fail("shipping the image failed")
    return tag


# --------------------------------------------------------------------------- #
# Code snapshot
# --------------------------------------------------------------------------- #


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True,
                          check=True).stdout


def snapshot(rx: re.Pattern) -> tuple[bytes, dict, int]:
    """Tar of tracked + untracked-not-ignored files, data paths rewritten."""
    files = [f for f in git("ls-files", "-co", "--exclude-standard", "-z").split("\0") if f]
    buf = io.BytesIO()
    rewritten = 0
    with tarfile.open(fileobj=buf, mode="w", format=tarfile.PAX_FORMAT) as tar:
        for name in files:
            p = ROOT / name
            if not p.is_file():
                continue  # deleted in the working tree
            data = p.read_bytes()
            if p.suffix.lower() in TEXT_SUFFIXES:
                try:
                    text = data.decode("utf-8")
                    new, seen = rewrite_text(text, rx)
                    if seen:
                        data = new.encode("utf-8")
                        rewritten += 1
                except UnicodeDecodeError:
                    pass
            ti = tarfile.TarInfo(name)
            ti.size = len(data)
            ti.mtime = int(p.stat().st_mtime)
            ti.mode = 0o755 if name.endswith(".sh") else 0o644
            tar.addfile(ti, io.BytesIO(data))
    meta = {
        "git_sha": git("rev-parse", "HEAD").strip(),
        "git_branch": git("rev-parse", "--abbrev-ref", "HEAD").strip(),
        "dirty": [l for l in git("status", "--porcelain").splitlines() if l.strip()],
        "files": len(files),
    }
    return buf.getvalue(), meta, rewritten


# --------------------------------------------------------------------------- #
# Commands
# --------------------------------------------------------------------------- #


def new_job_id(name: str | None, cmd: list[str]) -> str:
    if not name:
        mod = next((cmd[i + 1] for i, a in enumerate(cmd[:-1]) if a == "-m"), None)
        name = (mod or Path(cmd[0]).stem).split(".")[-1]
    name = re.sub(r"[^A-Za-z0-9._-]+", "-", name).strip("-")[:60] or "job"
    return f"{dt.datetime.now():%Y%m%d-%H%M%S}-{name}"


def cmd_submit(host: Host, data_root: Path, args) -> None:
    cmd = list(args.command)
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        fail("nothing to run: put the command after `--`")
    rx = data_path_regex(data_root)
    job = new_job_id(args.name, cmd)
    jd = host.job_dir(job)

    # 1. command: rewrite data paths + {out}; collect referenced data paths.
    inputs: list[str] = list(args.input or [])
    new_cmd = []
    for a in cmd:
        a, seen = rewrite_text(a, rx)
        inputs += seen
        a = a.replace("{out}", "/work/out")
        rel = rel_data_arg(a)
        if rel:
            inputs.append(rel)
        new_cmd.append(a)
        # A repo file (config) named on the command line: scan it for data paths too.
        cand = ROOT / a
        if cand.is_file() and cand.suffix.lower() in TEXT_SUFFIXES:
            inputs += config_inputs(cand.read_text("utf-8", errors="replace"), rx)
    missing = sorted({r for r in inputs if not (data_root / r).exists()})
    for r in missing:
        info(f"note: data/{r} is not on this machine; assuming the job writes it")
    info("command: " + " ".join(shlex.quote(x) for x in new_cmd))

    # 2. code snapshot
    tar_bytes, meta, n_rewritten = snapshot(rx)
    info(f"code: {meta['files']} files from {meta['git_branch']}@{meta['git_sha'][:8]}"
         f"{' + ' + str(len(meta['dirty'])) + ' uncommitted change(s)' if meta['dirty'] else ''}"
         f", {n_rewritten} with data paths remapped")

    # 3. data + image
    if not args.no_sync:
        sync_data(host, data_root, inputs, max_gib=args.max_upload_gib, dry_run=args.dry_run)
    if args.dry_run:
        info("dry run: nothing uploaded or started")
        return
    tag = ensure_image(host)

    # 4. job dir
    job_meta = {
        "job": job, "submitted_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "host": host.name, "image": tag, "cpus": args.cpus, "command": new_cmd,
        "original_command": cmd, "inputs": sorted(set(inputs)), **meta,
    }
    host.run(f"mkdir -p {shlex.quote(jd)}/code {shlex.quote(jd)}/out {shlex.quote(host.data)} && "
             f"cd {shlex.quote(jd)}/code && tar --no-same-owner -xf -", stdin=tar_bytes)
    # The container runs as TICHU_JOBS_USER: it must own its job dir, and be
    # able to create new entries (job outputs) at the top of the data mirror.
    own_data = (f" && chown {shlex.quote(host.user)} {shlex.quote(host.data)}"
                if host.user and not host.local else "")
    host.run(f"cat > {shlex.quote(jd)}/job.json" + host.chown(jd) + own_data,
             stdin=json.dumps(job_meta, indent=2).encode())

    # 5. run
    docker = ["docker", "run", "-d", "--init", "--name", CONTAINER_PREFIX + job,
              "--label", f"tichu.job={job}", "--shm-size", "1g", "-e", "HOME=/tmp",
              "-v", f"{jd}/code:/work", "-v", f"{host.data}:/work/data", "-v", f"{jd}/out:/work/out"]
    if args.cpus:
        docker += ["--cpus", str(args.cpus)]
    if args.memory:
        docker += ["--memory", args.memory]
    if host.user:
        docker += ["--user", host.user]
    docker += [tag, *new_cmd]
    host.out(" ".join(shlex.quote(x) for x in docker))
    print(job)
    info(f"started {job} on {host.name}\n  logs:   python scripts/remote_job.py logs {job}\n"
         f"  wait:   python scripts/remote_job.py wait {job}")


def job_state(host: Host, jobs: list[str]) -> list[dict]:
    if not jobs:
        return []
    root = shlex.quote(host.root + "/jobs")
    script = (f"cd {root} 2>/dev/null || exit 0; for j in {' '.join(shlex.quote(j) for j in jobs)}; do "
              f"s=$(docker inspect -f '{{{{.State.Status}}}} {{{{.State.ExitCode}}}}' {CONTAINER_PREFIX}$j 2>/dev/null) || s='gone -'; "
              f"e=$(cat $j/out/exit_code 2>/dev/null || echo -); "
              f"a=$(cat $j/out/started_at 2>/dev/null || echo -); "
              f"b=$(cat $j/out/finished_at 2>/dev/null || echo -); "
              f"printf '%s\\t%s\\t%s\\t%s\\t%s\\n' \"$j\" \"$s\" \"$e\" \"$a\" \"$b\"; done")
    rows = []
    for line in host.out(script).splitlines():
        fields = [x.strip() or "-" for x in line.split("\t")]
        if len(fields) != 5:
            continue
        j, s, e, a, b = fields
        status, _, cexit = s.partition(" ")
        if e != "-":
            state = "done" if e == "0" else f"failed({e})"
        elif status in ("running", "created", "restarting"):
            state = status
        elif status == "gone":
            state = "lost"  # no container and no exit code: removed or never started
        else:
            state = f"killed({cexit})"  # container ended without entry.sh recording an exit
        rows.append({"job": j, "state": state, "started": a, "finished": b})
    return rows


def all_jobs(host: Host) -> list[str]:
    txt = host.out(f"ls -1 {shlex.quote(host.root + '/jobs')} 2>/dev/null; true")
    return sorted(l for l in txt.split() if JOB_RE.match(l))


def check_job(job: str) -> str:
    if not JOB_RE.match(job):
        fail(f"bad job id {job!r}")
    return job


def cmd_list(host: Host, args) -> None:
    jobs = all_jobs(host)[-args.last:]
    rows = job_state(host, jobs)
    if args.json:
        print(json.dumps(rows, indent=2))
        return
    for r in rows:
        print(f"{r['job']:<48} {r['state']:<12} {r['started']:<21} {r['finished']}")


def cmd_logs(host: Host, args) -> None:
    job = check_job(args.job)
    log = shlex.quote(host.job_dir(job) + "/out/log.txt")
    if args.follow:
        host.run(f"tail -n {int(args.n)} -F {log}", capture=False, check=False)
    else:
        sys.stdout.write(host.out(f"tail -n {int(args.n)} {log}"))


def fetch_tree(host: Host, remote_dir: str, member: str, dest: Path) -> None:
    """Copy remote_dir/member into dest/member (tar over ssh)."""
    dest.mkdir(parents=True, exist_ok=True)
    proc = host.popen(f"cd {shlex.quote(remote_dir)} && tar -cf - {shlex.quote(member)}",
                      stdout=subprocess.PIPE)
    with tarfile.open(fileobj=proc.stdout, mode="r|") as tar:
        tar.extractall(dest, filter="data")
    if proc.wait() != 0:
        fail(f"fetch of {remote_dir}/{member} failed")


def cmd_fetch(host: Host, data_root: Path, args, job: str | None = None) -> Path:
    job = check_job(job or args.job)
    dest = data_root / LOCAL_JOBS_DIR / job
    fetch_tree(host, host.job_dir(job), "out", dest)
    (dest / "job.json").write_bytes(host.run(f"cat {shlex.quote(host.job_dir(job))}/job.json").stdout)
    print(dest)
    return dest


def cmd_wait(host: Host, data_root: Path, args) -> None:
    job = check_job(args.job)
    delay = 15.0
    while True:
        rows = job_state(host, [job])
        if not rows:
            fail(f"no job {job} on {host.name}")
        state = rows[0]["state"]
        if state not in ("running", "created", "restarting"):
            break
        time.sleep(delay)
        delay = min(delay * 1.5, args.max_interval)
    dest = cmd_fetch(host, data_root, args, job)
    info(f"{job}: {state}")
    log = dest / "out" / "log.txt"
    if log.exists():
        tail = log.read_text("utf-8", errors="replace").splitlines()[-20:]
        info("--- last lines of log.txt ---\n" + "\n".join(tail))
    sys.exit(0 if state == "done" else 1)


def cmd_pull(host: Host, data_root: Path, args) -> None:
    for p in args.paths:
        rx = data_path_regex(data_root)
        _, seen = rewrite_text(p, rx)
        rel = seen[0] if seen else rel_data_arg(p) or p.replace("\\", "/").strip("/")
        fetch_tree(host, host.data, rel, data_root)
        print(data_root / rel)


def cmd_push(host: Host, data_root: Path, args) -> None:
    rx = data_path_regex(data_root)
    rels = []
    for p in args.paths:
        _, seen = rewrite_text(p, rx)
        rel = seen[0] if seen else rel_data_arg(p) or p.replace("\\", "/").strip("/")
        if not (data_root / rel).exists():
            fail(f"{data_root / rel} does not exist")
        rels.append(rel)
    sync_data(host, data_root, rels, max_gib=float("inf"))  # explicit: no ceiling


def cmd_kill(host: Host, args) -> None:
    job = check_job(args.job)
    host.run(f"docker stop -t 10 {CONTAINER_PREFIX}{job}")
    print(f"stopped {job}")


def cmd_rm(host: Host, args) -> None:
    for job in map(check_job, args.jobs):
        state = job_state(host, [job])
        if state and state[0]["state"] in ("running", "created", "restarting"):
            fail(f"{job} is still running; kill it first")
        host.run(f"docker rm {CONTAINER_PREFIX}{job} >/dev/null 2>&1; "
                 f"rm -rf {shlex.quote(host.job_dir(job))}")
        print(f"removed {job}")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--host", default=os.environ.get("TICHU_JOBS_HOST", "unraid"))
    p.add_argument("--root", default=os.environ.get("TICHU_JOBS_ROOT", "/mnt/user/tichu"))
    p.add_argument("--user", default=None,
                   help="uid:gid for the container (default TICHU_JOBS_USER, else 99:100; local: root)")
    p.add_argument("--data", default=os.environ.get("TICHU_DATA"), help="local data dir")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("submit", help="start a job: submit [opts] -- <command...>")
    s.add_argument("--name", help="job name suffix (default: the script/module name)")
    s.add_argument("--cpus", type=float, default=None, help="docker --cpus limit")
    s.add_argument("--memory", default=None, help="docker --memory limit, e.g. 24g")
    s.add_argument("--input", action="append", help="extra data path to upload (repeatable)")
    s.add_argument("--no-sync", action="store_true", help="skip data uploads")
    s.add_argument("--max-upload-gib", type=float, default=5.0,
                   help="refuse to upload more than this per submit (default 5)")
    s.add_argument("--dry-run", action="store_true",
                   help="show the rewritten command and upload plan; start nothing")
    s.add_argument("command", nargs=argparse.REMAINDER)

    s = sub.add_parser("list", help="jobs and their state")
    s.add_argument("--last", type=int, default=20)
    s.add_argument("--json", action="store_true")

    s = sub.add_parser("logs", help="tail a job's log")
    s.add_argument("job")
    s.add_argument("-n", type=int, default=40)
    s.add_argument("-f", "--follow", action="store_true")

    s = sub.add_parser("wait", help="block until a job ends, then fetch it")
    s.add_argument("job")
    s.add_argument("--max-interval", type=float, default=300.0, help="max seconds between polls")

    s = sub.add_parser("fetch", help="copy a job's out/ + job.json to data/remote_jobs/<job>/")
    s.add_argument("job")

    s = sub.add_parser("pull", help="copy data paths a job wrote back into local data/")
    s.add_argument("paths", nargs="+")

    s = sub.add_parser("push", help="upload data paths (incremental)")
    s.add_argument("paths", nargs="+")

    sub.add_parser("image", help="build the image if needed and ship it to the host")

    s = sub.add_parser("kill", help="stop a running job")
    s.add_argument("job")

    s = sub.add_parser("rm", help="delete finished jobs (container + job dir) on the host")
    s.add_argument("jobs", nargs="+")

    args = p.parse_args(argv)
    user = args.user if args.user is not None else os.environ.get(
        "TICHU_JOBS_USER", "" if args.host == "local" else "99:100")
    host = Host(args.host, args.root, user)
    data_root = Path(args.data) if args.data else main_checkout_data()

    if args.cmd == "submit":
        cmd_submit(host, data_root, args)
    elif args.cmd == "list":
        cmd_list(host, args)
    elif args.cmd == "logs":
        cmd_logs(host, args)
    elif args.cmd == "wait":
        cmd_wait(host, data_root, args)
    elif args.cmd == "fetch":
        cmd_fetch(host, data_root, args)
    elif args.cmd == "pull":
        cmd_pull(host, data_root, args)
    elif args.cmd == "push":
        cmd_push(host, data_root, args)
    elif args.cmd == "image":
        print(ensure_image(host))
    elif args.cmd == "kill":
        cmd_kill(host, args)
    elif args.cmd == "rm":
        cmd_rm(host, args)


if __name__ == "__main__":
    main()
