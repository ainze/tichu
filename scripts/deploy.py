"""Build, push and deploy the inference image to the usolan VM and the home server. Stdlib only.

Port of usolan's scripts/deploy.mjs. The `tichu-inference` service runs on the
same VM, in the same compose project (~/usolan/docker-compose.yml), next to
the Nuxt backend `tichu_production` that calls it.

    python scripts/deploy.py --model cotrain_v8_reanchor_all_iter12160
        build HEAD + that export dir, push, then ask whether to deploy
    python scripts/deploy.py --model <dir> --deploy
        build, push and deploy without the menu (you still retype the tag)
    python scripts/deploy.py --tag 20261205-7c3ed7b-cotrain_v8_reanchor_all_iter12160
        deploy an existing image (promote / roll back) — no build
    ... --target vm|home|both
        where to deploy. The default is both, so the VM and the home server
        serve the same version. Use vm when the home server is down.

The image is code (HEAD) + weights (an export dir OUTSIDE the repo, passed as a
BuildKit named context see rust/Dockerfile). Tags are
`yyyyMMdd-<sha>-<model>`; the VM pins exact tags, there is no :latest.

One-time setup (ssh alias, AWS SSO, ECR helper, VM .env) is in docs/deploy.md.
"""

from __future__ import annotations

import argparse
import datetime as dt
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path

REGION = "eu-west-1"
# AWS credentials come from IAM Identity Center (SSO); no long-lived keys.
AWS_PROFILE = os.environ.get("AWS_PROFILE") or "admin"
os.environ["AWS_PROFILE"] = AWS_PROFILE  # inherited by every `aws` child
REGISTRY = "746783052363.dkr.ecr.eu-west-1.amazonaws.com"
IMAGE = "tichu"
PLATFORM = "linux/amd64"  # the VM's arch
SSH_HOST = os.environ.get("TICHU_SSH_HOST") or os.environ.get("USOLAN_SSH_HOST") or "uso"
SERVICE = "tichu-inference"
# The home server (docs/deploy.md → Home server).
HOME_SSH_HOST = os.environ.get("TICHU_HOME_SSH_HOST") or "tower"
HOME_NAME = "tichu-bot"
HOME_SIDECAR = os.environ.get("TICHU_HOME_SIDECAR") or "tichu-bot-wg"
HOME_ENV_FILE = os.environ.get("TICHU_HOME_ENV_FILE") or "/mnt/user/appdata/tichu-bot/bot.env"
TAG_KEY = "TICHU_INFERENCE_TAG"
# The weights live in the MAIN checkout's data/, not in a worktree.
DEFAULT_EXPORT_ROOT = Path(r"C:\workbench\tichu\data\export")
# policy.pt + the 3 standalone nets; rust/Dockerfile turns them into one file.
# ranges.safetensors: the ranges net Grandmaster deals its imagined hands with (ADR-0051),
# trained by scripts/train_ranges_net.py on self-play of the same net.
REQUIRED_WEIGHTS = ("policy.pt", "schupfen.pt", "tichu_call.pt", "grand_tichu_call.pt", "ranges.safetensors")
TAG_RE = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9._-]{0,127}$")

ROOT = Path(__file__).resolve().parent.parent


def fail(message: str) -> None:
    print(f"\n✖ {message}", file=sys.stderr)
    sys.exit(1)


def ask(prompt: str) -> str:
    try:
        return input(prompt).strip()
    except EOFError:
        fail("No answer (input closed) — nothing built or deployed.")
        raise  # unreachable


def confirm(question: str) -> bool:
    return ask(f"{question} [y/N] ").lower() in ("y", "yes")


def run(cmd: list[str], *, input_bytes: bytes | None = None) -> None:
    """Run with output streamed to the terminal; fail on non-zero exit."""
    try:
        res = subprocess.run(cmd, cwd=ROOT, input=input_bytes)
    except OSError as e:
        fail(f"{cmd[0]} could not be started: {e}")
    if res.returncode != 0:
        fail(f"{cmd[0]} {cmd[1]} exited with {res.returncode}")


def capture(cmd: list[str], *, allow_failure: bool = False) -> tuple[bool, str, str]:
    """Run and return (ok, stdout, stderr), trimmed; fail on non-zero unless allowed."""
    try:
        res = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace")
    except OSError as e:
        fail(f"{cmd[0]} could not be started: {e}")
    ok = res.returncode == 0
    if not ok and not allow_failure:
        fail(f"{' '.join(cmd)} failed:\n{res.stderr}")
    return ok, (res.stdout or "").strip(), (res.stderr or "").strip()


# ── preflights ────────────────────────────────────────────────────────────────
def preflight_aws() -> None:
    # Before any question or the build: an expired SSO session would otherwise
    # only surface after a multi-minute build.
    ok, out, err = capture(
        ["aws", "sts", "get-caller-identity", "--query", "Arn", "--output", "text"], allow_failure=True
    )
    if not ok:
        fail(
            f"AWS CLI isn't authenticated (profile '{AWS_PROFILE}'):\n{err}\n\n"
            f"Run:  aws sso login --profile {AWS_PROFILE}\nthen run the deploy again."
        )
    print(f"==> AWS: {out}")


def preflight_git() -> list[str]:
    dirty = capture(["git", "status", "--porcelain"])[1]
    if dirty:
        fail(f"Working tree has uncommitted changes — docker build would ship them under a SHA that doesn't contain them:\n{dirty}")
    warnings = []
    branch = capture(["git", "rev-parse", "--abbrev-ref", "HEAD"])[1]
    if branch != "main":
        warnings.append(f"You are on '{branch}', not 'main'.")
    ok, _, err = capture(["git", "fetch", "origin", "main", "--quiet"], allow_failure=True)
    if not ok:
        warnings.append(f"Could not fetch origin/main ({err.splitlines()[0] if err else '?'}) — can't tell if you're behind.")
    else:
        behind = int(capture(["git", "rev-list", "--count", "HEAD..origin/main"])[1] or 0)
        if behind > 0:
            warnings.append(f"HEAD is {behind} commit(s) behind origin/main.")
    return warnings


def preflight_model(export_root: Path, model: str) -> None:
    model_dir = export_root / model
    if not model_dir.is_dir():
        available = sorted(p.name for p in export_root.iterdir() if p.is_dir()) if export_root.is_dir() else []
        fail(f"No export dir '{model_dir}'.\nAvailable under {export_root}:\n  " + "\n  ".join(available or ["(none)"]))
    missing = [f for f in REQUIRED_WEIGHTS if not (model_dir / f).is_file()]
    if missing:
        fail(f"'{model_dir}' is missing {', '.join(missing)} — rust/Dockerfile needs all of {', '.join(REQUIRED_WEIGHTS)}.")


def new_tag(model: str) -> str:
    sha = capture(["git", "rev-parse", "--short", "HEAD"])[1]
    slug = re.sub(r"[^A-Za-z0-9_.-]", "-", model)
    return f"{dt.date.today():%Y%m%d}-{sha}-{slug}"[:128]


def assert_tag_in_ecr(tag: str) -> None:
    ok, _, err = capture(
        ["aws", "ecr", "describe-images", "--region", REGION, "--repository-name", IMAGE, "--image-ids", f"imageTag={tag}"],
        allow_failure=True,
    )
    if not ok:
        fail(f"Image {IMAGE}:{tag} not found in ECR:\n{err}")


def check_vm_cpu() -> None:
    # The Rust service stops at startup on a CPU without AVX2 (ADR-0049).
    ok, _, err = capture(["ssh", SSH_HOST, "grep -qw avx2 /proc/cpuinfo"], allow_failure=True)
    if not ok:
        fail(f"The VM's CPU has no AVX2, which the service needs (or ssh {SSH_HOST} failed):\n{err}")


def check_home() -> None:
    # Before the build and before the VM changes: a home server that can't take
    # the deploy would otherwise leave the two on different versions.
    # deploy-home.sh checks the same things again right before it acts.
    sidecar, env_file = shlex.quote(HOME_SIDECAR), shlex.quote(HOME_ENV_FILE)
    remote = (
        f"[ \"$(docker inspect -f '{{{{.State.Running}}}}' {sidecar} 2>/dev/null)\" = true ] || echo NO_SIDECAR; "
        f"grep -qsE '^TICHU_API_TOKEN=.+' {env_file} || echo NO_ENV_FILE; "
        "grep -qw avx2 /proc/cpuinfo || echo NO_AVX2; echo CHECKED"
    )
    _, out, err = capture(["ssh", "-o", "ConnectTimeout=15", HOME_SSH_HOST, remote], allow_failure=True)
    found = out.split()
    problems = []
    if "CHECKED" not in found:
        problems.append(f"could not check it over ssh {HOME_SSH_HOST}: {err or 'no output'}")
    if "NO_SIDECAR" in found:
        problems.append(f"the WireGuard container {HOME_SIDECAR} is not running")
    if "NO_ENV_FILE" in found:
        problems.append(f"{HOME_ENV_FILE} is missing or has no TICHU_API_TOKEN=")
    if "NO_AVX2" in found:
        problems.append("its CPU has no AVX2, which the service needs")
    if problems:
        fail("The home server can't take this deploy:\n  " + "\n  ".join(problems)
             + "\nNothing was built or deployed. See docs/deploy.md → Home server, "
             "or add --target vm to deploy to the VM only.")
    print(f"==> Home server ({HOME_SSH_HOST}): ready")


def report_vm_disk() -> None:
    # The VM's disk is small and every pulled image lands on it. Report only — shown before the build, so Ctrl+C is still cheap.
    ok, out, err = capture(
        ["ssh", SSH_HOST, "df -P -k \"$(docker info -f '{{.DockerRootDir}}' 2>/dev/null || echo /)\" | tail -n 1"],
        allow_failure=True,
    )
    if not ok:
        fail(f"Could not reach the VM over ssh {SSH_HOST} to check disk space:\n{err}")
    parts = out.split()
    size_k, avail_k, mount = int(parts[1]), int(parts[3]), parts[5]
    gb = lambda k: f"{k / 1024 / 1024:.1f}"  # noqa: E731
    print(f"\n==> VM disk ({mount}): {gb(avail_k)} GB free of {gb(size_k)} GB ({round(avail_k / size_k * 100)}% free)")


# ── deploy ───────────────────────────────────────────────────────────────────
def deploy(tag: str) -> tuple[int, dict]:
    """Point the service at `tag` over ssh; returns (exit code, parsed markers)."""
    print(f"\n==> Deploying {tag} to {SERVICE} via ssh {SSH_HOST}")
    # Bytes with LF endings: a CRLF script breaks `bash -s` on the VM.
    script = (ROOT / "scripts" / "deploy-remote.sh").read_bytes().replace(b"\r\n", b"\n")
    remote_cmd = " ".join(["bash", "-s", "--", TAG_KEY, SERVICE, IMAGE, tag, REGISTRY, REGION])
    state: dict = {"previous_tag": None, "missing_key": False, "not_interpolated": False, "healthy": False}
    proc = subprocess.Popen(["ssh", SSH_HOST, remote_cmd], cwd=ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    assert proc.stdin and proc.stdout
    proc.stdin.write(script)
    proc.stdin.close()
    for raw in proc.stdout:
        line = raw.decode("utf-8", errors="replace").rstrip("\r\n")
        if line.startswith("@@PREVIOUS_TAG="):
            state["previous_tag"] = line.split("=", 1)[1]
        elif line == "@@MISSING_KEY":
            state["missing_key"] = True
        elif line == "@@NOT_INTERPOLATED":
            state["not_interpolated"] = True
        elif line == "@@HEALTHY":
            state["healthy"] = True
        else:
            print(line, flush=True)
    return proc.wait(), state


def deploy_home(tag: str, password: str) -> tuple[int, dict]:
    """Run `tag` on the home server over ssh; returns (exit code, parsed markers)."""
    print(f"\n==> Deploying {tag} to {HOME_NAME} on the home server via ssh {HOME_SSH_HOST}")
    script = (ROOT / "scripts" / "deploy-home.sh").read_bytes().replace(b"\r\n", b"\n")
    # The password travels on stdin, in front of the script, never on a command line.
    if "'" in password:
        fail("Unexpected character in the ECR password.")
    head = f"ECR_PASSWORD='{password}'\n".encode()
    ref = f"{REGISTRY}/{IMAGE}:{tag}"
    remote_cmd = " ".join(["bash", "-s", "--", HOME_NAME, HOME_SIDECAR, ref, REGISTRY, HOME_ENV_FILE])
    state: dict = {"previous_ref": None, "no_sidecar": False, "no_env_file": False, "healthy": False}
    proc = subprocess.Popen(["ssh", HOME_SSH_HOST, remote_cmd], cwd=ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    assert proc.stdin and proc.stdout
    proc.stdin.write(head + script)
    proc.stdin.close()
    for raw in proc.stdout:
        line = raw.decode("utf-8", errors="replace").rstrip("\r\n")
        if line.startswith("@@PREVIOUS_REF="):
            state["previous_ref"] = line.split("=", 1)[1] or None
        elif line == "@@NO_SIDECAR":
            state["no_sidecar"] = True
        elif line == "@@NO_ENV_FILE":
            state["no_env_file"] = True
        elif line == "@@HEALTHY":
            state["healthy"] = True
        else:
            print(line, flush=True)
    return proc.wait(), state


def finish_home(tag: str, *, vm_updated: bool) -> None:
    split = (
        f"\n{SERVICE} on the VM already runs {tag}, so the two may now differ. The website skips the home "
        f"server only if its model differs, not for older code with the same model.\nTry the home server again with: python scripts/deploy.py --target home --tag {tag}"
        if vm_updated else ""
    )
    ok, password, err = capture(["aws", "ecr", "get-login-password", "--region", REGION], allow_failure=True)
    if not ok:
        fail(f"Could not get an ECR login for the home server:\n{err}{split}")
    code, state = deploy_home(tag, password)
    prev = state["previous_ref"]
    prev_tag = prev.rsplit(":", 1)[-1] if prev else None
    only = "" if vm_updated else "--target home "
    rollback = f"Roll back with: python scripts/deploy.py {only}--tag {prev_tag}" if prev_tag else ""
    if state["no_sidecar"]:
        fail(f"The WireGuard container {HOME_SIDECAR} is not running on the home server. "
             f"Do the one-time home setup in docs/deploy.md. Nothing was changed there.{split}")
    if state["no_env_file"]:
        fail(f"{HOME_ENV_FILE} on the home server is missing or has no TICHU_API_TOKEN=. "
             f"Do the one-time home setup in docs/deploy.md. Nothing was changed there.{split}")
    if code != 0 or not state["healthy"]:
        fail(f"Home deploy failed (exit {code}).{split}\n{rollback}")
    print(f"\n✔ {HOME_NAME} (home): {prev_tag or '?'} → {tag} (healthy)")
    if prev_tag and prev_tag != tag and not vm_updated:
        print(f"  {rollback}")


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # ✔/✖ on a cp1252 console
        sys.stderr.reconfigure(encoding="utf-8")

    p = argparse.ArgumentParser(description="Build, push and deploy the tichu inference image.")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--model", help="export dir name to bake (build path)")
    src.add_argument("--tag", help="existing ECR tag to deploy (promote / roll back, no build)")
    p.add_argument("--export-root", type=Path, default=DEFAULT_EXPORT_ROOT, help=f"default {DEFAULT_EXPORT_ROOT}")
    p.add_argument("--deploy", action="store_true", help="deploy after the build without the menu")
    p.add_argument("--target", choices=("vm", "home", "both"), default="both",
                   help="where to deploy (default: both, so they run the same version)")
    args = p.parse_args()
    to_vm = args.target in ("vm", "both")
    to_home = args.target in ("home", "both")
    where = " and ".join(([f"{SERVICE} (VM)"] if to_vm else []) + ([f"{HOME_NAME} (home)"] if to_home else []))

    if args.tag and not TAG_RE.match(args.tag):
        fail(f"Not a valid image tag: {args.tag}")

    # Every question is asked here, before anything slow or side-effecting, so
    # after the last answer the script can be left alone to build and deploy.
    build = args.model is not None
    if build:
        preflight_model(args.export_root, args.model)
    preflight_aws()
    if build:
        warnings = preflight_git()
        if warnings:
            print("\n⚠ " + "\n⚠ ".join(warnings))
            if not confirm("Build anyway?"):
                fail("Aborted.")
        tag = new_tag(args.model)  # fixed now: the clean-tree check guarantees HEAD is what gets built
    else:
        tag = args.tag
        assert_tag_in_ecr(tag)

    do_deploy = not build or args.deploy
    if build and not args.deploy:
        print(f"\nBuild {tag}, then:")
        print(f"  1) deploy to production ({where})")
        print("  0) build and push only")
        do_deploy = ask("> ") == "1"

    if do_deploy:
        typed = ask(f"\nProduction deploy to {where}. Retype the tag to confirm ({tag}): ")
        if typed != tag:
            fail("Tag did not match — nothing built or deployed.")
        if build and to_vm:
            check_vm_cpu()
        if to_home:
            check_home()
        if to_vm:
            report_vm_disk()

    print(
        f"\n==> {'Build ' + tag if build else 'Image ' + tag}"
        + (f" → {where}" if do_deploy else " (build and push only)")
        + ". No more questions from here."
    )

    if build:
        print("==> Logging in to ECR")
        password = capture(["aws", "ecr", "get-login-password", "--region", REGION])[1]
        run(["docker", "login", "--username", "AWS", "--password-stdin", REGISTRY], input_bytes=password.encode())
        print(f"==> Building {IMAGE}:{tag} for {PLATFORM} (model {args.model}) and pushing")
        run([
            "docker", "buildx", "build", "--pull", "--push",
            "--platform", PLATFORM,
            "-f", str(ROOT / "rust" / "Dockerfile"),
            "--build-context", f"models={args.export_root}",
            "--build-arg", f"MODEL={args.model}",
            "-t", f"{REGISTRY}/{IMAGE}:{tag}",
            str(ROOT / "rust"),
        ])
        print(f"\n✔ Pushed {IMAGE}:{tag}")

    if not do_deploy:
        print(f"\nNot deployed. Later: python scripts/deploy.py --tag {tag}")
        return

    if not to_vm:
        finish_home(tag, vm_updated=False)
        return

    code, state = deploy(tag)
    prev = state["previous_tag"]
    rollback = f"Roll back with: python scripts/deploy.py --tag {prev}" if prev else ""
    untouched = " The home server was not touched." if to_home else ""
    if state["missing_key"]:
        fail(f"~/usolan/.env on the VM has no {TAG_KEY}= line. Do the one-time VM setup in docs/deploy.md. Nothing was changed.")
    if state["not_interpolated"]:
        fail(f"~/usolan/docker-compose.yml still hardcodes the {SERVICE} image instead of using ${{{TAG_KEY}}}. "
             "Do the one-time VM setup in docs/deploy.md. Nothing was changed.")
    if code != 0:
        fail(f"Deploy to the VM failed (exit {code}).{untouched}\n{rollback}")
    if not state["healthy"]:
        # Exit 0 without the marker = the remote script ended early (it once
        # did: a stdin-reading command swallowed the rest of `bash -s`).
        fail(f"The remote script exited 0 but never reported {SERVICE} healthy; the deploy did not complete.{untouched}\n{rollback}")

    print(f"\n✔ {SERVICE}: {prev or '?'} → {tag} (healthy)")
    if prev and prev != tag:
        print(f"  {rollback}")
    print("  Check the /health contract above (featurizer_version, requires_v7/v8) matches what tichu-nuxt sends.")
    if to_home:
        # After the VM, so the home server never serves a model the VM does not:
        # the website keeps a home server with another model (not other code) out of play.
        finish_home(tag, vm_updated=True)
        print(f"\n✔ The VM and the home server both run {tag}")


if __name__ == "__main__":
    main()
