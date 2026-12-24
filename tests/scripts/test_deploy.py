"""Tests for where scripts/deploy.py deploys to, with ssh, aws and docker faked."""

import sys

import pytest

import scripts.deploy as deploy

TAG = "20270101-abc1234-new_model"
OLD = "20261201-0000000-old_model"


@pytest.fixture
def run(monkeypatch):
    """Run main() with faked steps; returns (calls made, exit code)."""

    def _run(*argv, home_ready=True, vm_ok=True, home_ok=True):
        calls = []

        def capture(cmd, *, allow_failure=False):
            if cmd[0] == "ssh" and cmd[-2] == deploy.HOME_SSH_HOST:
                calls.append("check_home")
                return True, "CHECKED" if home_ready else "NO_SIDECAR\nCHECKED", ""
            return True, "out", ""

        def deploy_vm(tag):
            calls.append(("vm", tag))
            return (0 if vm_ok else 4), {
                "previous_tag": OLD, "missing_key": False, "not_interpolated": False, "healthy": vm_ok,
            }

        def deploy_home(tag, password):
            calls.append(("home", tag))
            return (0 if home_ok else 4), {
                "previous_ref": f"registry/tichu:{OLD}", "no_sidecar": False, "no_env_file": False, "healthy": home_ok,
            }

        monkeypatch.setattr(deploy, "capture", capture)
        monkeypatch.setattr(deploy, "deploy", deploy_vm)
        monkeypatch.setattr(deploy, "deploy_home", deploy_home)
        monkeypatch.setattr(deploy, "report_vm_disk", lambda: None)
        monkeypatch.setattr(deploy, "ask", lambda prompt: TAG)
        monkeypatch.setattr(sys, "argv", ["deploy.py", "--tag", TAG, *argv])
        try:
            deploy.main()
        except SystemExit as e:
            return calls, e.code
        return calls, 0

    return _run


def test_default_deploys_the_same_tag_to_both(run):
    assert run() == (["check_home", ("vm", TAG), ("home", TAG)], 0)


@pytest.mark.parametrize(
    ("target", "expected"),
    [("vm", [("vm", TAG)]), ("home", ["check_home", ("home", TAG)])],
)
def test_target_limits_the_deploy_to_one_server(run, target, expected):
    assert run("--target", target) == (expected, 0)


def test_home_not_ready_stops_before_the_vm_changes(run, capsys):
    assert run(home_ready=False) == (["check_home"], 1)
    assert "--target vm" in capsys.readouterr().err


def test_failed_vm_deploy_leaves_home_alone(run, capsys):
    assert run(vm_ok=False) == (["check_home", ("vm", TAG)], 1)
    assert "home server was not touched" in capsys.readouterr().err


def test_failed_home_deploy_says_how_to_match_the_vm(run, capsys):
    assert run(home_ok=False) == (["check_home", ("vm", TAG), ("home", TAG)], 1)
    err = capsys.readouterr().err
    assert f"--target home --tag {TAG}" in err
    assert f"deploy.py --tag {OLD}" in err
