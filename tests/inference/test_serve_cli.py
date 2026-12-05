"""serve_inference CLI — config wiring + in-process smoke."""

from pathlib import Path

import pytest
import torch
import yaml
from fastapi.testclient import TestClient

from tichu_export.torchscript import export_torchscript
from tichu_inference.cli.serve import build_app_for_config, main


def _dummy_artifact(tmp_path: Path, name: str) -> Path:
    from tichu_training.action_space import ACTION_SPACE_SIZE, ACTION_SPACE_VERSION
    from tichu_training.featurizer import FEATURIZER_OUTPUT_DIM, FEATURIZER_VERSION

    class M(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.f = torch.nn.Linear(FEATURIZER_OUTPUT_DIM, ACTION_SPACE_SIZE)
            self.pc = torch.nn.Linear(FEATURIZER_OUTPUT_DIM, 3)
            self.wr = torch.nn.Linear(FEATURIZER_OUTPUT_DIM, 14)
            self.dg = torch.nn.Linear(FEATURIZER_OUTPUT_DIM, 2)

        def forward(self, features, skill):
            return {"play": self.f(features), "schupfen": self.pc(features),
                    "wish": self.wr(features), "dragon_assignment": self.dg(features)}

    torch.manual_seed(0)
    out = tmp_path / f"{name}.pt"
    # Track the live module constants — see test_ml_agent.py for the
    # contract: dummy artifacts paired with the MLAgent loader must
    # stamp the version the loader is expecting.
    export_torchscript(
        M(),
        example_inputs=(torch.randn(1, FEATURIZER_OUTPUT_DIM), torch.tensor([0], dtype=torch.long)),
        featurizer_version=FEATURIZER_VERSION,
        action_space_version=ACTION_SPACE_VERSION,
        output_path=out,
    )
    return out


def _write_config(tmp_path: Path) -> Path:
    cfg = {
        "agents": {
            "easy": {"factory": "rule"},
            "medium": {"factory": "ml", "checkpoint": str(_dummy_artifact(tmp_path, "medium"))},
            "hard": {"factory": "ml", "checkpoint": str(_dummy_artifact(tmp_path, "hard"))},
            "master": {"factory": "ml", "checkpoint": str(_dummy_artifact(tmp_path, "master"))},
        },
        "port": 8000,
    }
    path = tmp_path / "serve.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return path


def test_build_app_for_config_returns_working_app(tmp_path):
    cfg_path = _write_config(tmp_path)
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    app = build_app_for_config(cfg)
    client = TestClient(app)
    r = client.get("/health")
    assert r.status_code == 200
    assert set(r.json()["agents"]) == {"easy", "medium", "hard", "master"}


def test_missing_config_file_exits_nonzero(tmp_path):
    rc = main(["--config", str(tmp_path / "does_not_exist.yaml")])
    assert rc != 0


def test_main_with_no_serve_does_not_bind_port(tmp_path):
    cfg = _write_config(tmp_path)
    rc = main(["--config", str(cfg), "--no-serve"])
    assert rc == 0


# --- v7 strict mode (ADR-0044) -------------------------------------------------

def test_require_v7_defaults_off(tmp_path):
    """A config that says nothing keeps serving the current, pre-v7 client."""
    cfg = yaml.safe_load(_write_config(tmp_path).read_text(encoding="utf-8"))
    client = TestClient(build_app_for_config(cfg))

    assert client.get("/health").json()["requires_v7"] is False


def test_require_v7_flag_turns_strict_mode_on(tmp_path):
    """The flag is the deploy-time switch: it flips the moment the client ships
    the Rich History Block, turning a silent input degradation into a 400."""
    cfg_path = _write_config(tmp_path)
    rc = main(["--config", str(cfg_path), "--require-v7", "--no-serve"])
    assert rc == 0

    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    cfg["require_v7"] = True
    client = TestClient(build_app_for_config(cfg))
    assert client.get("/health").json()["requires_v7"] is True


def test_require_v7_can_be_set_in_the_config_file(tmp_path):
    """Deployments pin it in YAML rather than in a process supervisor's argv."""
    cfg_path = _write_config(tmp_path)
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    cfg["require_v7"] = True
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")

    assert main(["--config", str(cfg_path), "--no-serve"]) == 0
    client = TestClient(build_app_for_config(
        yaml.safe_load(cfg_path.read_text(encoding="utf-8"))))
    assert client.get("/health").json()["requires_v7"] is True


# --- v8 strict mode (ADR-0046 point 4, #102) -----------------------------------

def _health_after_main(monkeypatch, argv):
    """Run `main(argv)` and return /health of the app it actually built."""
    import tichu_inference.cli.serve as serve

    built = {}
    real = serve.build_app_for_config

    def capture(config):
        built["app"] = real(config)
        return built["app"]

    monkeypatch.setattr(serve, "build_app_for_config", capture)
    assert serve.main(argv) == 0
    return TestClient(built["app"]).get("/health").json()


def test_require_v8_defaults_off(tmp_path, monkeypatch):
    health = _health_after_main(
        monkeypatch, ["--config", str(_write_config(tmp_path)), "--no-serve"])
    assert health["requires_v8"] is False


def test_require_v8_flag_turns_strict_mode_on(tmp_path, monkeypatch):
    health = _health_after_main(monkeypatch, [
        "--config", str(_write_config(tmp_path)), "--require-v8", "--no-serve"])
    assert health["requires_v8"] is True


def test_require_v8_can_be_set_in_the_config_file(tmp_path, monkeypatch):
    cfg_path = _write_config(tmp_path)
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    cfg["require_v8"] = True
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    health = _health_after_main(monkeypatch, ["--config", str(cfg_path), "--no-serve"])
    assert health["requires_v8"] is True
