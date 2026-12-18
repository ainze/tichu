import importlib
import subprocess
import sys


def test_tichu_training_importable():
    import tichu_training  # noqa: F401


def test_tichu_eval_importable():
    import tichu_eval  # noqa: F401


_CLI_COMMANDS = [
    "parse_bsw",
    "compute_trueskill",
    "train_bc",
    "train_calls",
    "train_schupfen",
    "train_cotrain",
    "materialise_bc",
    "drift_benchmark",
    "export_model",
]


def test_the_card_helpers_have_no_ml_imports():
    # Run in a subprocess so we can inspect sys.modules after import without
    # contamination from whatever the test runner itself has loaded.
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import tichu_training.cards.slots, sys; "
            "ml_libs = [m for m in sys.modules if m.split('.')[0] in ('torch', 'numpy', 'tensorflow', 'jax')]; "
            "print(ml_libs)",
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    loaded = eval(result.stdout.strip())
    assert loaded == [], f"tichu_training.cards pulled in ML libraries: {loaded}"


def test_cli_entry_points_exit_zero_on_help():
    for cmd in _CLI_COMMANDS:
        result = subprocess.run(
            [sys.executable, "-m", f"tichu_training.cli.{cmd.replace('-', '_')}", "--help"],
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0, (
            f"`{cmd} --help` exited {result.returncode}:\n{result.stderr}"
        )
