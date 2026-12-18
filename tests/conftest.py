import pytest


@pytest.fixture(scope="session")
def tiny_nets(tmp_path_factory):
    """Two tiny random exports, (subject kwargs, bc kwargs); skipped without tichu_rs."""
    import tichu_rust
    try:
        tichu_rust.load()
    except ImportError as e:
        pytest.skip(f"tichu_rs unavailable: {e}")
    from tests.tiny_exports import tiny_export
    root = tmp_path_factory.mktemp("tiny_nets")
    return tiny_export(root / "subject", seed=1), tiny_export(root / "bc", seed=2)
