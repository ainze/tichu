"""Path rewriting in scripts/remote_job.py: Windows data paths -> /work/data."""

from pathlib import Path

from scripts.remote_job import data_path_regex, image_tag, new_job_id, rel_data_arg, rewrite_text

RX = data_path_regex(Path(r"C:\workbench\tichu\data"))


def test_backslash_arg_is_remapped_and_reported():
    out, seen = rewrite_text(r"C:\workbench\tichu\data\export\cotrain_v8", RX)
    assert out == "/work/data/export/cotrain_v8"
    assert seen == ["export/cotrain_v8"]


def test_forward_slash_and_case_insensitive():
    out, seen = rewrite_text("c:/Workbench/tichu/data/full_pool.parquet", RX)
    assert out == "/work/data/full_pool.parquet"
    assert seen == ["full_pool.parquet"]


def test_yaml_value_and_python_strings():
    yaml = "pool: C:\\workbench\\tichu\\data\\pool.parquet\n  ckpt: 'C:\\workbench\\tichu\\data\\export\\x\\policy.pt'\n"
    out, seen = rewrite_text(yaml, RX)
    assert out == "pool: /work/data/pool.parquet\n  ckpt: '/work/data/export/x/policy.pt'\n"
    assert seen == ["pool.parquet", "export/x/policy.pt"]
    # doubled backslashes inside a non-raw Python string
    out, seen = rewrite_text('ROOT = "C:\\\\workbench\\\\tichu\\\\data\\\\export"', RX)
    assert out == 'ROOT = "/work/data/export"'
    assert seen == ["export"]


def test_bare_root_and_lookalikes():
    out, seen = rewrite_text(r'Path(r"C:\workbench\tichu\data")', RX)
    assert out == 'Path(r"/work/data")' and seen == []
    # a sibling dir that merely starts with "data" is not the data root
    text = r"C:\workbench\tichu\data_old\x"
    assert rewrite_text(text, RX) == (text, [])


def test_rel_data_arg():
    assert rel_data_arg("data/export/x/") == "export/x"
    assert rel_data_arg(r".\data\pool.parquet") == "pool.parquet"
    assert rel_data_arg("/work/data/a/b") == "a/b"
    assert rel_data_arg("configs/x.yaml") is None
    assert rel_data_arg("data/") is None


def test_job_id_uses_module_name():
    jid = new_job_id(None, ["python", "-m", "scripts.run_export_ab", "--a", "x"])
    assert jid.endswith("-run_export_ab")
    assert new_job_id("my job!", ["python"]).endswith("-my-job")


def test_image_tag_is_content_addressed():
    assert image_tag().startswith("tichu-jobs:") and len(image_tag().split(":")[1]) == 12
