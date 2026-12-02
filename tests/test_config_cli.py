import os

import pytest

from mmrag.cli import build_parser
from mmrag.config import Settings, get_openai_api_key, load_dotenv_if_present


def test_yaml_overrides(tmp_path):
    cfg = tmp_path / "c.yaml"
    cfg.write_text("chunk_size: 123\ntopic: badminton\nunknown_key: 1\n", encoding="utf-8")
    s = Settings.from_yaml(cfg)
    assert s.chunk_size == 123 and s.topic == "badminton"
    assert s.extra == {"unknown_key": 1}
    assert Settings.from_yaml(None).chunk_size == 300


def test_default_yaml_matches_dataclass():
    repo_cfg = os.path.join(os.path.dirname(__file__), "..", "configs", "default.yaml")
    assert Settings.from_yaml(repo_cfg) == Settings()


def test_missing_api_key_raises(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="OPENAI_API_KEY"):
        get_openai_api_key()


def test_dotenv_loader_does_not_override(monkeypatch, tmp_path):
    env = tmp_path / ".env"
    env.write_text("# comment\nMMRAG_TEST_A=\"one\"\nMMRAG_TEST_B=two\n", encoding="utf-8")
    monkeypatch.setenv("MMRAG_TEST_B", "keep")
    monkeypatch.delenv("MMRAG_TEST_A", raising=False)
    load_dotenv_if_present(env)
    assert os.environ["MMRAG_TEST_A"] == "one"
    assert os.environ["MMRAG_TEST_B"] == "keep"
    monkeypatch.delenv("MMRAG_TEST_A")


def test_cli_parses_commands():
    p = build_parser()
    a = p.parse_args(["text", "query", "what is x?", "--generator", "bart"])
    assert (a.pipeline, a.action, a.generator) == ("text", "query", "bart")
    a = p.parse_args(["mm", "index", "a.pdf", "b.pdf", "--variant", "open-source"])
    assert a.pdfs == ["a.pdf", "b.pdf"] and a.variant == "open-source"
    with pytest.raises(SystemExit):
        p.parse_args(["mm", "index", "a.pdf", "--variant", "bogus"])
