"""Queries can embed on a second Ollama, falling back to the main one."""
import httpx
import pytest

from alfred.config import AlfredConfig, LocalOnlyViolation
from alfred.query.engine import QueryEngine

MAIN = "http://127.0.0.1:11434"
SECOND = "http://127.0.0.1:11435"


def _cfg(tmp_path, extra="", head=""):
    (tmp_path / "v").mkdir(exist_ok=True)
    conf = tmp_path / "c.yaml"
    conf.write_text(f"{head}vault:\n  path: {tmp_path}/v\nollama:\n  base_url: {MAIN}\n{extra}")
    return AlfredConfig.load(conf)


def _post(monkeypatch, down=()):
    seen = []

    def post(url, json, timeout):
        seen.append(url)
        if any(url.startswith(d) for d in down):
            raise httpx.ReadTimeout("")
        return httpx.Response(200, json={"embedding": [0.5]}, request=httpx.Request("POST", url))

    monkeypatch.setattr(httpx, "post", post)
    return seen


@pytest.mark.parametrize("extra,down,expected", [
    ("", (), [MAIN]),
    (f"  query_embed_base_url: {SECOND}/\n", (), [SECOND]),
    (f"  query_embed_base_url: {SECOND}\n", (SECOND,), [SECOND, MAIN]),
])
def test_which_ollama_embeds_a_query(tmp_path, monkeypatch, extra, down, expected):
    seen = _post(monkeypatch, down)
    assert QueryEngine(_cfg(tmp_path, extra))._get_embedder().embed("q") == [0.5]
    assert seen == [f"{u}/api/embeddings" for u in expected]


def test_no_second_url_means_no_retry(tmp_path, monkeypatch):
    seen = _post(monkeypatch, (MAIN,))
    with pytest.raises(httpx.ReadTimeout):
        QueryEngine(_cfg(tmp_path))._get_embedder().embed("q")
    assert len(seen) == 1


def test_local_only_vault_refuses_a_remote_query_url(tmp_path):
    with pytest.raises(LocalOnlyViolation):
        _cfg(tmp_path, "  query_embed_base_url: http://10.0.0.9:11434\n", "local_only: true\n")
