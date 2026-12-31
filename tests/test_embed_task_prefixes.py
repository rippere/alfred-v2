import asyncio
from types import SimpleNamespace as NS

import pytest

from alfred.config import _CONSUMED_KEYS, AlfredConfig
from alfred.daemons.surveyor import SurveyorDaemon
from alfred.query.engine import QueryEngine, QueryStageError
from alfred.store.state import StateStore


@pytest.mark.parametrize("flag", [None, False, True])
def test_embed_task_prefixes(tmp_path, flag):
    (tmp_path / "v").mkdir()
    (tmp_path / "v/n.md").write_text("---\ntype: note\n---\nShort body now.\n")
    conf = tmp_path / "c.yaml"
    text = f"vault:\n  path: {tmp_path}/v\n"
    if flag is not None:
        text += f"ollama:\n  embed_task_prefixes: {flag}\n"
    conf.write_text(text)
    cfg = AlfredConfig.load(conf)
    assert cfg.embed_task_prefixes is bool(flag)
    assert ("ollama", "embed_task_prefixes") in _CONSUMED_KEYS
    docs, rows, seen = [], [], []

    async def embed(t):
        docs.append(t)
        return [0.1]

    state = StateStore(tmp_path / "state.json")
    state.load()
    d = SurveyorDaemon(cfg, state, asyncio.Queue(), NS(upsert_many=rows.extend))
    d._embedder, d._bm25 = NS(embed=embed), NS(is_fitted=False)
    asyncio.run(d._tick())
    p = "search_document: " if flag else ""
    assert rows and docs == [p + r["text"] for r in rows]

    q = QueryEngine(cfg)
    q._embedder = NS(embed=lambda t: seen.append(t) or [0.1])
    q._keyword_terms = lambda t: seen.append(t) or []
    q._store = NS()
    with pytest.raises(QueryStageError):
        q.query("hello")
    p = "search_query: " if flag else ""
    assert seen == [p + "hello", "hello"]
