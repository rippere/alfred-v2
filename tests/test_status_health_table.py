import alfred.cli as cli
import alfred.core.health as health_mod
from alfred.config import AlfredConfig
from alfred.core.health import Level
from typer.testing import CliRunner


def _cfg(tmp_path):
    vault = tmp_path / "vault"
    data = tmp_path / "data"
    (vault / "inbox").mkdir(parents=True)
    data.mkdir()
    return AlfredConfig(vault_path=vault, data_dir=data)


def _stub(monkeypatch, checks):
    def fake(cfg, now=None):
        return checks
    monkeypatch.setattr(health_mod, "collect_health", fake, raising=False)
    monkeypatch.setattr(cli, "collect_health", fake, raising=False)


def test_status_renders_health_and_drops_dead_rows(tmp_path, monkeypatch):
    cfg = _cfg(tmp_path)
    monkeypatch.setattr(cli, "_load", lambda path: cfg)
    _stub(monkeypatch, {
        "log_size_bytes": {"value": 1, "level": Level.GREEN},
        "inbox_backlog": {"value": 2, "level": Level.GREEN},
    })
    res = CliRunner().invoke(cli.app, ["status"])
    assert res.exit_code == 0, res.output
    out = res.output.lower()
    assert "milvus" not in out
    assert ("log_size_bytes" in out) or ("log size bytes" in out)
    assert ("inbox_backlog" in out) or ("inbox backlog" in out)


def test_status_exits_1_when_a_check_is_red(tmp_path, monkeypatch):
    cfg = _cfg(tmp_path)
    monkeypatch.setattr(cli, "_load", lambda path: cfg)
    _stub(monkeypatch, {
        "log_size_bytes": {"value": 1, "level": Level.GREEN},
        "inbox_backlog": {"value": 999, "level": Level.RED},
    })
    res = CliRunner().invoke(cli.app, ["status"])
    assert res.exit_code == 1, res.output
    assert "red" in res.output.lower()
