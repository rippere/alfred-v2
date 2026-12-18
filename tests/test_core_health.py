import dataclasses
import json
from datetime import datetime, timedelta, timezone

LEVELS = {'GREEN', 'YELLOW', 'RED', 'UNKNOWN'}
NOW = datetime(2026, 12, 18, 12, 0, tzinfo=timezone.utc)


def _cfg(tmp_path):
    from alfred.config import AlfredConfig
    vault = tmp_path / 'vault'
    data = tmp_path / 'data'
    (vault / 'inbox').mkdir(parents=True)
    data.mkdir()
    return AlfredConfig(vault_path=vault, data_dir=data)


def _lvl(v):
    lv = v['level']
    return str(getattr(lv, 'value', lv)).upper()


def _keys(h, subs, exclude=()):
    ks = [k for k in h if any(s in k.lower() for s in subs) and not any(e in k.lower() for e in exclude)]
    assert ks, (subs, sorted(h))
    return ks


def _levels(h, subs, exclude=()):
    return {_lvl(h[k]) for k in _keys(h, subs, exclude)}


def _sweep(cfg, hours):
    ts = (NOW - timedelta(hours=hours)).isoformat()
    state = {'version': 1, 'janitor_sweeps': [{'timestamp': ts, 'files_with_issues': 0, 'autofixed': 0}]}
    (cfg.data_dir / 'state.json').write_text(json.dumps(state))


def test_shape(tmp_path):
    from alfred.core.health import collect_health
    h = collect_health(_cfg(tmp_path), NOW)
    assert isinstance(h, dict) and h
    for k, v in h.items():
        assert 'value' in v and 'level' in v, (k, v)
        assert _lvl(v) in LEVELS, (k, v)
    _keys(h, ('lance', 'version'))
    _keys(h, ('log',), ('backlog', 'inbox'))
    _keys(h, ('janitor', 'sweep'))
    _keys(h, ('inbox', 'backlog'))


def test_log_size_red_at_100mb(tmp_path):
    from alfred.core.health import collect_health
    cfg = _cfg(tmp_path)
    log = cfg.data_dir / 'alfred.log'
    log.write_text('started' + chr(10))
    assert _levels(collect_health(cfg, NOW), ('log',), ('backlog', 'inbox')) == {'GREEN'}
    with open(log, 'r+b') as fh:
        fh.truncate(100 * 1024 * 1024)
    assert _levels(collect_health(cfg, NOW), ('log',), ('backlog', 'inbox')) == {'RED'}


def test_janitor_sweep_age(tmp_path):
    from alfred.core.health import collect_health
    cfg = _cfg(tmp_path)
    _sweep(cfg, 1)
    assert _levels(collect_health(cfg, NOW), ('janitor', 'sweep')) == {'GREEN'}
    _sweep(cfg, 25)
    assert 'RED' not in _levels(collect_health(cfg, NOW), ('janitor', 'sweep'))
    _sweep(cfg, 27)
    assert _levels(collect_health(cfg, NOW), ('janitor', 'sweep')) == {'RED'}


def test_lancedb_versions(tmp_path):
    from alfred.core.health import collect_health
    cfg = _cfg(tmp_path)
    vdir = cfg.data_dir / 'lancedb' / 'vault_v2.lance' / '_versions'
    vdir.mkdir(parents=True)
    for i in range(1, 4):
        (vdir / f'{i}.manifest').write_bytes(b'x' * 10)
    assert _levels(collect_health(cfg, NOW), ('lance', 'version')) == {'GREEN'}


def test_inbox_backlog(tmp_path):
    from alfred.core.health import collect_health
    cfg = _cfg(tmp_path)
    for i in range(2):
        (cfg.vault_path / 'inbox' / f'note{i}.md').write_text('hi')
    h = collect_health(cfg, NOW)
    ks = _keys(h, ('inbox', 'backlog'))
    assert 'UNKNOWN' not in {_lvl(h[k]) for k in ks}
    assert any('2' in str(h[k]['value']) for k in ks)


def test_thresholds_are_dataclass_defaults_not_yaml():
    from alfred.core import health
    from alfred.config import AlfredConfig, _CONSUMED_KEYS
    assert hasattr(health, 'collect_health')
    names = [f.name for f in dataclasses.fields(AlfredConfig) if f.name.startswith('health_')]
    assert len(names) >= 3, names
    assert not any('health' in '.'.join(k) for k in _CONSUMED_KEYS)
