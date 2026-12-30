"""The `llm:` block: which backend completions go to.

Default is today's Ollama path, and the real configs must resolve to it until
someone flips llm.api. The employment vault is pinned to the local Ollama no
matter what config-base.yaml says (the Betson carve-out).
"""
from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from alfred.config import (
    LOCAL_OLLAMA_PORTS,
    AlfredConfig,
    LocalOnlyViolation,
    is_local_ollama_url,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
REAL_CONFIGS = [
    "config.yaml",
    "config-content.yaml",
    "config-employment.yaml",
    "config-finance.yaml",
    "config-neuroscience.yaml",
    "config-personal.yaml",
]


@pytest.fixture(autouse=True)
def _no_real_spark_env(tmp_path, monkeypatch):
    """Keep the machine's real ~/.config/spark/env and SPARK_* out of every test."""
    for name in ("SPARK_API_KEY", "SPARK_BASE_URL", "SPARK_MODEL"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr("alfred.config.SPARK_ENV_PATH", tmp_path / "no-spark-env")


def _write(tmp_path: Path, base: dict, vault: dict, name: str = "config-test.yaml") -> Path:
    (tmp_path / "config-base.yaml").write_text(yaml.safe_dump(base))
    vault = {"vault": {"path": str(tmp_path / "vault")}, "data_dir": "./data", **vault}
    path = tmp_path / name
    path.write_text(yaml.safe_dump(vault))
    return path


def _copy_real(
    tmp_path: Path,
    name: str,
    base_llm: dict | None = None,
    base_ollama_url: str | None = None,
    drop: tuple[str, ...] = (),
    out_name: str | None = None,
    vault_path: str | None = None,
) -> Path:
    """A real vault config and the real base next to it, in tmp_path. The vault
    path is pointed at tmp_path so nothing reads a real vault; base_llm, when
    given, replaces the base's llm block (the fleet flip), and base_ollama_url
    the base's ollama.base_url (embeddings moved too). `drop` deletes top-level
    keys from the vault file, as a bad merge or revert would."""
    base = yaml.safe_load((REPO_ROOT / "config-base.yaml").read_text())
    if base_llm is not None:
        base["llm"] = base_llm
    if base_ollama_url is not None:
        base["ollama"]["base_url"] = base_ollama_url
    (tmp_path / "config-base.yaml").write_text(yaml.safe_dump(base))
    raw = yaml.safe_load((REPO_ROOT / name).read_text())
    raw["vault"]["path"] = vault_path or str(tmp_path / f"vault-{name}")
    for key in drop:
        raw.pop(key, None)
    out = tmp_path / (out_name or name)
    out.write_text(yaml.safe_dump(raw))
    return out


# Main stays on Ollama: it holds twin-provenance records (see config.yaml).
SPARK_VAULTS = {"config-personal.yaml", "config-finance.yaml", "config-neuroscience.yaml"}


@pytest.mark.parametrize("config_name", REAL_CONFIGS)
def test_real_configs_route_as_cut_over(config_name, monkeypatch):
    """Main, employment and content stay on the local Ollama; the three vaults cut
    over 2026-12-22 use the Spark (URL from SPARK_BASE_URL, never the repo) with
    that same Ollama as their fallback."""
    monkeypatch.setenv("SPARK_BASE_URL", "https://spark.test.ts.net:8000/v1")
    cfg = AlfredConfig.load(REPO_ROOT / config_name)

    if config_name in SPARK_VAULTS:
        assert cfg.llm["api"] == "openai"
        assert cfg.llm["base_url"] == "https://spark.test.ts.net:8000/v1"
        assert cfg.llm["fallback_model"] == "muse-glimmer:30b-q4km"
        assert cfg.llm["fallback_base_url"] == cfg.embed_base_url == "http://localhost:11434"
        assert cfg.llm["ollama_system_prefix"] == "Reasoning strength: 8."
        assert cfg.llm["ollama_extra_tokens"] == 512
        assert not cfg.local_only
        return
    assert cfg.llm["api"] == "ollama"
    if config_name == "config-employment.yaml":
        # Employment runs on the RTX 5070's own Ollama, loopback :11435.
        assert cfg.local_only
        assert cfg.llm["model"] == cfg.ollama_llm_model == "gemma4:e4b"
        assert cfg.llm["base_url"] == cfg.embed_base_url == "http://127.0.0.1:11435"
        assert cfg.llm["ollama_system_prefix"] == ""
        assert cfg.llm["ollama_extra_tokens"] == 0
    else:
        assert not cfg.local_only
        assert cfg.llm["model"] == cfg.ollama_llm_model == "muse-glimmer:30b-q4km"
        assert cfg.llm["base_url"] == cfg.embed_base_url == "http://localhost:11434"
        assert cfg.llm["ollama_system_prefix"] == "Reasoning strength: 8."
        assert cfg.llm["ollama_extra_tokens"] == 512


def test_openai_takes_base_url_and_model_from_the_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("SPARK_BASE_URL", "https://spark.test:8000/v1/")
    monkeypatch.setenv("SPARK_MODEL", "qwen3-30b")
    monkeypatch.setenv("SPARK_API_KEY", "sk-secret")

    cfg = AlfredConfig.load(_write(tmp_path, {"llm": {"api": "openai"}}, {}))

    assert cfg.llm == {
        "api": "openai",
        "base_url": "https://spark.test:8000/v1",
        "model": "qwen3-30b",
        "api_key_env": "SPARK_API_KEY",
        "local_only": False,
        "allow_spark": False,
        "spark_timeout": 120.0,
        "fallback_base_url": "http://localhost:11434",
        "fallback_model": "orcarouter/Qwen3.8-27B-Uncensored:q5_K_M",
        "ollama_system_prefix": "",
        "ollama_extra_tokens": 0,
    }
    # The key is read per call from the variable named here, never held.
    assert "sk-secret" not in repr(cfg)
    # Embeddings are untouched by the flag.
    assert cfg.ollama_base_url == "http://localhost:11434"
    assert cfg.ollama_embed_model == "nomic-embed-text"


def test_openai_falls_back_to_the_spark_env_file(tmp_path, monkeypatch):
    env_file = tmp_path / "spark-env"
    env_file.write_text(
        "# written by the spark setup\n"
        "SPARK_BASE_URL=https://spark-file.test:8000/v1\n"
        "export SPARK_MODEL=\"qwen3-30b\"\n"
        "SPARK_API_KEY=sk-file\n"
    )
    monkeypatch.setattr("alfred.config.SPARK_ENV_PATH", env_file)

    cfg = AlfredConfig.load(_write(tmp_path, {"llm": {"api": "openai"}}, {}))

    assert cfg.llm_base_url == "https://spark-file.test:8000/v1"
    assert cfg.llm_model == "qwen3-30b"


def test_explicit_block_values_win_over_the_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("SPARK_BASE_URL", "https://env.test/v1")
    monkeypatch.setenv("SPARK_MODEL", "env-model")

    cfg = AlfredConfig.load(_write(
        tmp_path,
        {"llm": {"api": "openai"}},
        {"llm": {"base_url": "https://pinned.test/v1", "model": "pinned", "api_key_env": "OTHER_KEY"}},
    ))

    assert cfg.llm == {
        "api": "openai",
        "base_url": "https://pinned.test/v1",
        "model": "pinned",
        "api_key_env": "OTHER_KEY",
        "local_only": False,
        "allow_spark": False,
        "spark_timeout": 120.0,
        "fallback_base_url": "http://localhost:11434",
        "fallback_model": "orcarouter/Qwen3.8-27B-Uncensored:q5_K_M",
        "ollama_system_prefix": "",
        "ollama_extra_tokens": 0,
    }


def test_openai_with_nowhere_to_send_fails_the_load(tmp_path):
    with pytest.raises(ValueError, match="SPARK_BASE_URL"):
        AlfredConfig.load(_write(tmp_path, {"llm": {"api": "openai"}}, {}))


def test_misspelled_api_fails_the_load(tmp_path):
    with pytest.raises(ValueError, match="llm.api"):
        AlfredConfig.load(_write(tmp_path, {"llm": {"api": "OpenAI"}}, {}))


SPARK_OLLAMA = "http://spark.test:11434"


@pytest.mark.parametrize("flip, ollama_url", [
    pytest.param(
        {"api": "openai", "api_key_env": "SPARK_API_KEY"}, None,
        id="base-sets-api-only",
    ),
    # Someone writes the Spark URL and model into the base instead of the env.
    pytest.param(
        {"api": "openai", "base_url": "https://spark.test:8000/v1",
         "model": "qwen3-30b", "api_key_env": "SPARK_API_KEY"}, None,
        id="base-also-sets-url-and-model",
    ),
    # And moves the fleet's embeddings off-box as well.
    pytest.param(
        {"api": "openai", "base_url": "https://spark.test:8000/v1",
         "model": "qwen3-30b", "api_key_env": "SPARK_API_KEY"}, SPARK_OLLAMA,
        id="base-also-moves-ollama-base-url",
    ),
])
def test_employment_stays_local_when_the_fleet_flips(tmp_path, monkeypatch, flip, ollama_url):
    """The Betson carve-out: config-base.yaml says openai, the employment vault
    still resolves to the local Ollama — URL and model both, even when the base
    names a model that Ollama doesn't have — and its embeddings stay there too
    when the base's ollama.base_url moves."""
    monkeypatch.setenv("SPARK_BASE_URL", "https://spark.test:8000/v1")
    monkeypatch.setenv("SPARK_MODEL", "qwen3-30b")

    employment = AlfredConfig.load(
        _copy_real(tmp_path, "config-employment.yaml", flip, ollama_url)
    )
    personal = AlfredConfig.load(_copy_real(tmp_path, "config-personal.yaml", flip, ollama_url))

    assert employment.local_only
    assert employment.llm == {
        "api": "ollama",
        "base_url": "http://127.0.0.1:11435",
        "model": "gemma4:e4b",
        "local_only": True,
        "ollama_system_prefix": "",
        "ollama_extra_tokens": 0,
    }
    assert employment.embed_base_url == "http://127.0.0.1:11435"
    assert personal.llm["api"] == "openai"
    assert personal.llm["base_url"].startswith("https://")
    assert personal.embed_base_url == (ollama_url or "http://localhost:11434")


@pytest.mark.parametrize("flip", [
    pytest.param({"api": "openai", "api_key_env": "SPARK_API_KEY"}, id="base-sets-api-only"),
    pytest.param(
        {"api": "openai", "base_url": "https://spark.test:8000/v1",
         "model": "qwen3-30b", "api_key_env": "SPARK_API_KEY"},
        id="base-also-sets-url-and-model",
    ),
])
def test_main_vault_stays_on_ollama_when_the_base_flips(tmp_path, monkeypatch, flip):
    """config.yaml pins llm to ollama until the pre-flip gates close: the main
    vault holds twin-provenance records. A base flip (the old step-15
    instructions) moves the satellites and leaves main where it is."""
    monkeypatch.setenv("SPARK_BASE_URL", "https://spark.test:8000/v1")
    monkeypatch.setenv("SPARK_MODEL", "qwen3-30b")

    main = AlfredConfig.load(_copy_real(tmp_path, "config.yaml", flip))
    personal = AlfredConfig.load(_copy_real(tmp_path, "config-personal.yaml", flip))

    assert main.llm == {
        "api": "ollama",
        "base_url": "http://localhost:11434",
        "model": "muse-glimmer:30b-q4km",
        "local_only": False,
        "ollama_system_prefix": "Reasoning strength: 8.",
        "ollama_extra_tokens": 512,
    }
    assert personal.llm["api"] == "openai"


def _flip_one_vault(tmp_path: Path, name: str) -> Path:
    """The documented step-15 enablement: `llm: {api: openai}` in that vault's
    own file, base untouched."""
    path = _copy_real(tmp_path, name)
    raw = yaml.safe_load(path.read_text())
    raw["llm"] = {"api": "openai"}
    path.write_text(yaml.safe_dump(raw))
    return path


def test_the_documented_enablement_moves_one_satellite_only(tmp_path, monkeypatch):
    monkeypatch.setenv("SPARK_BASE_URL", "https://spark.test:8000/v1")
    monkeypatch.setenv("SPARK_MODEL", "qwen3-30b")

    personal = AlfredConfig.load(_flip_one_vault(tmp_path, "config-personal.yaml"))
    assert personal.llm == {
        "api": "openai",
        "base_url": "https://spark.test:8000/v1",
        "model": "qwen3-30b",
        "api_key_env": "SPARK_API_KEY",
        "local_only": False,
        "allow_spark": False,
        "spark_timeout": 120.0,
        "fallback_base_url": "http://localhost:11434",
        "fallback_model": "muse-glimmer:30b-q4km",
        "ollama_system_prefix": "Reasoning strength: 8.",
        "ollama_extra_tokens": 512,
    }
    assert personal.embed_base_url == "http://localhost:11434"
    for name in REAL_CONFIGS:
        if name not in SPARK_VAULTS:
            assert AlfredConfig.load(_copy_real(tmp_path, name)).llm["api"] == "ollama", name


def test_employment_refuses_the_documented_enablement(tmp_path, monkeypatch):
    monkeypatch.setenv("SPARK_BASE_URL", "https://spark.test:8000/v1")
    monkeypatch.setenv("SPARK_MODEL", "qwen3-30b")
    with pytest.raises(LocalOnlyViolation):
        AlfredConfig.load(_flip_one_vault(tmp_path, "config-employment.yaml"))


def test_employment_chat_and_embeddings_hit_loopback_when_base_llm_and_ollama_flip(
    tmp_path, monkeypatch
):
    """Both halves of the base flipped (llm to the Spark, ollama.base_url to
    another host). Drive the real call sites and record where each request goes:
    a completion, the surveyor's embedder and the query engine's embedder."""
    import httpx

    from alfred.core.local_llm import complete
    from alfred.daemons.surveyor import SurveyorDaemon

    monkeypatch.setenv("SPARK_BASE_URL", "https://spark.test:8000/v1")
    monkeypatch.setenv("SPARK_MODEL", "qwen3-30b")
    flip = {"api": "openai", "base_url": "https://spark.test:8000/v1",
            "model": "qwen3-30b", "api_key_env": "SPARK_API_KEY"}
    cfg = AlfredConfig.load(
        _copy_real(tmp_path, "config-employment.yaml", flip, SPARK_OLLAMA)
    )
    seen: list[str] = []

    def _post(url, json=None, timeout=None, trust_env=True):
        seen.append(url)
        body = {"message": {"content": "ok"}, "embedding": [0.0]}
        return httpx.Response(200, json=body, request=httpx.Request("POST", url))

    monkeypatch.setattr(httpx, "post", _post)

    assert complete("s", "u", **cfg.llm) == "ok"
    import asyncio

    surveyor = SurveyorDaemon(cfg, None, asyncio.Queue(), store=None)

    # The model is checked with the local Ollama (/api/show) before its
    # first send; the check goes to loopback too.
    assert seen == [
        "http://127.0.0.1:11435/api/show",
        "http://127.0.0.1:11435/api/chat",
    ]
    assert surveyor._get_embedder().url == "http://127.0.0.1:11435/api/embeddings"
    assert surveyor._get_embedder().local_only


# ── local_only: the carve-out fails closed ──────────────────────────────────


@pytest.mark.parametrize("url", [
    "http://127.0.0.1:11434", "http://127.0.0.1:11434/", "http://localhost:11434",
    "http://[::1]:11434",
    "http://127.0.0.1:11435", "http://localhost:11435", "http://[::1]:11435",
])
def test_local_only_accepts_loopback_ollama(tmp_path, url):
    cfg = AlfredConfig.load(_write(
        tmp_path, {}, {"local_only": True, "ollama": {"base_url": url}, "llm": {"base_url": url}},
    ))
    assert cfg.local_only
    assert cfg.llm["base_url"] == url and cfg.embed_base_url == url


@pytest.mark.parametrize("url", [
    "http://spark.test:11434",          # another host on Ollama's port
    "http://127.0.0.2:11434",           # loopback range, not the loopback address
    "http://127.0.0.1:8000",            # a local vLLM is not the local Ollama
    "http://127.0.0.1:11436",           # next to the two Ollamas, could be a tunnel
    "http://127.0.0.1:8080",
    "http://localhost:11436",
    "http://spark.test:11435",          # another host on the 5070 Ollama's port
    "https://127.0.0.1:11435",
    "http://user@127.0.0.1:11435",
    "http://127.0.0.1:11435/v1",
    "http://localhost",                 # no port: 80
    "https://127.0.0.1:11434",
    "http://user@127.0.0.1:11434",
    "http://127.0.0.1:11434/v1",
    "http://127.0.0.1.spark.test:11434",
])
@pytest.mark.parametrize("where", ["llm", "ollama"])
def test_local_only_refuses_any_other_url(tmp_path, url, where):
    vault = {"local_only": True, where: {"base_url": url}}
    with pytest.raises(LocalOnlyViolation, match="local-only vault"):
        AlfredConfig.load(_write(tmp_path, {}, vault))


@pytest.mark.parametrize("url, ok", [
    ("http://127.0.0.1:11434", True),       # the TITAN's Ollama
    ("http://127.0.0.1:11435", True),       # the RTX 5070's Ollama
    ("http://localhost:11435/", True),
    ("http://[::1]:11435", True),
    ("http://127.0.0.1:11436", False),      # any other loopback port could be a tunnel
    ("http://127.0.0.1:11433", False),
    ("http://127.0.0.1:8080", False),
    ("http://localhost:8000", False),
    ("http://[::1]:11436", False),
    ("http://127.0.0.1", False),
    ("http://spark.test:11435", False),
    ("https://127.0.0.1:11435", False),
    ("http://user@127.0.0.1:11435", False),
    ("http://127.0.0.1:11435/v1", False),
])
def test_is_local_ollama_url_takes_only_the_two_loopback_ports(url, ok):
    assert LOCAL_OLLAMA_PORTS == {11434, 11435}
    assert is_local_ollama_url(url) is ok


def test_local_only_violation_names_both_ports(tmp_path):
    with pytest.raises(LocalOnlyViolation, match=r"127\.0\.0\.1:11434/11435"):
        AlfredConfig.load(_write(
            tmp_path, {}, {"local_only": True, "ollama": {"base_url": "http://127.0.0.1:11436"}},
        ))


def test_local_only_refuses_the_openai_api_even_on_loopback(tmp_path):
    vault = {"local_only": True,
             "llm": {"api": "openai", "base_url": "http://127.0.0.1:11434", "model": "m"}}
    with pytest.raises(LocalOnlyViolation, match="llm.api"):
        AlfredConfig.load(_write(tmp_path, {}, vault))


def test_local_only_is_checked_before_the_spark_env_is_read(tmp_path, monkeypatch):
    """No SPARK_* anywhere: a local-only vault flipped to openai must fail as
    local-only, not as 'no Spark URL' (which reads the Spark env first)."""
    with pytest.raises(LocalOnlyViolation):
        AlfredConfig.load(_write(tmp_path, {"llm": {"api": "openai"}}, {"local_only": True}))


@pytest.mark.parametrize("drop", [
    pytest.param(("llm",), id="llm-block-deleted"),
    pytest.param(("llm", "ollama"), id="both-pins-deleted"),
    pytest.param(("llm", "ollama", "local_only"), id="pins-and-flag-deleted"),
])
def test_employment_fails_closed_when_its_pins_are_deleted(tmp_path, monkeypatch, drop):
    """Before local_only, deleting the llm block from config-employment.yaml
    (a bad merge, a revert) sent the vault to the Spark with no error. Now the
    load refuses, even with the flag itself deleted: the file name forces it."""
    monkeypatch.setenv("SPARK_BASE_URL", "https://spark.test:8000/v1")
    monkeypatch.setenv("SPARK_MODEL", "qwen3-30b")

    with pytest.raises(LocalOnlyViolation):
        AlfredConfig.load(_copy_real(
            tmp_path, "config-employment.yaml", {"api": "openai"}, SPARK_OLLAMA, drop=drop,
        ))


def test_employment_vault_path_is_local_only_under_any_config_name(tmp_path, monkeypatch):
    """A copy of the employment config under another name, pins and flag
    deleted, still refuses: /mnt/external/vault-employment is local-only."""
    monkeypatch.setenv("SPARK_BASE_URL", "https://spark.test:8000/v1")
    monkeypatch.setenv("SPARK_MODEL", "qwen3-30b")

    with pytest.raises(LocalOnlyViolation):
        AlfredConfig.load(_copy_real(
            tmp_path, "config-employment.yaml", {"api": "openai"},
            drop=("llm", "ollama", "local_only"), out_name="config-work.yaml",
            vault_path="/mnt/external/vault-employment",
        ))
    with pytest.raises(LocalOnlyViolation):
        AlfredConfig.load(_copy_real(
            tmp_path, "config-employment.yaml", {"api": "openai"},
            drop=("llm", "ollama", "local_only"), out_name="config-twin.yaml",
            vault_path="/mnt/external/Employment/Betson/betson-gameroom-twin/vault",
        ))


@pytest.mark.parametrize("vault_path", [
    "/mnt/external",
    "/mnt",
    "/mnt/external/Employment/..",
    str(Path.home()),
])
def test_a_vault_that_contains_a_local_only_root_is_local_only(tmp_path, monkeypatch, vault_path):
    """The path check works both ways: a vault whose tree takes in the
    employment vault, the twin repo or ~/betson-it-review is local-only, so a
    base flip to the Spark fails its load instead of moving it."""
    monkeypatch.setenv("SPARK_BASE_URL", "https://spark.test:8000/v1")
    monkeypatch.setenv("SPARK_MODEL", "qwen3-30b")
    path = _write(tmp_path, {"llm": {"api": "openai"}}, {"vault": {"path": vault_path}})

    with pytest.raises(LocalOnlyViolation):
        AlfredConfig.load(path)

    # And with the base on ollama it loads, local-only, on loopback.
    path = _write(tmp_path, {}, {"vault": {"path": vault_path},
                                 "ollama": {"base_url": "http://127.0.0.1:11434"}})
    assert AlfredConfig.load(path).local_only


@pytest.mark.parametrize("vault_path", [
    "/mnt/external/obsidian-vault", "/mnt/external/vault-personal", "/mnt/external/Employed",
    "/mnt/external/vault-employment-archive",
])
def test_neighbours_of_a_local_only_root_are_not_local_only(tmp_path, vault_path):
    path = _write(tmp_path, {}, {"vault": {"path": vault_path}})
    assert not AlfredConfig.load(path).local_only


def test_a_runtime_change_is_refused_at_the_call_site(tmp_path):
    """load() is not the only gate: cfg.llm and cfg.embed_base_url re-check,
    so code that edits a loaded config cannot route a local-only vault off-box."""
    cfg = AlfredConfig.load(_copy_real(tmp_path, "config-employment.yaml"))
    cfg.llm_api = "openai"
    cfg.llm_base_url = "https://spark.test:8000/v1"
    with pytest.raises(LocalOnlyViolation):
        _ = cfg.llm

    cfg = AlfredConfig.load(_copy_real(tmp_path, "config-employment.yaml"))
    cfg.ollama_base_url = SPARK_OLLAMA
    with pytest.raises(LocalOnlyViolation):
        _ = cfg.embed_base_url


def test_other_vaults_are_not_local_only(tmp_path, monkeypatch):
    monkeypatch.setenv("SPARK_BASE_URL", "https://spark.test.ts.net:8000/v1")
    for name in REAL_CONFIGS:
        if name == "config-employment.yaml":
            continue
        assert not AlfredConfig.load(_copy_real(tmp_path, name)).local_only, name


@pytest.mark.parametrize("url", [
    "http://spark.test:8000/v1",       # Bearer key and vault text in clear
    "file:///etc/passwd",
    "ftp://spark.test/v1",
    "spark.test:8000/v1",              # no scheme
    "https:///v1",                     # no host
])
def test_openai_base_url_must_be_https(tmp_path, monkeypatch, url):
    monkeypatch.setenv("SPARK_BASE_URL", url)
    monkeypatch.setenv("SPARK_MODEL", "qwen3-30b")

    with pytest.raises(ValueError, match="https"):
        AlfredConfig.load(_write(tmp_path, {"llm": {"api": "openai"}}, {}))


def test_insecure_block_base_url_fails_even_with_a_good_env(tmp_path, monkeypatch):
    monkeypatch.setenv("SPARK_BASE_URL", "https://spark.test:8000/v1")
    monkeypatch.setenv("SPARK_MODEL", "qwen3-30b")

    with pytest.raises(ValueError, match="https"):
        AlfredConfig.load(_write(
            tmp_path, {"llm": {"api": "openai"}}, {"llm": {"base_url": "http://pinned.test/v1"}},
        ))


# ── employment opt-in (Ben, 2026-11-30), fallback, timeout ──────────────────


def _employment_spark(tmp_path, monkeypatch, llm: dict) -> Path:
    monkeypatch.setenv("SPARK_BASE_URL", "https://spark-0000.tail0000.ts.net:8000/v1")
    monkeypatch.setenv("SPARK_MODEL", "qwen-spark")
    path = _copy_real(tmp_path, "config-employment.yaml")
    raw = yaml.safe_load(path.read_text())
    raw["llm"] = llm
    path.write_text(yaml.safe_dump(raw))
    return path


def test_employment_may_opt_in_to_the_spark_explicitly(tmp_path, monkeypatch):
    cfg = AlfredConfig.load(_employment_spark(
        tmp_path, monkeypatch, {"api": "openai", "allow_spark": True, "base_url": "", "model": ""},
    ))

    assert cfg.local_only
    assert cfg.llm["api"] == "openai"
    assert cfg.llm["allow_spark"] is True
    assert cfg.llm["base_url"] == "https://spark-0000.tail0000.ts.net:8000/v1"
    # The fallback and the embeddings stay on loopback.
    assert cfg.llm["fallback_base_url"] == cfg.embed_base_url == "http://127.0.0.1:11435"
    assert cfg.llm["fallback_model"] == "gemma4:e4b"
    assert cfg.llm["local_only"] is True


def test_employment_opt_in_needs_allow_spark(tmp_path, monkeypatch):
    with pytest.raises(LocalOnlyViolation, match="allow_spark"):
        AlfredConfig.load(_employment_spark(
            tmp_path, monkeypatch, {"api": "openai", "base_url": "", "model": ""},
        ))


def test_employment_opt_in_needs_a_tailnet_host(tmp_path, monkeypatch):
    with pytest.raises(LocalOnlyViolation, match="tailnet"):
        AlfredConfig.load(_employment_spark(
            tmp_path, monkeypatch,
            {"api": "openai", "allow_spark": True, "base_url": "https://api.example.com/v1",
             "model": "m"},
        ))


def test_allow_spark_does_not_lift_the_embedding_pin(tmp_path, monkeypatch):
    path = _employment_spark(
        tmp_path, monkeypatch, {"api": "openai", "allow_spark": True, "base_url": "", "model": ""},
    )
    raw = yaml.safe_load(path.read_text())
    raw["ollama"]["base_url"] = "http://10.0.0.5:11434"
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(LocalOnlyViolation, match="ollama.base_url"):
        AlfredConfig.load(path)


@pytest.mark.parametrize("bad", [{"allow_spark": "yes"}, {"timeout_s": 0}, {"timeout_s": "x"}])
def test_bad_llm_values_fail_the_load(tmp_path, bad):
    with pytest.raises(ValueError):
        AlfredConfig.load(_write(tmp_path, {}, {"llm": bad}))


# ── ollama.llm_system_prefix / llm_extra_tokens (Muse Glimmer) ──────────────


def test_ollama_prefix_and_extra_tokens_default_to_off(tmp_path, monkeypatch):
    cfg = AlfredConfig.load(_write(tmp_path, {}, {}))
    assert cfg.ollama_llm_system_prefix == "" and cfg.ollama_llm_extra_tokens == 0
    assert cfg.llm["ollama_system_prefix"] == "" and cfg.llm["ollama_extra_tokens"] == 0

    monkeypatch.setenv("SPARK_BASE_URL", "https://spark.test/v1")
    monkeypatch.setenv("SPARK_MODEL", "m")
    cfg = AlfredConfig.load(_write(
        tmp_path, {"ollama": {"llm_model": "m2"}}, {"llm": {"api": "openai"}},
    ))
    assert cfg.llm["ollama_system_prefix"] == "" and cfg.llm["ollama_extra_tokens"] == 0


def test_ollama_prefix_and_extra_tokens_reach_both_llm_branches(tmp_path, monkeypatch):
    ol = {"ollama": {"llm_system_prefix": "Reasoning strength: 8.", "llm_extra_tokens": 512}}
    cfg = AlfredConfig.load(_write(tmp_path, ol, {}))
    assert cfg.llm["api"] == "ollama"
    assert cfg.llm["ollama_system_prefix"] == "Reasoning strength: 8."
    assert cfg.llm["ollama_extra_tokens"] == 512

    monkeypatch.setenv("SPARK_BASE_URL", "https://spark.test/v1")
    monkeypatch.setenv("SPARK_MODEL", "m")
    cfg = AlfredConfig.load(_write(tmp_path, ol, {"llm": {"api": "openai"}}))
    assert cfg.llm["api"] == "openai"
    assert cfg.llm["ollama_system_prefix"] == "Reasoning strength: 8."
    assert cfg.llm["ollama_extra_tokens"] == 512


@pytest.mark.parametrize("bad", [-1, "512", 1.5, True, False, None])
def test_bad_ollama_extra_tokens_fail_the_load(tmp_path, bad):
    with pytest.raises(ValueError, match="llm_extra_tokens"):
        AlfredConfig.load(_write(tmp_path, {}, {"ollama": {"llm_extra_tokens": bad}}))


def test_timeout_s_reaches_the_spark_call(tmp_path, monkeypatch):
    monkeypatch.setenv("SPARK_BASE_URL", "https://spark.test/v1")
    monkeypatch.setenv("SPARK_MODEL", "m")
    cfg = AlfredConfig.load(_write(tmp_path, {}, {"llm": {"api": "openai", "timeout_s": 30}}))
    assert cfg.llm["spark_timeout"] == 30.0

