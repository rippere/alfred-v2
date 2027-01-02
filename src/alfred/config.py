from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlsplit

import structlog
import yaml

log = structlog.get_logger()

# Shared-defaults file merged UNDER each vault config (vault file wins).
BASE_CONFIG_NAME = "config-base.yaml"

# Completion backends the `llm:` block may name.
LLM_APIS = ("ollama", "openai")

# KEY=VALUE lines shared by every Spark client on this machine (tools/spark,
# hooks). Read when a SPARK_* variable is not in the environment.
SPARK_ENV_PATH = Path.home() / ".config" / "spark" / "env"

# Local-only vaults: every completion AND embedding goes to benderman's own
# Ollama on loopback, and nowhere else. There is no allow-list and no knob
# that lifts it. A vault is local-only when its file says `local_only: true`,
# and also, whatever the file says, when it is the employment vault by name or
# by path: deleting the flag (a bad merge, a revert) must fail closed, not
# quietly move Betson twin text to the Spark.
LOCAL_ONLY_CONFIG_NAMES = frozenset({"config-employment.yaml"})
LOCAL_ONLY_VAULT_ROOTS = (
    Path("/mnt/external/vault-employment"),
    Path("/mnt/external/Employment"),
    Path.home() / "betson-it-review",
)
LOOPBACK_HOSTS = frozenset({"127.0.0.1", "::1", "localhost"})
LOCAL_OLLAMA_PORT = 11434
# benderman's own Ollamas: the TITAN system service (11434) and the RTX 5070
# user unit ollama-5070 (11435). Any other loopback port could be a tunnel.
LOCAL_OLLAMA_PORTS = frozenset({LOCAL_OLLAMA_PORT, 11435})

# Ollama cloud models (gpt-oss:120b-cloud, glm-4.6:cloud, foo-cloud:latest):
# the local server accepts the request on loopback and forwards the prompt to
# ollama.com. The name or the tag ends in "cloud". An alias can hide one under
# any name, so alfred.core.ollama_guard also asks Ollama before each send.
_CLOUD_MODEL_RE = re.compile(r"cloud(?::[^/:]*)?$", re.IGNORECASE)

# Every YAML key path AlfredConfig.load() actually consumes. Keys present in a
# merged config but absent here are dead weight — load() warns on them (the
# check that would have caught `distiller.stale_days` / `consolidator.*`).
_CONSUMED_KEYS: frozenset[tuple[str, ...]] = frozenset({
    ("local_only",),
    ("vault", "path"),
    ("vault", "ignore_dirs"),
    ("data_dir",),
    ("ollama", "base_url"),
    ("ollama", "embed_model"),
    ("ollama", "embed_task_prefixes"),
    ("ollama", "query_embed_base_url"),
    ("ollama", "llm_model"),
    ("ollama", "llm_system_prefix"),
    ("ollama", "llm_extra_tokens"),
    ("llm", "api"),
    ("llm", "base_url"),
    ("llm", "model"),
    ("llm", "api_key_env"),
    ("llm", "allow_spark"),
    ("llm", "timeout_s"),
    ("surveyor", "hdbscan_min_cluster_size"),
    ("surveyor", "hdbscan_min_samples"),
    ("surveyor", "embed_dims"),
    ("surveyor", "recluster_timeout_s"),
    ("surveyor", "index_archived_sessions"),
    ("surveyor", "full_scan_interval_s"),
    ("vector_store",),           # plain-string form
    ("vector_store", "backend"),  # mapping form
    ("query", "top_k"),
    ("query", "hopfield_beta"),
    ("query", "bm25_only"),
    ("query", "rerank_pool"),
    ("janitor", "sweep_interval_s"),
    ("janitor", "deep_interval_h"),
    ("janitor", "max_bytes_per_call"),
    ("janitor", "dedup_enabled"),
    ("janitor", "dedup_max_merges_per_sweep"),
    ("janitor", "forget_enabled"),
    ("janitor", "forget_retrievability"),
    ("janitor", "forget_min_age_days"),
    ("janitor", "forget_max_per_sweep"),
    ("janitor", "reap_enabled"),
    ("janitor", "reap_max_rows_per_sweep"),
    ("janitor", "reap_scan_batch_size"),
    ("janitor", "reap_delete_batch"),
    ("distiller", "mode"),
    ("distiller", "max_files_per_sweep"),
    ("api_budget", "max_calls_per_day"),
    ("api_budget", "warn_at_calls"),
})


# Default for query.rerank_pool. Swept 50/75/100/150/200 against an uncapped
# pool on 16 main-vault queries: 75 was the smallest that kept mean overlap@8
# >= 7/8 with no query below 6/8 (7.56 mean, 6 min, and every top-8 hit the
# cross-encoder scored >= 0.1 kept); 50 let one query fall to 1/8. 100 gave the
# same quality and is the default for margin, since 75 sat exactly on the bar.
# Rerank p50 8.8 s -> 3.0 s, max 77 s -> 5.2 s on that sweep.
RERANK_POOL_DEFAULT = 100


def _parse_rerank_pool(value) -> int | None:
    """query.rerank_pool: a positive int caps the pool; 0, null or false disables it."""
    if value is None or value is False:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"query.rerank_pool must be a non-negative integer or null, got {value!r}")
    return value or None


def _deep_merge(base: dict, override: dict) -> dict:
    """Recursive dict merge; override wins. Non-dict values (incl. lists such
    as vault.ignore_dirs) are replaced wholesale, never concatenated."""
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def _warn_unused_keys(raw: dict, source: Path) -> None:
    """structlog-warn on any merged YAML leaf key that load() never consumes.

    Non-fatal by design: an unknown key means silent drift (set but ignored),
    which deserves a log line, not a crashed vault daemon."""
    def _walk(node, prefix: tuple[str, ...]) -> None:
        if isinstance(node, dict) and node:
            for key, value in node.items():
                _walk(value, prefix + (str(key),))
        elif prefix not in _CONSUMED_KEYS:
            log.warning(
                "config_unused_key",
                key=".".join(prefix),
                file=str(source),
                hint="set in YAML but consumed by no AlfredConfig field",
            )
    _walk(raw, ())


def require_https_llm_url(url: str, *, source: str = "llm.base_url") -> None:
    """Refuse an OpenAI-compatible (Spark) base URL that is not https://host.

    The Bearer key and vault text ride every request, so plain http (key in
    clear on the tailnet), file://, or a hostless URL fail at config load
    rather than at the first completion.
    """
    from urllib.parse import urlparse

    parsed = urlparse(url or "")
    if parsed.scheme != "https" or not parsed.hostname:
        raise ValueError(
            f"{source}: llm base_url for api 'openai' must be https://<host>; got scheme "
            f"{parsed.scheme or '(none)'!r}"
        )


def spark_env(name: str) -> str | None:
    """A Spark client setting: the environment first, then SPARK_ENV_PATH.

    Blank counts as unset. Never logged or stored on AlfredConfig — the file
    holds SPARK_API_KEY, which local_llm reads per call instead.
    """
    value = os.environ.get(name, "").strip()
    if value:
        return value
    try:
        lines = SPARK_ENV_PATH.read_text().splitlines()
    except OSError:
        return None
    for line in lines:
        line = line.strip()
        if line.startswith("export "):
            line = line[len("export "):].lstrip()
        key, sep, val = line.partition("=")
        if sep and key.strip() == name:
            return val.strip().strip('"').strip("'") or None
    return None


def is_local_ollama_url(url: str) -> bool:
    """True only for plain http to one of benderman's own Ollamas on loopback (LOCAL_OLLAMA_PORTS)."""
    try:
        parts = urlsplit(url or "")
        port = parts.port
    except ValueError:
        return False
    return (
        parts.scheme == "http"
        and (parts.hostname or "") in LOOPBACK_HOSTS
        and port in LOCAL_OLLAMA_PORTS
        and not parts.username
        and parts.path in ("", "/")
    )


def is_tailnet_https_url(url: str) -> bool:
    """True for https to a Tailscale MagicDNS host (*.ts.net): the Spark's address."""
    try:
        parts = urlsplit(url or "")
    except ValueError:
        return False
    host = (parts.hostname or "").lower()
    return parts.scheme == "https" and host.endswith(".ts.net") and not parts.username


def is_ollama_cloud_model(model: str) -> bool:
    """True for an Ollama cloud model name, which runs on ollama.com, not here."""
    return bool(_CLOUD_MODEL_RE.search((model or "").strip()))


def _as_written_and_resolved(path: Path) -> list[Path]:
    paths = [Path(os.path.abspath(path.expanduser()))]
    try:
        paths.append(path.expanduser().resolve())
    except OSError:
        pass
    return paths


def _is_local_only_vault(vault_path: Path) -> bool:
    """Does this vault hold a local-only root, or sit inside one?

    Both directions, as written and after symlinks: a vault under
    /mnt/external/vault-employment is local-only, and so is a vault at
    /mnt/external or ~, whose tree takes in the employment vault, the twin
    repo or ~/betson-it-review.
    """
    vaults = _as_written_and_resolved(vault_path)
    roots = [r for root in LOCAL_ONLY_VAULT_ROOTS for r in _as_written_and_resolved(root)]
    return any(
        vault == root or root in vault.parents or vault in root.parents
        for vault in vaults
        for root in roots
    )


class LocalOnlyViolation(ValueError):
    """A local-only vault's config points a completion or embedding off-box."""


def load_env(config_path: Path) -> None:
    """Load .env from the same directory as config.yaml.

    Proxy settings (HTTP_PROXY, ALL_PROXY, ...) are skipped: they would route
    requests meant for the loopback Ollama through another host. The Ollama
    clients also ignore the environment's proxies (trust_env=False).
    """
    env_path = Path(config_path).parent / ".env"
    if not env_path.exists():
        return
    for line in env_path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, val = line.partition("=")
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if key.upper().endswith("_PROXY"):
            log.warning("config_env_proxy_ignored", key=key, file=str(env_path))
            continue
        if key not in os.environ:
            os.environ[key] = val


@dataclass
class AlfredConfig:
    vault_path: Path
    data_dir: Path
    ignore_dirs: list[str] = field(default_factory=lambda: [
        "inbox/processed", "wiki", "_archived", "_templates", "_bases",
    ])

    # Ollama
    ollama_base_url: str = "http://localhost:11434"
    ollama_embed_model: str = "nomic-embed-text"
    # nomic-embed-text is trained on "search_document: " / "search_query: "
    # task prefixes. Both sides must agree with the stored vectors, so turning
    # this on needs every existing vector re-embedded, not just new notes.
    embed_task_prefixes: bool = False
    # Ollama that embeds *queries*; blank means ollama_base_url. On a shared
    # GPU, loading a large chat model evicts the embed model and a search then
    # waits behind generation (seen: over 4 min). Must serve the same embed
    # model. ollama_base_url stays the fallback if it does not answer.
    query_embed_base_url: str = ""
    ollama_llm_model: str = "orcarouter/Qwen3.8-27B-Uncensored:q5_K_M"
    # For an Ollama model that always reasons and ignores think:false (Muse
    # Glimmer): a line put before every system prompt sent to it (e.g. its
    # "Reasoning strength: 8.") and extra tokens on every max_tokens, so the
    # reasoning cannot eat the answer's budget. Applies whether the model is
    # the vault's primary or the Spark's fallback.
    ollama_llm_system_prefix: str = ""
    ollama_llm_extra_tokens: int = 0
    embed_dims: int = 768

    # Completions backend (the `llm:` block) for every daemon call and query
    # synthesis. Embeddings stay on the ollama_* fields whatever this says.
    #   "ollama": today's path. A blank base_url/model means ollama_base_url /
    #     ollama_llm_model, so an absent block changes nothing.
    #   "openai": an OpenAI-compatible server (the DGX Spark's vLLM). load()
    #     fills a blank base_url/model from SPARK_BASE_URL / SPARK_MODEL. The
    #     key is read from the variable api_key_env names, per call, and is
    #     never held here.
    llm_api: str = "ollama"
    llm_base_url: str = ""
    llm_model: str = ""
    llm_api_key_env: str = "SPARK_API_KEY"
    # A local-only vault (the employment vault) may send completions to the
    # Spark only when its own file says `llm: {api: openai, allow_spark: true}`.
    # Embeddings and the Ollama fallback stay on loopback either way, and
    # local_llm still keeps twin/Employment-provenance text off the Spark.
    llm_allow_spark: bool = False
    # Per-call ceiling for a Spark completion. On expiry (or any other Spark
    # failure) the call falls back to the local Ollama, so a hung Spark costs
    # at most this long per call. Ignored on the ollama path.
    llm_timeout_s: float = 120.0

    # Milvus
    milvus_collection: str = "vault_v2"

    # Janitor
    janitor_sweep_interval_s: int = 3600
    janitor_deep_interval_h: int = 24
    janitor_max_bytes_per_call: int = 8000
    janitor_dedup_enabled: bool = False
    # Cap per sweep so a bad similarity match can't collapse a whole vault.
    janitor_dedup_max_merges_per_sweep: int = 20
    # Retention (forgetting) sweep. OFF by default: it evicts vectors, and an
    # eviction policy that turns itself on unannounced against 28 GB of
    # embeddings is not something a config default should decide for you.
    # `alfred forget` (dry-run by default) is the way to see what it would do.
    janitor_forget_enabled: bool = False
    # Evict below this Ebbinghaus retrievability. 0.02 ≈ untouched for ~1 year
    # at stability 1.0 — deliberately deep in the tail.
    janitor_forget_retrievability: float = 0.02
    # Never evict a file embedded more recently than this, regardless of
    # retrievability. Guards the cold-start case where nothing has been
    # queried yet and every file therefore looks unaccessed.
    janitor_forget_min_age_days: int = 180
    # Cap per sweep so a first run can't evict the entire store in one pass.
    janitor_forget_max_per_sweep: int = 500
    # Orphan reap sweep. OFF by default for the same reason as forget: it
    # deletes vectors, and unlike forget it deletes rows state.json does not
    # even know about, so a bug here is invisible to every other consistency
    # check. `alfred reap` (dry-run by default) is how you look first.
    janitor_reap_enabled: bool = False
    # Rows per sweep. The cap is blast radius, not memory — delete batching
    # bounds memory independently. Deliberately small: on the live store the
    # true reapable count measured 5 rows, so a sweep wanting thousands is
    # itself the signal that something changed.
    janitor_reap_max_rows_per_sweep: int = 5000
    # Enumeration batch ceiling. Lance will not merge a batch across
    # fragments, so on a fragmented store the effective batch is far smaller
    # and this knob barely moves peak memory (measured flat 183-184 MB from
    # 1024 to 200000). Left configurable only for a future compacted store.
    janitor_reap_scan_batch_size: int = 4096
    # Predicate terms per delete call. Peak scales as fragments x terms
    # (~3.6e-4 MB/pair); 500 x the live 10,274 fragments is ~1.9 GB, which
    # fits the 4G cap the daemons run under. Do not raise without measuring.
    janitor_reap_delete_batch: int = 500

    # Distiller
    distiller_mode: str = "on_demand"   # "scheduled" | "on_demand"
    # Stale files distilled per sweep, oldest stamp first. Each can append up
    # to 3 learnings to topic/ notes, so this bounds a sweep's vault writes
    # (and its LLM calls). The main vault had ~15K unstamped files when the
    # {items} fix landed: 200 a night works through them in ~75 nights
    # instead of ~45K appends in one.
    distiller_max_files_per_sweep: int = 200

    # API budget
    api_max_calls_per_day: int = 500
    api_warn_at_calls: int = 400

    # Surveyor
    hdbscan_min_cluster_size: int = 2
    hdbscan_min_samples: int = 1
    # Index _archived/session/ even though ignore_dirs skips _archived. The
    # janitor moves absorbed sessions there after 90 days, and the summary that
    # absorbed them is LLM output, so it is not indexed either: without this the
    # session leaves search entirely. Searchable only, never clustered.
    index_archived_sessions: bool = False
    # Wall-clock ceiling for the HDBSCAN subprocess in one recluster. Measured
    # ~150 s at 21k files (O(n^2) Prim's MST); 15 min leaves room for ~3x the
    # vault before a healthy run would trip it. On expiry the child is killed
    # and the recluster is logged as surveyor.cluster_failed.
    recluster_timeout_s: float = 900.0
    # The 60 s vault scan re-reads only notes whose stat changed. This is how
    # often it re-reads every note anyway, in case a change left the stat
    # alone. 0 reads everything on every scan.
    full_scan_interval_s: float = 21600.0
    leiden_resolution: float = 1.0

    # Vector store backend: "lancedb" (default, no file-lock) or "milvus" (legacy)
    vector_store: str = "lancedb"

    # Query
    default_top_k: int = 8
    hopfield_iterations: int = 3
    hopfield_beta: float = 2.0
    graph_hops: int = 2
    graph_decay: float = 0.5
    # Most candidates the FlashRank cross-encoder scores per query. Rerank cost
    # is linear in passages and dominated vault_query latency: two-hop graph
    # expansion fed it a median of ~370 passages and up to ~1950. The vector
    # seeds are always kept; graph hits compete for the remaining slots by
    # BM25 match to the query, then activation. 0 or None scores every
    # candidate (the pre-cap behaviour).
    rerank_pool: int | None = RERANK_POOL_DEFAULT
    # Gated keyword retrieval (LanceDB native full-text index fused with dense
    # search; see alfred.query.keyword). The pass runs only when the query has
    # a rare token (identifier, file name, env var, quoted string, error name)
    # and the table has the text column + FTS index, so it is a no-op until
    # `alfred fts-backfill --apply` has run. Queries without a rare token are
    # ranked exactly as before.
    keyword_search_enabled: bool = True
    # Reciprocal-rank-fusion constant (score = sum 1/(k + rank)).
    keyword_rrf_k: int = 60
    # Candidates taken from each list (dense, keyword) before note-level fusion
    # down to top_k. Only used on the gated path.
    keyword_fusion_pool: int = 50
    # Notes with more chunks than this are left out of the keyword index (text
    # stored as NULL). A catch-all note matches almost any term; measured
    # 2026-12: p99.9 is ~54 chunks, the one outlier ~13.7k. Changing this needs
    # a re-run of `alfred fts-backfill --apply --refill`.
    keyword_index_max_chunks: int = 500
    # DEPRECATED / UNSUPPORTED: bm25_only enables a lightweight query mode that
    # skips Milvus/Ollama entirely and searches only the stored BM25 corpus at
    # bm25_path. That corpus is a frozen, point-in-time snapshot — it is built
    # solely by the archived one-off script scripts/_archive/phase4_rebuild_milvus.py
    # and is never refreshed by the live surveyor pipeline, so any vault content
    # added or changed after that snapshot is invisible to this path and it will
    # silently drift stale over time. LanceDBStore (the live vector_store backend)
    # also documents that it accepts-but-ignores sparse/BM25 vectors — LanceDB
    # retrieval is dense-only. Wiring BM25 into the live pipeline so this flag
    # reflects current vault state is a real feature (tracked separately, out of
    # scope for this fix) and requires a deliberate product decision; until then,
    # treat bm25_only as unsupported/deprecated rather than a viable production
    # retrieval mode. QueryEngine.query() logs a runtime warning whenever this is
    # enabled.
    bm25_only: bool = False   # lightweight mode: skip Milvus/Ollama, use stored BM25 corpus

    # Wiki
    wiki_dir: str = "wiki"
    wiki_max_chars: int = 8000

    # Consolidator
    consolidator_min_interval_s: int = 1800

    # Curator: inbox files tagged `<!-- alfred:source TAG -->` with a TAG listed
    # here are transient alerts — archived to inbox/processed/ without
    # classification or vault record creation.
    curator_transient_sources: list[str] = field(
        default_factory=lambda: ["alfred_watchdog", "lancedb_quarantine"]
    )

    # Health thresholds (alfred.core.health). Dataclass defaults only — not
    # read from YAML. A check is YELLOW at >= *_yellow and RED at >= *_red
    # (janitor sweep age: strictly greater than).
    health_lancedb_versions_yellow: int = 500
    health_lancedb_versions_red: int = 2000
    health_log_bytes_yellow: int = 50 * 1024 * 1024
    health_log_bytes_red: int = 100 * 1024 * 1024
    # Janitor sweeps hourly; 26 h tolerates a missed deep cycle plus slack.
    health_janitor_age_h_yellow: float = 2.0
    health_janitor_age_h_red: float = 26.0
    health_inbox_backlog_yellow: int = 20
    health_inbox_backlog_red: int = 100

    # Synthesis runs on the local model (ollama_llm_model above). The former
    # anthropic_model / openrouter_model keys were removed with the cloud chain.

    # Completions and embeddings only ever go to loopback Ollama (see
    # LOCAL_ONLY_CONFIG_NAMES). load() refuses a config that says otherwise,
    # and llm / embed_base_url re-check it on every use.
    local_only: bool = False

    def check_local_only(self) -> None:
        """Raise LocalOnlyViolation if a local-only vault would leave loopback."""
        if not self.local_only:
            return
        problems = []
        if self.llm_api == "ollama":
            llm_url = self.llm_base_url or self.ollama_base_url
            if not is_local_ollama_url(llm_url):
                problems.append(f"llm base_url {llm_url!r} is not loopback Ollama")
            llm_label, llm_model = "llm model", self.llm_model or self.ollama_llm_model
        else:
            # The Spark, opted into explicitly by this vault's own file, and
            # only over the tailnet. The Ollama fallback below stays local.
            if not self.llm_allow_spark:
                problems.append(
                    f"llm.api is {self.llm_api!r}, not 'ollama' (a local-only vault needs "
                    "llm.allow_spark: true to use the Spark)"
                )
            elif self.llm_base_url and not is_tailnet_https_url(self.llm_base_url):
                problems.append(
                    f"llm base_url {self.llm_base_url!r} is not an https tailnet (*.ts.net) host"
                )
            llm_label, llm_model = "ollama.llm_model (Spark fallback)", self.ollama_llm_model
        if not is_local_ollama_url(self.ollama_base_url):
            problems.append(f"ollama.base_url {self.ollama_base_url!r} is not loopback Ollama")
        if self.query_embed_base_url and not is_local_ollama_url(self.query_embed_base_url):
            problems.append(f"ollama.query_embed_base_url {self.query_embed_base_url!r} is not loopback Ollama")
        # A loopback URL is not enough: the local Ollama forwards a cloud
        # model's prompts to ollama.com.
        for label, model in (
            (llm_label, llm_model),
            ("ollama.embed_model", self.ollama_embed_model),
        ):
            if is_ollama_cloud_model(model):
                problems.append(f"{label} {model!r} is an Ollama cloud model (runs on ollama.com)")
        if problems:
            raise LocalOnlyViolation(
                f"local-only vault {self.vault_path}: "
                + "; ".join(problems)
                + f" (only models that run on http://127.0.0.1:{'/'.join(map(str, sorted(LOCAL_OLLAMA_PORTS)))}"
                " or localhost/[::1] are allowed)"
            )

    @property
    def embed_base_url(self) -> str:
        """The Ollama URL embeddings go to, re-checked for a local-only vault."""
        self.check_local_only()
        return self.ollama_base_url

    @property
    def llm(self) -> dict:
        """Backend keyword arguments for local_llm.complete() / complete_json().

        local_only rides along so complete() asks the local Ollama, before it
        sends, whether the model really runs here (alfred.core.ollama_guard).
        """
        self.check_local_only()
        if self.llm_api == "ollama":
            return {
                "api": "ollama",
                "base_url": self.llm_base_url or self.ollama_base_url,
                "model": self.llm_model or self.ollama_llm_model,
                "local_only": self.local_only,
                "ollama_system_prefix": self.ollama_llm_system_prefix,
                "ollama_extra_tokens": self.ollama_llm_extra_tokens,
            }
        # The Spark, with the local Ollama as the fallback for any failure or
        # timeout. local_llm keeps twin/Employment-provenance text on the
        # fallback whatever this says.
        return {
            "api": self.llm_api,
            "base_url": self.llm_base_url,
            "model": self.llm_model,
            "api_key_env": self.llm_api_key_env,
            "local_only": self.local_only,
            "allow_spark": self.llm_allow_spark,
            "spark_timeout": self.llm_timeout_s,
            "fallback_base_url": self.ollama_base_url,
            "fallback_model": self.ollama_llm_model,
            "ollama_system_prefix": self.ollama_llm_system_prefix,
            "ollama_extra_tokens": self.ollama_llm_extra_tokens,
        }

    @property
    def milvus_uri(self) -> str:
        return str(self.data_dir / "milvus.db")

    @property
    def lancedb_uri(self) -> str:
        """Directory used by LanceDB (no file-lock contention)."""
        return str(self.data_dir / "lancedb")

    @property
    def state_path(self) -> Path:
        return self.data_dir / "state.json"

    @property
    def graph_path(self) -> Path:
        return self.data_dir / "graph.pkl"

    @property
    def bm25_path(self) -> Path:
        return self.data_dir / "bm25_index.pkl"

    @classmethod
    def load(cls, path: Path | str = "config.yaml") -> "AlfredConfig":
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Config not found: {path}")

        raw = yaml.safe_load(path.read_text()) or {}

        # Deep-merge shared defaults from config-base.yaml sitting next to the
        # loaded file, lowest precedence first:
        #   dataclass defaults <- config-base.yaml <- the vault's own file
        # The vault file always wins.
        base_path = path.parent / BASE_CONFIG_NAME
        if base_path.is_file() and path.resolve() != base_path.resolve():
            base_raw = yaml.safe_load(base_path.read_text()) or {}
            raw = _deep_merge(base_raw, raw)

        _warn_unused_keys(raw, path)

        vault_path = Path(raw["vault"]["path"]).expanduser()
        data_dir_raw = raw.get("data_dir", "./data")
        # Resolve relative to config file location
        data_dir = (path.parent / data_dir_raw).resolve()
        data_dir.mkdir(parents=True, exist_ok=True)

        load_env(path)
        cfg = cls(vault_path=vault_path, data_dir=data_dir)

        # Ollama overrides
        if ol := raw.get("ollama"):
            cfg.ollama_base_url = ol.get("base_url", cfg.ollama_base_url)
            cfg.ollama_embed_model = ol.get("embed_model", cfg.ollama_embed_model)
            cfg.embed_task_prefixes = bool(ol.get("embed_task_prefixes", cfg.embed_task_prefixes))
            cfg.query_embed_base_url = str(ol.get("query_embed_base_url", cfg.query_embed_base_url) or "").rstrip("/")
            cfg.ollama_llm_model = ol.get("llm_model", cfg.ollama_llm_model)
            cfg.ollama_llm_system_prefix = str(ol.get("llm_system_prefix", cfg.ollama_llm_system_prefix) or "")
            extra = ol.get("llm_extra_tokens", cfg.ollama_llm_extra_tokens)
            if isinstance(extra, bool) or not isinstance(extra, int) or extra < 0:
                raise ValueError(f"{path}: ollama.llm_extra_tokens must be a non-negative integer, got {extra!r}")
            cfg.ollama_llm_extra_tokens = extra

        # Completions backend
        if lm := raw.get("llm"):
            cfg.llm_api = lm.get("api", cfg.llm_api)
            cfg.llm_base_url = lm.get("base_url") or cfg.llm_base_url
            cfg.llm_model = lm.get("model") or cfg.llm_model
            cfg.llm_api_key_env = lm.get("api_key_env", cfg.llm_api_key_env)
            allow = lm.get("allow_spark", cfg.llm_allow_spark)
            if not isinstance(allow, bool):
                raise ValueError(f"{path}: llm.allow_spark must be true or false, got {allow!r}")
            cfg.llm_allow_spark = allow
            t = lm.get("timeout_s", cfg.llm_timeout_s)
            if isinstance(t, bool) or not isinstance(t, (int, float)) or t <= 0:
                raise ValueError(f"{path}: llm.timeout_s must be a positive number, got {t!r}")
            cfg.llm_timeout_s = float(t)
        if cfg.llm_api not in LLM_APIS:
            # A typo must not quietly fall back to either backend.
            raise ValueError(f"{path}: llm.api is {cfg.llm_api!r}; expected one of {LLM_APIS}")
        # Local-only by the file's flag, or by provenance whatever the flag
        # says. Checked before the Spark env is read, so a local-only vault
        # without llm.allow_spark never even resolves a Spark URL.
        cfg.local_only = (
            bool(raw.get("local_only", False))
            or path.name in LOCAL_ONLY_CONFIG_NAMES
            or _is_local_only_vault(vault_path)
        )
        if cfg.local_only:
            cfg.check_local_only()
        if cfg.llm_api == "openai":
            cfg.llm_base_url = (cfg.llm_base_url or spark_env("SPARK_BASE_URL") or "").rstrip("/")
            cfg.llm_model = cfg.llm_model or spark_env("SPARK_MODEL") or ""
            if not (cfg.llm_base_url and cfg.llm_model):
                raise ValueError(
                    f"{path}: llm.api is openai but no base_url/model: set llm.base_url and "
                    f"llm.model, or SPARK_BASE_URL and SPARK_MODEL (environment or {SPARK_ENV_PATH})"
                )
            require_https_llm_url(cfg.llm_base_url, source=str(path))
            if cfg.local_only:
                cfg.check_local_only()  # again, now that the Spark URL is known

        # Vault ignore dirs
        if v := raw.get("vault"):
            cfg.ignore_dirs = v.get("ignore_dirs", cfg.ignore_dirs)

        # Surveyor
        if s := raw.get("surveyor"):
            cfg.hdbscan_min_cluster_size = s.get("hdbscan_min_cluster_size", cfg.hdbscan_min_cluster_size)
            cfg.hdbscan_min_samples = s.get("hdbscan_min_samples", cfg.hdbscan_min_samples)
            cfg.embed_dims = s.get("embed_dims", cfg.embed_dims)
            cfg.recluster_timeout_s = float(s.get("recluster_timeout_s", cfg.recluster_timeout_s))
            cfg.index_archived_sessions = bool(s.get("index_archived_sessions", cfg.index_archived_sessions))
            cfg.full_scan_interval_s = float(s.get("full_scan_interval_s", cfg.full_scan_interval_s))

        # Vector store backend
        if vs := raw.get("vector_store"):
            cfg.vector_store = vs if isinstance(vs, str) else vs.get("backend", cfg.vector_store)

        # Query
        if q := raw.get("query"):
            cfg.default_top_k = q.get("top_k", cfg.default_top_k)
            cfg.hopfield_beta = q.get("hopfield_beta", cfg.hopfield_beta)
            cfg.bm25_only = q.get("bm25_only", cfg.bm25_only)
            if "rerank_pool" in q:
                cfg.rerank_pool = _parse_rerank_pool(q["rerank_pool"])

        # Janitor
        if j := raw.get("janitor"):
            cfg.janitor_sweep_interval_s = j.get("sweep_interval_s", cfg.janitor_sweep_interval_s)
            cfg.janitor_deep_interval_h = j.get("deep_interval_h", cfg.janitor_deep_interval_h)
            cfg.janitor_max_bytes_per_call = j.get("max_bytes_per_call", cfg.janitor_max_bytes_per_call)
            cfg.janitor_dedup_enabled = j.get("dedup_enabled", cfg.janitor_dedup_enabled)
            cfg.janitor_dedup_max_merges_per_sweep = j.get(
                "dedup_max_merges_per_sweep", cfg.janitor_dedup_max_merges_per_sweep
            )
            cfg.janitor_forget_enabled = j.get("forget_enabled", cfg.janitor_forget_enabled)
            cfg.janitor_forget_retrievability = j.get(
                "forget_retrievability", cfg.janitor_forget_retrievability
            )
            cfg.janitor_forget_min_age_days = j.get(
                "forget_min_age_days", cfg.janitor_forget_min_age_days
            )
            cfg.janitor_forget_max_per_sweep = j.get(
                "forget_max_per_sweep", cfg.janitor_forget_max_per_sweep
            )
            cfg.janitor_reap_enabled = j.get("reap_enabled", cfg.janitor_reap_enabled)
            cfg.janitor_reap_max_rows_per_sweep = j.get(
                "reap_max_rows_per_sweep", cfg.janitor_reap_max_rows_per_sweep
            )
            cfg.janitor_reap_scan_batch_size = j.get(
                "reap_scan_batch_size", cfg.janitor_reap_scan_batch_size
            )
            cfg.janitor_reap_delete_batch = j.get(
                "reap_delete_batch", cfg.janitor_reap_delete_batch
            )

        # Distiller mode
        if d := raw.get("distiller"):
            cfg.distiller_mode = d.get("mode", cfg.distiller_mode)
            cfg.distiller_max_files_per_sweep = d.get(
                "max_files_per_sweep", cfg.distiller_max_files_per_sweep
            )
        cap = cfg.distiller_max_files_per_sweep
        if isinstance(cap, bool) or not isinstance(cap, int) or cap < 1:
            # No "0 = unlimited": an uncapped sweep is the write burst this
            # setting exists to prevent. Set a large number to mean it.
            raise ValueError(
                f"{path}: distiller.max_files_per_sweep must be a positive integer, got {cap!r}"
            )

        # API budget
        if b := raw.get("api_budget"):
            cfg.api_max_calls_per_day = b.get("max_calls_per_day", cfg.api_max_calls_per_day)
            cfg.api_warn_at_calls = b.get("warn_at_calls", cfg.api_warn_at_calls)

        return cfg
