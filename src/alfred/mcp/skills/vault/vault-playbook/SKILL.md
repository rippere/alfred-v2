---
name: vault-playbook
description: How to use the alfred-vault MCP tools (mcp__alfred-vault__*) on the main knowledge vault, cheapest tool first. Use before a vault_query, when a lookup comes back empty, or before recording vault_feedback.
---

# alfred-vault playbook

This server covers the **main vault only**. The satellite vaults (neuroscience,
finance, personal) are reached through the meta server (`mcp__alfred__*`, see
its cross-vault-playbook). Vaults hidden from the meta server are off limits:
never query them by any other route, including the `alfred` CLI or their config
files.

## Tool ladder: cheapest first
1. `vault_entity_lookup(entity_name)` is an exact match on the lowercased name
   against the wiki entity index. A miss means "no wiki page under that exact
   name", not "nothing known". Fall back to `vault_query`.
2. `vault_search(query=...)` is a literal, case-insensitive substring match over
   file contents, with optional `record_type` / `status` filters. It never sees
   the ignored folders (`inbox/`, `wiki/`, `_archived/`, `_templates/`, `_bases/`).
   Use it for exact strings; use `vault_query` for meaning.
3. `vault_query(query, top_k, synthesis)` is semantic retrieval plus rerank.
   - `synthesis=False` returns sources only and is much faster. Synthesis runs
     on a local model and can take minutes. Ask for it only when you need prose.
   - `top_k` must be 1-100 (default 8).
   - `{"error": "busy", "retry_after_s": N}` means every query slot was taken.
     Wait and retry. It is not an empty result.
   - `{"error": ..., "stage": ...}` means retrieval failed at that stage. Report it.
   - `synthesis_error` next to `sources` means retrieval worked but the local
     model was unreachable. Use the sources and say the answer is missing.
4. `vault_read_record(rel_path)` opens one record by the `path` a hit returned.
   The body is capped at 4000 characters.

## Things that look like bugs but aren't
- A note dropped into `inbox/` is invisible to every tool until the Curator
  files it. Queries exclude the inbox by default.
- `vault_status` counts come from state.json; they can lag the vault by a sweep.
- `vault_api_cost` reports legacy metered-call counters. Local-model calls cost
  nothing, so a zero is normal.

## Writes
- `vault_feedback(path, signal, query)` writes state: `1` strengthens a record's
  memory score, `-1` weakens it. Send it once per judgement. It is not idempotent.

## Logs are not access control
`data/vault_access.jsonl` and `data/query_log.jsonl` record who read what.
They don't grant or deny anything.
