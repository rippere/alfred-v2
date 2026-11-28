---
name: cross-vault-playbook
description: How to route a question across Alfred's vaults with the meta MCP server (mcp__alfred__*), and when to use the single-vault server instead. Use before a cross-vault query or when a meta result needs following up.
---

# Cross-vault playbook

## The name trap
- `mcp__alfred__*` is **this** server: a fan-out over the exposed vaults.
- `mcp__alfred-vault__*` is the single-vault server for the **main vault only**.
Pick by scope. For a main-vault-only question, the single-vault server is
cheaper and has `vault_read_record`.

## Routing
| Question is about | Use |
|---|---|
| software, AI, projects, sessions | `mcp__alfred-vault__vault_query` |
| one known satellite domain (neuroscience, finance, personal) | this server |
| "anything we know about X" across domains | this server's `vault_query` |

## What this server returns
- **Hits only.** `vault_query` never synthesizes; its `synthesis` parameter is
  accepted and ignored. Write the answer yourself from the hits.
- `top_k=0` means the server default (8). Otherwise 1-100.
- Rerank order is approximate: the cross-vault rerank scores the vault name and
  path, not the chunk text.
- `vaults_answered` vs `vaults_queried`: a vault in `vaults_failed` returned
  nothing because it errored, not because it had no match. Say so.
- `{"error": "busy"}` means a query slot was not free in time. Retry later.
- `vaults_hidden` counts vaults excluded by policy. They are never queried and
  never named. Don't try to reach them another way: not through the `alfred`
  CLI, not through a config file, not through any other server.

## Opening a hit
There is no read tool here, and nothing opens a satellite vault's record by
path. Open a main-vault hit with
`mcp__alfred-vault__vault_read_record(rel_path=<path>)`. For a hit from a
satellite vault, the only follow-up is a fresh query on the vault host with
one of exactly these three configs:
`alfred query "<text>" -c config-neuroscience.yaml --json`,
`alfred query "<text>" -c config-finance.yaml --json`, or
`alfred query "<text>" -c config-personal.yaml --json`.
It re-runs retrieval over that one vault and returns ranked hits with
400-character previews, not the full record. Never point it at any other config.

## Limits
The server runs under a 3 GB memory cap, and queries are serialized. Don't fan
many meta queries out in parallel; send them one at a time.
